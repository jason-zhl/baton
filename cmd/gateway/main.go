package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/jason-zhl/baton/internal/api"
	"github.com/jason-zhl/baton/internal/providers"
	"github.com/jason-zhl/baton/internal/router"
)

// server holds the gateway's dependencies. One is shared by all requests.
type server struct {
	router            *router.Router // model alias → provider(s); read-only after startup
	timeout           time.Duration  // limit for each non-streaming provider call
	streamIdleTimeout time.Duration  // limit for each gap in a stream
}

// routes builds the router. It's separate from main so tests can use it.
func (s *server) routes() http.Handler {
	r := chi.NewRouter()
	r.Use(middleware.RequestID)
	r.Use(requestIDHeader) // must come after RequestID, which creates the ID
	r.Use(middleware.Recoverer)

	r.Get("/healthz", func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte("ok")) })
	r.Post("/v1/chat/completions", s.chat)
	return r
}

// chat handles POST /v1/chat/completions by forwarding the request to the provider.
func (s *server) chat(w http.ResponseWriter, r *http.Request) {
	var req api.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "invalid JSON"))
		return
	}
	if len(req.Messages) == 0 {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "messages must not be empty"))
		return
	}
	if req.Model == "" {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "model is required"))
		return
	}

	// Map the alias the client sent to a provider, and the model name that
	// provider knows it by. Unknown models get a 404, as with OpenAI.
	targets, err := s.router.Resolve(req.Model)
	if err != nil {
		writeJSON(w, http.StatusNotFound, errorBody("invalid_request_error",
			fmt.Sprintf("model %q does not exist", req.Model)))
		return
	}
	target := targets[0] // the primary; never empty, the config requires one. M3 adds fallbacks.
	req.Model = target.Model

	if req.Stream {
		s.chatStream(w, r, req, target.Provider)
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), s.timeout)
	defer cancel()
	resp, err := target.Provider.Chat(ctx, req)
	if err != nil {
		writeProviderError(w, r, err)
		return
	}

	w.Header().Set("X-Baton-Provider", target.Provider.Name())
	writeJSON(w, http.StatusOK, resp)
}

// chatStream relays a streamed completion from provider p to the client as
// server-sent events, flushing each chunk as soon as it arrives. req.Model
// is already the provider's model name.
func (s *server) chatStream(w http.ResponseWriter, r *http.Request, req api.ChatRequest, p providers.Provider) {
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	idle := time.AfterFunc(s.streamIdleTimeout, cancel)
	defer idle.Stop()

	// idleTimedOut reports whether the idle timer ended ctx: ctx is done,
	// but the client's own context is not.
	idleTimedOut := func() bool { return ctx.Err() != nil && r.Context().Err() == nil }

	// Until the first byte goes out, a failure can still get a proper status code.
	failBeforeStart := func(err error) {
		if idleTimedOut() {
			writeJSON(w, http.StatusGatewayTimeout, errorBody("timeout", "provider stopped responding"))
			return
		}
		writeProviderError(w, r, err)
	}

	stream, err := p.ChatStream(ctx, req)
	if err != nil {
		failBeforeStart(err)
		return
	}
	defer func() { _ = stream.Close() }()

	// Wait for the first chunk before sending headers, so a provider that
	// connects and then fails still gets a 502/504 instead of a broken 200.
	// io.EOF here is a stream with no chunks: odd, but not an error.
	chunk, err := stream.Recv()
	if err != nil && !errors.Is(err, io.EOF) {
		failBeforeStart(err)
		return
	}
	idle.Reset(s.streamIdleTimeout)

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Baton-Provider", p.Name())
	w.WriteHeader(http.StatusOK)
	// ResponseController finds the real writer's Flush even through middleware
	// that wraps the ResponseWriter, where w.(http.Flusher) could fail.
	rc := http.NewResponseController(w)

	for err == nil {
		if werr := writeEvent(w, rc, chunk); werr != nil {
			slog.Debug("client gone mid-stream", "err", werr)
			return
		}
		chunk, err = stream.Recv()
		idle.Reset(s.streamIdleTimeout)
	}

	if errors.Is(err, io.EOF) {
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		_ = rc.Flush() // client gone if these fail; nothing to do
		return
	}

	// The stream broke after the 200 went out. The status can't change now, so
	// send an error event and end without [DONE]: the client can tell the
	// reply is incomplete.
	if r.Context().Err() != nil {
		slog.Debug("client cancelled mid-stream", "err", err)
		return
	}
	errType, msg := "upstream_error", "provider stream failed"
	var se *providers.StreamError
	switch {
	case idleTimedOut():
		errType, msg = "timeout", "provider stopped responding"
	case errors.As(err, &se):
		errType, msg = se.Type, se.Message
	}
	slog.Warn("stream broke mid-way", "err", err)
	_ = writeEvent(w, rc, errorBody(errType, msg))
}

// writeEvent sends v as one SSE event and flushes it to the client.
// An error means the client is gone.
func writeEvent(w io.Writer, rc *http.ResponseController, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return err
	}
	return rc.Flush()
}

// writeProviderError turns a failed provider call into the right response for the client.
func writeProviderError(w http.ResponseWriter, r *http.Request, err error) {
	var upErr *providers.UpstreamError
	var reqErr *providers.RequestError
	switch {
	case r.Context().Err() != nil:
		// The client disconnected. Nobody is left to read a response.
		slog.Debug("client cancelled", "err", err)
	case errors.Is(err, context.DeadlineExceeded):
		writeJSON(w, http.StatusGatewayTimeout, errorBody("timeout", "provider timed out"))
	case errors.As(err, &reqErr):
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", reqErr.Message))
	case errors.As(err, &upErr) && upErr.StatusCode < 500:
		// The provider rejected the request itself: pass its answer through.
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(upErr.StatusCode)
		_, _ = w.Write(upErr.Body) // client gone if this fails; nothing to do
	default:
		slog.Warn("provider call failed", "err", err)
		writeJSON(w, http.StatusBadGateway, errorBody("upstream_error", "provider request failed"))
	}
}

// requestIDHeader copies chi's request ID into the X-Baton-Request-Id response header.
func requestIDHeader(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Baton-Request-Id", middleware.GetReqID(r.Context()))
		next.ServeHTTP(w, r)
	})
}

// writeJSON sends v as JSON with the given status code.
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		slog.Warn("write response failed", "err", err)
	}
}

// errorBody builds an error in OpenAI's format.
func errorBody(errType, msg string) map[string]any {
	return map[string]any{"error": map[string]string{"message": msg, "type": errType}}
}

func main() {
	addr := flag.String("addr", ":8080", "listen address")
	configPath := flag.String("config", "config/routes.yaml", "routing config: providers and model aliases")
	timeout := flag.Duration("timeout", 10*time.Second, "timeout for each provider call")
	streamIdleTimeout := flag.Duration("stream-idle-timeout", 30*time.Second, "stop a stream if nothing arrives from the provider for this long")
	flag.Parse()

	cfg, err := router.Load(*configPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gateway: config %s:\n%v\n", *configPath, err)
		os.Exit(1)
	}

	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 1000
	transport.MaxIdleConnsPerHost = 1000 // default is 2: far too few for one busy upstream
	client := &http.Client{Transport: transport}

	rt, err := router.New(cfg, client)
	if err != nil {
		fmt.Fprintf(os.Stderr, "gateway: build router: %v\n", err)
		os.Exit(1)
	}

	s := &server{
		router:            rt,
		timeout:           *timeout,
		streamIdleTimeout: *streamIdleTimeout,
	}

	slog.Info("gateway listening", "addr", *addr, "config", *configPath,
		"providers", len(cfg.Providers), "models", len(cfg.Models))
	if err := http.ListenAndServe(*addr, s.routes()); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
