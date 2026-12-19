package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/jason-zhl/baton/internal/api"
	"github.com/jason-zhl/baton/internal/providers"
)

// server holds the gateway's dependencies. One is shared by all requests.
type server struct {
	provider providers.Provider
	timeout  time.Duration // limit for each provider call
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
	if req.Stream {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "streaming is not supported yet"))
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), s.timeout)
	defer cancel()

	resp, err := s.provider.Chat(ctx, req)
	if err != nil {
		writeProviderError(w, r, err)
		return
	}

	w.Header().Set("X-Baton-Provider", s.provider.Name())
	writeJSON(w, http.StatusOK, resp)
}

// writeProviderError turns a failed provider call into the right response for the client.
func writeProviderError(w http.ResponseWriter, r *http.Request, err error) {
	var upErr *providers.UpstreamError
	switch {
	case r.Context().Err() != nil:
		// The client disconnected. Nobody is left to read a response.
		slog.Debug("client cancelled", "err", err)
	case errors.Is(err, context.DeadlineExceeded):
		writeJSON(w, http.StatusGatewayTimeout, errorBody("timeout", "provider timed out"))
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
	upstream := flag.String("upstream", "http://localhost:9000/v1", "base URL of the OpenAI-compatible provider")
	timeout := flag.Duration("timeout", 10*time.Second, "timeout for each provider call")
	flag.Parse()

	// One shared client for the whole process, so connections are pooled and reused.
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.MaxIdleConns = 1000
	transport.MaxIdleConnsPerHost = 1000 // default is 2: far too few for one busy upstream
	client := &http.Client{Transport: transport}

	s := &server{
		provider: providers.NewOpenAICompatible("mock", *upstream, "", client),
		timeout:  *timeout,
	}

	slog.Info("gateway listening", "addr", *addr, "upstream", *upstream)
	if err := http.ListenAndServe(*addr, s.routes()); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
