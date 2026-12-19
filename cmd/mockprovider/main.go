package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"net/http"
	"os"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/jason-zhl/baton/internal/api"
)

type config struct {
	LatencyMs int     `json:"latency_ms"`
	JitterMs  int     `json:"jitter_ms"`
	ErrorRate float64 `json:"error_rate"`
}

// validate reports whether the config values are in range.
func (c config) validate() error {
	if c.LatencyMs < 0 || c.JitterMs < 0 {
		return errors.New("latency_ms and jitter_ms must be >= 0")
	}
	if c.ErrorRate < 0 || c.ErrorRate > 1 {
		return errors.New("error_rate must be between 0 and 1")
	}
	return nil
}

func (c config) delay() time.Duration {
	d := c.LatencyMs
	if c.JitterMs > 0 {
		d += rand.IntN(2*c.JitterMs+1) - c.JitterMs
	}
	return time.Duration(max(d, 0)) * time.Millisecond
}

type mock struct {
	mu  sync.RWMutex
	cfg config
}

// getConfig returns a copy of the current config.
func (m *mock) getConfig() config {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.cfg
}

// writeJSON sends v as JSON with the given status code
func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		slog.Warn("Write response failed", "err", err)
	}
}

// errorBody builds an error in OpenAI format
func errorBody(errType, msg string) map[string]any {
	return map[string]any{
		"error": map[string]any{"message": msg, "type": errType},
	}
}

// chat handles a POST /v1/chat/completions endpoint
func (m *mock) chat(w http.ResponseWriter, r *http.Request) {
	var req api.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "invalid JSON"))
		return
	}
	if len(req.Messages) == 0 {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "messages must not be empty"))
		return
	}

	// Take one snapshot of the config so the whole request sees consistent values.
	cfg := m.getConfig()

	// Simulate model latency. Stop early if the caller disconnects.
	select {
	case <-time.After(cfg.delay()):
	case <-r.Context().Done():
		slog.Debug("request cancelled", "reason", r.Context().Err())
		return
	}

	if rand.Float64() < cfg.ErrorRate {
		writeJSON(w, http.StatusInternalServerError, errorBody("server_error", "mock provider failure"))
		return
	}

	reply := "This is a mock response."
	resp := api.ChatResponse{
		ID:      "chatcmpl-mock-1",
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   req.Model,
		Choices: []api.Choice{{
			Index:        0,
			Message:      api.Message{Role: "assistant", Content: reply},
			FinishReason: "stop",
		}},
		Usage: api.Usage{
			PromptTokens:     10,
			CompletionTokens: 5,
			TotalTokens:      15,
		},
	}
	writeJSON(w, http.StatusOK, resp)
}

// getAdminConfig handles GET /admin/config: returns the current config.
func (m *mock) getAdminConfig(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, m.getConfig())
}

// putAdminConfig handles PUT /admin/config. It updates only the fields in the
// body: {"error_rate": 1} leaves latency_ms and jitter_ms unchanged.
func (m *mock) putAdminConfig(w http.ResponseWriter, r *http.Request) {
	// Read the body before taking the lock, so a slow client never blocks chat requests.
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<10))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "could not read body"))
		return
	}

	// Hold the write lock for the whole read-modify-write, so two concurrent
	// PUTs can't overwrite each other's changes.
	m.mu.Lock()
	defer m.mu.Unlock()

	cfg := m.cfg // decode on top of a copy: fields missing from the JSON keep their values
	if err := json.Unmarshal(body, &cfg); err != nil {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", "invalid JSON"))
		return
	}
	if err := cfg.validate(); err != nil {
		writeJSON(w, http.StatusBadRequest, errorBody("invalid_request_error", err.Error()))
		return
	}

	m.cfg = cfg
	slog.Info("config updated", "latency_ms", cfg.LatencyMs, "jitter_ms", cfg.JitterMs, "error_rate", cfg.ErrorRate)
	writeJSON(w, http.StatusOK, cfg)
}

// parseFlags reads the listen address and starting config from args
// (os.Args[1:] in main). The config can still be changed later through
// PUT /admin/config.
func parseFlags(args []string) (addr string, cfg config, err error) {
	fs := flag.NewFlagSet("mockprovider", flag.ContinueOnError)
	fs.StringVar(&addr, "addr", ":9000", "listen address")
	latency := fs.Duration("latency", 200*time.Millisecond, "base response latency")
	jitter := fs.Duration("jitter", 50*time.Millisecond, "random latency added or removed, up to this much")
	fs.Float64Var(&cfg.ErrorRate, "error-rate", 0, "fraction of requests that fail with a 500, from 0 to 1")
	if err := fs.Parse(args); err != nil {
		return "", config{}, err
	}
	if fs.NArg() > 0 {
		return "", config{}, fmt.Errorf("unexpected arguments: %v", fs.Args())
	}

	cfg.LatencyMs = int(latency.Milliseconds())
	cfg.JitterMs = int(jitter.Milliseconds())
	if err := cfg.validate(); err != nil {
		return "", config{}, err
	}
	return addr, cfg, nil
}

func main() {
	addr, cfg, err := parseFlags(os.Args[1:])
	if errors.Is(err, flag.ErrHelp) {
		return
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "mockprovider:", err)
		os.Exit(2)
	}
	m := &mock{cfg: cfg}

	r := chi.NewRouter()
	r.Use(middleware.Recoverer)

	r.Get("/healthz", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("ok"))
	})
	r.Post("/v1/chat/completions", m.chat)
	r.Get("/admin/config", m.getAdminConfig)
	r.Put("/admin/config", m.putAdminConfig)

	slog.Info("mock provider listening", "addr", addr,
		"latency_ms", cfg.LatencyMs, "jitter_ms", cfg.JitterMs, "error_rate", cfg.ErrorRate)
	if err := http.ListenAndServe(addr, r); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
