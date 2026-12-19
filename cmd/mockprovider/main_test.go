package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/jason-zhl/baton/internal/api"
)

const validBody = `{"model":"fast","messages":[{"role":"user","content":"hi"}]}`

// doChat sends body to the chat handler and returns the recorded response.
func doChat(t *testing.T, cfg config, body string) *httptest.ResponseRecorder {
	t.Helper()
	m := &mock{cfg: cfg}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	m.chat(rec, req)
	return rec
}

func TestChat(t *testing.T) {
	tests := []struct {
		name       string
		cfg        config
		body       string
		wantStatus int
		wantErr    string // expected error.type; empty means success
	}{
		{"success", config{ErrorRate: 0}, validBody, http.StatusOK, ""},
		{"always fails", config{ErrorRate: 1}, validBody, http.StatusInternalServerError, "server_error"},
		{"invalid JSON", config{}, "nope", http.StatusBadRequest, "invalid_request_error"},
		{"empty messages", config{}, `{"model":"fast","messages":[]}`, http.StatusBadRequest, "invalid_request_error"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := doChat(t, tt.cfg, tt.body)

			if rec.Code != tt.wantStatus {
				t.Fatalf("status = %d, want %d", rec.Code, tt.wantStatus)
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", ct)
			}

			var body struct {
				Choices []struct{} `json:"choices"`
				Error   *struct {
					Type string `json:"type"`
				} `json:"error"`
			}
			if err := json.NewDecoder(rec.Body).Decode(&body); err != nil {
				t.Fatalf("response is not valid JSON: %v", err)
			}

			if tt.wantErr == "" {
				if len(body.Choices) != 1 {
					t.Errorf("got %d choices, want 1", len(body.Choices))
				}
			} else if body.Error == nil || body.Error.Type != tt.wantErr {
				t.Errorf("error = %+v, want type %q", body.Error, tt.wantErr)
			}
		})
	}
}

func TestChatStream(t *testing.T) {
	rec := doChat(t, config{}, `{"model":"fast","messages":[{"role":"user","content":"hi"}],"stream":true}`)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("Content-Type = %q, want text/event-stream", ct)
	}
	if !rec.Flushed {
		t.Error("response was never flushed")
	}

	// Every event is "data: ...\n\n"; the body must end with the [DONE] event.
	body := rec.Body.String()
	if !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("body does not end with [DONE]:\n%s", body)
	}
	events := strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n")
	events = events[:len(events)-1] // drop [DONE]

	var content strings.Builder
	for i, ev := range events {
		data, ok := strings.CutPrefix(ev, "data: ")
		if !ok {
			t.Fatalf("event %d has no data prefix: %q", i, ev)
		}
		var c api.ChatChunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			t.Fatalf("event %d is not valid JSON: %v", i, err)
		}
		if c.Object != "chat.completion.chunk" || c.ID != "chatcmpl-mock-1" || c.Model != "fast" {
			t.Errorf("event %d: object=%q id=%q model=%q", i, c.Object, c.ID, c.Model)
		}
		if len(c.Choices) != 1 {
			t.Fatalf("event %d has %d choices, want 1", i, len(c.Choices))
		}
		ch := c.Choices[0]

		last := i == len(events)-1
		switch {
		case i == 0 && ch.Delta.Role != "assistant":
			t.Errorf("first chunk role = %q, want assistant", ch.Delta.Role)
		case last && (ch.FinishReason == nil || *ch.FinishReason != "stop"):
			t.Errorf("last chunk finish_reason = %v, want stop", ch.FinishReason)
		case !last && ch.FinishReason != nil:
			t.Errorf("event %d finish_reason = %q, want null", i, *ch.FinishReason)
		}
		content.WriteString(ch.Delta.Content)
	}

	if got, want := content.String(), "This is a mock response."; got != want {
		t.Errorf("joined content = %q, want %q", got, want)
	}
}

// putConfig sends body to the PUT /admin/config handler.
func putConfig(m *mock, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPut, "/admin/config", strings.NewReader(body))
	rec := httptest.NewRecorder()
	m.putAdminConfig(rec, req)
	return rec
}

func TestGetAdminConfig(t *testing.T) {
	want := config{LatencyMs: 200, JitterMs: 50, ErrorRate: 0.1}
	m := &mock{cfg: want}

	rec := httptest.NewRecorder()
	m.getAdminConfig(rec, httptest.NewRequest(http.MethodGet, "/admin/config", nil))

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	var got config
	if err := json.NewDecoder(rec.Body).Decode(&got); err != nil {
		t.Fatalf("response is not valid JSON: %v", err)
	}
	if got != want {
		t.Errorf("config = %+v, want %+v", got, want)
	}
}

func TestPutAdminConfigPartialUpdate(t *testing.T) {
	m := &mock{cfg: config{LatencyMs: 200, JitterMs: 50, ErrorRate: 0}}

	rec := putConfig(m, `{"error_rate":0.5}`)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body)
	}
	want := config{LatencyMs: 200, JitterMs: 50, ErrorRate: 0.5}
	if got := m.getConfig(); got != want {
		t.Errorf("config = %+v, want %+v (only error_rate should change)", got, want)
	}
}

func TestPutAdminConfigRejected(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{"error_rate above 1", `{"error_rate":2}`},
		{"error_rate below 0", `{"error_rate":-0.1}`},
		{"negative latency", `{"latency_ms":-5}`},
		{"negative jitter", `{"jitter_ms":-1}`},
		{"negative chunk delay", `{"chunk_delay_ms":-1}`},
		{"invalid JSON", `nope`},
		{"wrong type", `{"latency_ms":"fast"}`},
		{"body too large", `{"latency_ms":1` + strings.Repeat(" ", 2000) + `}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			before := config{LatencyMs: 200, JitterMs: 50, ErrorRate: 0.1}
			m := &mock{cfg: before}

			rec := putConfig(m, tt.body)

			if rec.Code != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", rec.Code)
			}
			if got := m.getConfig(); got != before {
				t.Errorf("config changed to %+v, want it unchanged at %+v", got, before)
			}
		})
	}
}

// TestConcurrentChatAndAdmin checks nothing by itself: run it with -race,
// and the race detector fails it if config access isn't properly locked.
func TestConcurrentChatAndAdmin(t *testing.T) {
	m := &mock{cfg: config{}}
	var wg sync.WaitGroup

	for i := range 50 {
		wg.Add(2)
		go func() {
			defer wg.Done()
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(validBody))
			m.chat(httptest.NewRecorder(), req)
		}()
		go func() {
			defer wg.Done()
			putConfig(m, fmt.Sprintf(`{"jitter_ms":%d}`, i))
		}()
	}
	wg.Wait()
}

func TestParseFlags(t *testing.T) {
	tests := []struct {
		name     string
		args     []string
		wantAddr string
		wantCfg  config
	}{
		{"defaults", nil, ":9000", config{LatencyMs: 200, JitterMs: 50, ErrorRate: 0, ChunkDelayMs: 20}},
		{
			"all set",
			[]string{"-addr", ":9001", "-latency", "1.5s", "-jitter", "0", "-error-rate", "0.25", "-chunk-delay", "5ms"},
			":9001", config{LatencyMs: 1500, JitterMs: 0, ErrorRate: 0.25, ChunkDelayMs: 5},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			addr, cfg, err := parseFlags(tt.args)
			if err != nil {
				t.Fatalf("parseFlags: %v", err)
			}
			if addr != tt.wantAddr {
				t.Errorf("addr = %q, want %q", addr, tt.wantAddr)
			}
			if cfg != tt.wantCfg {
				t.Errorf("cfg = %+v, want %+v", cfg, tt.wantCfg)
			}
		})
	}
}

func TestParseFlagsRejected(t *testing.T) {
	tests := []struct {
		name string
		args []string
	}{
		{"negative latency", []string{"-latency", "-1s"}},
		{"negative jitter", []string{"-jitter", "-5ms"}},
		{"error rate above 1", []string{"-error-rate", "1.5"}},
		{"error rate below 0", []string{"-error-rate", "-0.1"}},
		{"negative chunk delay", []string{"-chunk-delay", "-1ms"}},
		{"not a duration", []string{"-latency", "200"}},
		{"unknown flag", []string{"-nope"}},
		{"stray argument", []string{"extra"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := parseFlags(tt.args); err == nil {
				t.Errorf("parseFlags(%v) succeeded, want error", tt.args)
			}
		})
	}
}
