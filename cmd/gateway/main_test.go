package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/jason-zhl/baton/internal/api"
	"github.com/jason-zhl/baton/internal/providers"
)

// fakeProvider is a Provider for tests: it returns whatever the test sets,
// or calls chatFn if set. No network involved.
type fakeProvider struct {
	resp   *api.ChatResponse
	err    error
	chatFn func(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error)
	gotReq api.ChatRequest
}

func (f *fakeProvider) Name() string { return "fake" }

func (f *fakeProvider) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	f.gotReq = req
	if f.chatFn != nil {
		return f.chatFn(ctx, req)
	}
	return f.resp, f.err
}

const validBody = `{"model":"fast","messages":[{"role":"user","content":"hi"}],"temperature":0}`

var okResp = &api.ChatResponse{
	ID:      "chatcmpl-1",
	Object:  "chat.completion",
	Model:   "fast",
	Choices: []api.Choice{{Message: api.Message{Role: "assistant", Content: "hello"}, FinishReason: "stop"}},
}

// doChat sends body through the full router (middleware included).
func doChat(t *testing.T, p providers.Provider, timeout time.Duration, body string) *httptest.ResponseRecorder {
	t.Helper()
	s := &server{provider: p, timeout: timeout}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, req)
	return rec
}

// errorType returns error.type from an OpenAI-style error body, or "" if there is none.
func errorType(t *testing.T, rec *httptest.ResponseRecorder) string {
	t.Helper()
	var body struct {
		Error *struct {
			Type string `json:"type"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("response is not valid JSON: %v; body: %s", err, rec.Body)
	}
	if body.Error == nil {
		return ""
	}
	return body.Error.Type
}

func TestChatSuccess(t *testing.T) {
	p := &fakeProvider{resp: okResp}

	rec := doChat(t, p, time.Second, validBody)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body)
	}
	if got := rec.Header().Get("X-Baton-Provider"); got != "fake" {
		t.Errorf("X-Baton-Provider = %q, want fake", got)
	}
	if got := rec.Header().Get("X-Baton-Request-Id"); got == "" {
		t.Error("X-Baton-Request-Id is missing")
	}

	var resp api.ChatResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("response is not valid JSON: %v", err)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].Message.Content != "hello" {
		t.Errorf("choices = %+v, want the provider's reply", resp.Choices)
	}

	// The decoded request reaches the provider intact, including temperature 0.
	if p.gotReq.Temperature == nil || *p.gotReq.Temperature != 0 {
		t.Errorf("provider got temperature %v, want 0", p.gotReq.Temperature)
	}
}

func TestChatRejectsBadRequests(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{"invalid JSON", "nope"},
		{"empty messages", `{"model":"fast","messages":[]}`},
		{"streaming", `{"model":"fast","messages":[{"role":"user","content":"hi"}],"stream":true}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &fakeProvider{resp: okResp}

			rec := doChat(t, p, time.Second, tt.body)

			if rec.Code != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", rec.Code)
			}
			if got := errorType(t, rec); got != "invalid_request_error" {
				t.Errorf("error type = %q, want invalid_request_error", got)
			}
			if p.gotReq.Model != "" {
				t.Error("provider was called for a request that should have been rejected")
			}
		})
	}
}

func TestChatProviderErrors(t *testing.T) {
	tests := []struct {
		name       string
		err        error
		wantStatus int
		wantType   string
	}{
		{"timeout", context.DeadlineExceeded, http.StatusGatewayTimeout, "timeout"},
		{"wrapped timeout", errors.Join(errors.New("post failed"), context.DeadlineExceeded), http.StatusGatewayTimeout, "timeout"},
		{"provider 5xx", &providers.UpstreamError{StatusCode: 500, Body: []byte(`{}`)}, http.StatusBadGateway, "upstream_error"},
		{"provider unreachable", errors.New("connection refused"), http.StatusBadGateway, "upstream_error"},
		{
			"provider 4xx passed through",
			&providers.UpstreamError{StatusCode: 400, Body: []byte(`{"error":{"message":"bad","type":"invalid_request_error"}}`)},
			http.StatusBadRequest, "invalid_request_error",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := doChat(t, &fakeProvider{err: tt.err}, time.Second, validBody)

			if rec.Code != tt.wantStatus {
				t.Errorf("status = %d, want %d", rec.Code, tt.wantStatus)
			}
			if got := errorType(t, rec); got != tt.wantType {
				t.Errorf("error type = %q, want %q", got, tt.wantType)
			}
			if got := rec.Header().Get("X-Baton-Request-Id"); got == "" {
				t.Error("X-Baton-Request-Id is missing on an error response")
			}
		})
	}
}

// TestChatAppliesTimeout uses a provider that waits until its context ends,
// so only the gateway's own timeout can stop it.
func TestChatAppliesTimeout(t *testing.T) {
	p := &fakeProvider{chatFn: func(ctx context.Context, _ api.ChatRequest) (*api.ChatResponse, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}

	start := time.Now()
	rec := doChat(t, p, 50*time.Millisecond, validBody)

	if rec.Code != http.StatusGatewayTimeout {
		t.Errorf("status = %d, want 504", rec.Code)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Errorf("request took %v, want it cut off at the 50ms timeout", elapsed)
	}
}

// TestChatClientCancelled checks that nothing is written once the client has gone.
func TestChatClientCancelled(t *testing.T) {
	p := &fakeProvider{chatFn: func(ctx context.Context, _ api.ChatRequest) (*api.ChatResponse, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}
	s := &server{provider: p, timeout: time.Minute}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // the client has already disconnected
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(validBody)).WithContext(ctx)
	rec := httptest.NewRecorder()

	s.chat(rec, req)

	if rec.Body.Len() != 0 {
		t.Errorf("wrote %q, want nothing for a cancelled client", rec.Body)
	}
}
