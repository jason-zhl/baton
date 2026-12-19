package providers

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"slices"
	"testing"
	"time"

	"github.com/jason-zhl/baton/internal/api"
)

func ptr[T any](v T) *T { return &v }

func testRequest() api.ChatRequest {
	return api.ChatRequest{
		Model:       "mock-fast",
		Messages:    []api.Message{{Role: "user", Content: "hi"}},
		Temperature: ptr(0.0),
	}
}

const okResponse = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"mock-fast",
"choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],
"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`

// newProvider starts a test server running handler and returns an adapter pointed at it.
func newProvider(t *testing.T, apiKey string, handler http.HandlerFunc) *OpenAICompatible {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return NewOpenAICompatible("test", srv.URL+"/v1", apiKey, srv.Client())
}

func TestChatSendsRequestAndDecodesResponse(t *testing.T) {
	var gotPath, gotAuth, gotContentType string
	var gotBody map[string]any

	p := newProvider(t, "sk-test", func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotAuth = r.Header.Get("Authorization")
		gotContentType = r.Header.Get("Content-Type")
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Errorf("server could not decode request body: %v", err) // Errorf, not Fatalf: this runs on the server's goroutine
		}
		_, _ = io.WriteString(w, okResponse)
	})

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat returned error: %v", err)
	}

	if gotPath != "/v1/chat/completions" {
		t.Errorf("path = %q, want /v1/chat/completions", gotPath)
	}
	if gotAuth != "Bearer sk-test" {
		t.Errorf("Authorization = %q, want Bearer sk-test", gotAuth)
	}
	if gotContentType != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", gotContentType)
	}
	// temperature 0 was set, so it must be forwarded; max_tokens was not, so it must be absent.
	if v, ok := gotBody["temperature"]; !ok || v != 0.0 {
		t.Errorf("temperature = %v (present=%v), want 0 forwarded", v, ok)
	}
	if _, ok := gotBody["max_tokens"]; ok {
		t.Errorf("max_tokens was forwarded but never set")
	}

	if len(resp.Choices) != 1 || resp.Choices[0].Message.Content != "hello" {
		t.Errorf("response choices = %+v, want one choice with content hello", resp.Choices)
	}
	if resp.Usage.TotalTokens != 2 {
		t.Errorf("total_tokens = %d, want 2", resp.Usage.TotalTokens)
	}
}

func TestChatOmitsAuthWithoutKey(t *testing.T) {
	var gotAuth string
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		_, _ = io.WriteString(w, okResponse)
	})

	if _, err := p.Chat(context.Background(), testRequest()); err != nil {
		t.Fatalf("Chat returned error: %v", err)
	}
	if gotAuth != "" {
		t.Errorf("Authorization = %q, want none", gotAuth)
	}
}

func TestChatUpstreamError(t *testing.T) {
	for _, status := range []int{http.StatusBadRequest, http.StatusInternalServerError} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			body := `{"error":{"message":"nope","type":"x"}}`
			p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
				_, _ = io.WriteString(w, body)
			})

			_, err := p.Chat(context.Background(), testRequest())

			var upErr *UpstreamError
			if !errors.As(err, &upErr) {
				t.Fatalf("error = %v, want *UpstreamError", err)
			}
			if upErr.StatusCode != status {
				t.Errorf("StatusCode = %d, want %d", upErr.StatusCode, status)
			}
			if string(upErr.Body) != body {
				t.Errorf("Body = %q, want %q", upErr.Body, body)
			}
		})
	}
}

func TestChatInvalidResponseJSON(t *testing.T) {
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "not json")
	})

	_, err := p.Chat(context.Background(), testRequest())

	var upErr *UpstreamError
	if err == nil || errors.As(err, &upErr) {
		t.Fatalf("error = %v, want a decode error", err)
	}
}

func TestChatTimeout(t *testing.T) {
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		// Read the body first: Go's server only notices a client disconnect
		// (and cancels r.Context) once the request body has been read.
		_, _ = io.Copy(io.Discard, r.Body)
		select { // a provider that is too slow, but stops when the caller hangs up
		case <-time.After(5 * time.Second):
		case <-r.Context().Done():
		}
	})

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := p.Chat(ctx, testRequest())

	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("error = %v, want context.DeadlineExceeded", err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Errorf("Chat took %v, want it to give up at the 50ms deadline", elapsed)
	}
}

// TestChatReusesConnections checks that the response body is fully read and
// closed, so the second call reuses the first call's connection.
func TestChatReusesConnections(t *testing.T) {
	// Send the JSON, then the trailing newline (as json.Encoder writes) in a
	// separate chunk. The decoder stops after the JSON value without reading the
	// newline, so unless Chat drains the body, the connection can't be reused.
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, okResponse)
		w.(http.Flusher).Flush()
		time.Sleep(20 * time.Millisecond)
		_, _ = io.WriteString(w, "\n")
	})

	var reused []bool
	for range 2 {
		trace := &httptrace.ClientTrace{
			GotConn: func(info httptrace.GotConnInfo) { reused = append(reused, info.Reused) },
		}
		ctx := httptrace.WithClientTrace(context.Background(), trace)
		if _, err := p.Chat(ctx, testRequest()); err != nil {
			t.Fatalf("Chat returned error: %v", err)
		}
	}

	if !slices.Equal(reused, []bool{false, true}) {
		t.Errorf("connection reused = %v, want [false true]", reused)
	}
}
