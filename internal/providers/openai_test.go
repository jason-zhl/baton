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
	"strings"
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

// sseHandler returns a handler that sends each of lines as-is, flushing after each.
func sseHandler(lines ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, l := range lines {
			_, _ = io.WriteString(w, l)
			w.(http.Flusher).Flush()
		}
	}
}

func chunkJSON(content string) string {
	return `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",` +
		`"choices":[{"index":0,"delta":{"content":"` + content + `"},"finish_reason":null}]}`
}

// recvAll reads s until Recv returns an error, and returns the joined content
// and that error.
func recvAll(t *testing.T, s Stream) (string, error) {
	t.Helper()
	var content strings.Builder
	for {
		c, err := s.Recv()
		if err != nil {
			return content.String(), err
		}
		if len(c.Choices) != 1 {
			t.Fatalf("chunk has %d choices, want 1", len(c.Choices))
		}
		content.WriteString(c.Choices[0].Delta.Content)
	}
}

func TestChatStreamReceivesChunks(t *testing.T) {
	var gotStream any
	var gotAccept string
	sse := sseHandler(
		": keep-alive comment\n\n",
		"data: "+chunkJSON("Hel")+"\n\n",
		"data:"+chunkJSON("lo")+"\r\n\r\n", // no space after "data:", and CRLF line endings
		"event: ignored\n",
		"data: "+chunkJSON("!")+"\n\n",
		"data: [DONE]\n\n",
	)
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		gotAccept = r.Header.Get("Accept")
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("server could not decode request body: %v", err)
		}
		gotStream = body["stream"]
		sse(w, r)
	})

	req := testRequest() // Stream is false here: ChatStream must turn it on
	s, err := p.ChatStream(context.Background(), req)
	if err != nil {
		t.Fatalf("ChatStream returned error: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })

	content, err := recvAll(t, s)
	if !errors.Is(err, io.EOF) {
		t.Fatalf("Recv error = %v, want io.EOF", err)
	}
	if content != "Hello!" {
		t.Errorf("content = %q, want Hello!", content)
	}
	if _, err := s.Recv(); !errors.Is(err, io.EOF) {
		t.Errorf("Recv after [DONE] = %v, want io.EOF again", err)
	}
	if gotStream != true {
		t.Errorf("stream sent as %v, want true", gotStream)
	}
	if gotAccept != "text/event-stream" {
		t.Errorf("Accept = %q, want text/event-stream", gotAccept)
	}
}

func TestChatStreamErrors(t *testing.T) {
	tests := []struct {
		name  string
		lines []string
		check func(t *testing.T, err error)
	}{
		{
			"cut off before [DONE]",
			[]string{"data: " + chunkJSON("Hel") + "\n\n"},
			func(t *testing.T, err error) {
				if !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Errorf("error = %v, want io.ErrUnexpectedEOF", err)
				}
			},
		},
		{
			"error event",
			[]string{"data: " + chunkJSON("Hel") + "\n\n", `data: {"error":{"message":"overloaded","type":"server_error"}}` + "\n\n"},
			func(t *testing.T, err error) {
				var se *StreamError
				if !errors.As(err, &se) || se.Type != "server_error" || se.Message != "overloaded" {
					t.Errorf("error = %v, want *StreamError server_error/overloaded", err)
				}
			},
		},
		{
			"invalid chunk",
			[]string{"data: " + chunkJSON("Hel") + "\n\n", "data: {not json\n\n"},
			func(t *testing.T, err error) {
				var syntaxErr *json.SyntaxError
				if !errors.As(err, &syntaxErr) {
					t.Errorf("error = %v, want a JSON syntax error", err)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newProvider(t, "", sseHandler(tt.lines...))
			s, err := p.ChatStream(context.Background(), testRequest())
			if err != nil {
				t.Fatalf("ChatStream returned error: %v", err)
			}
			t.Cleanup(func() { _ = s.Close() })

			content, err := recvAll(t, s)
			if content != "Hel" {
				t.Errorf("content before the error = %q, want Hel", content)
			}
			tt.check(t, err)
		})
	}
}

func TestChatStreamUpstreamError(t *testing.T) {
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"slow down","type":"rate_limit"}}`)
	})

	s, err := p.ChatStream(context.Background(), testRequest())

	var upErr *UpstreamError
	if !errors.As(err, &upErr) || upErr.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("error = %v, want *UpstreamError with 429", err)
	}
	if s != nil {
		t.Errorf("stream = %v, want nil on error", s)
	}
}

// TestChatStreamCancel checks that cancelling the context unblocks a waiting
// Recv, and that the provider sees the disconnect and can stop generating.
func TestChatStreamCancel(t *testing.T) {
	providerSawCancel := make(chan struct{})
	p := newProvider(t, "", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body) // so the server notices the disconnect
		_, _ = io.WriteString(w, "data: "+chunkJSON("Hel")+"\n\n")
		w.(http.Flusher).Flush()
		select { // a stalled provider
		case <-time.After(5 * time.Second):
		case <-r.Context().Done():
			close(providerSawCancel)
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s, err := p.ChatStream(ctx, testRequest())
	if err != nil {
		t.Fatalf("ChatStream returned error: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })

	if _, err := s.Recv(); err != nil {
		t.Fatalf("first Recv returned error: %v", err)
	}

	time.AfterFunc(50*time.Millisecond, cancel) // cancel while the next Recv is blocked
	start := time.Now()
	_, err = s.Recv()
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Recv error = %v, want context.Canceled", err)
	}
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Errorf("Recv took %v, want it to return soon after cancel", elapsed)
	}

	select {
	case <-providerSawCancel:
	case <-time.After(time.Second):
		t.Error("provider never saw the cancellation")
	}
}
