package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jason-zhl/baton/internal/api"
	"github.com/jason-zhl/baton/internal/providers"
	"github.com/jason-zhl/baton/internal/router"
)

// fakeProvider is a Provider for tests: it returns whatever the test sets,
// or calls chatFn if set. No network involved.
type fakeProvider struct {
	resp   *api.ChatResponse
	err    error
	chatFn func(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error)
	gotReq api.ChatRequest

	stream    *fakeStream // returned by ChatStream
	streamErr error       // if set, ChatStream fails with it instead
}

func (f *fakeProvider) Name() string { return "fake" }

func (f *fakeProvider) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	f.gotReq = req
	if f.chatFn != nil {
		return f.chatFn(ctx, req)
	}
	return f.resp, f.err
}

func (f *fakeProvider) ChatStream(ctx context.Context, req api.ChatRequest) (providers.Stream, error) {
	f.gotReq = req
	if f.streamErr != nil {
		return nil, f.streamErr
	}
	f.stream.ctx = ctx
	return f.stream, nil
}

// fakeStream calls recv for each Recv, with the stream's context and a count
// of earlier calls.
type fakeStream struct {
	ctx    context.Context
	recv   func(ctx context.Context, i int) (*api.ChatChunk, error)
	calls  int
	closed atomic.Bool // atomic: in the server test, Close runs on the server's goroutine
}

func (s *fakeStream) Recv() (*api.ChatChunk, error) {
	i := s.calls
	s.calls++
	return s.recv(s.ctx, i)
}

func (s *fakeStream) Close() error {
	s.closed.Store(true)
	return nil
}

func contentChunk(content string) *api.ChatChunk {
	return &api.ChatChunk{
		ID: "c1", Object: "chat.completion.chunk", Model: "fast",
		Choices: []api.ChunkChoice{{Delta: api.Delta{Content: content}}},
	}
}

// scripted returns a stream that waits gap before each Recv, then sends one
// chunk per entry in contents, then returns end. A nil end means the provider
// stalls: Recv blocks until the context ends.
func scripted(gap time.Duration, end error, contents ...string) *fakeStream {
	return &fakeStream{recv: func(ctx context.Context, i int) (*api.ChatChunk, error) {
		select {
		case <-time.After(gap):
		case <-ctx.Done():
			return nil, ctx.Err()
		}
		if i < len(contents) {
			return contentChunk(contents[i]), nil
		}
		if end != nil {
			return nil, end
		}
		<-ctx.Done()
		return nil, ctx.Err()
	}}
}

const streamBody = `{"model":"fast","messages":[{"role":"user","content":"hi"}],"stream":true}`

// doStream sends a streaming request through the full router.
func doStream(t *testing.T, p providers.Provider, idleTimeout time.Duration) *httptest.ResponseRecorder {
	t.Helper()
	s := newServer(p, time.Second, idleTimeout)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(streamBody))
	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, req)
	return rec
}

// sseEvent is one event of a recorded stream: a content chunk, an error, or [DONE].
type sseEvent struct {
	content string
	errType string
	done    bool
}

// parseSSE splits a recorded SSE body into events. It fails the test on
// anything that isn't a "data: ...\n\n" event.
func parseSSE(t *testing.T, body string) []sseEvent {
	t.Helper()
	if body == "" {
		return nil
	}
	if !strings.HasSuffix(body, "\n\n") {
		t.Fatalf("body does not end with a blank line: %q", body)
	}
	var events []sseEvent
	for _, raw := range strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		data, ok := strings.CutPrefix(raw, "data: ")
		if !ok {
			t.Fatalf("event has no data prefix: %q", raw)
		}
		if data == "[DONE]" {
			events = append(events, sseEvent{done: true})
			continue
		}
		var ev struct {
			Choices []api.ChunkChoice `json:"choices"`
			Error   *struct {
				Type string `json:"type"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			t.Fatalf("event is not valid JSON: %v; data: %s", err, data)
		}
		switch {
		case ev.Error != nil:
			events = append(events, sseEvent{errType: ev.Error.Type})
		case len(ev.Choices) == 1:
			events = append(events, sseEvent{content: ev.Choices[0].Delta.Content})
		default:
			t.Fatalf("event is neither a chunk nor an error: %s", data)
		}
	}
	return events
}

// upstreamModel is the provider's name for the "fast" alias. It differs from
// the alias so tests can check the gateway rewrites the model.
const upstreamModel = "upstream-fast"

// newServer returns a server whose router sends the "fast" alias to p.
func newServer(p providers.Provider, timeout, streamIdleTimeout time.Duration) *server {
	rt := router.NewStatic(map[string][]router.Target{
		"fast": {{Provider: p, Model: upstreamModel}},
	})
	return &server{router: rt, timeout: timeout, streamIdleTimeout: streamIdleTimeout}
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
	s := newServer(p, timeout, time.Second)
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
		{"missing model", `{"messages":[{"role":"user","content":"hi"}]}`},
		{"empty messages, streaming", `{"model":"fast","messages":[],"stream":true}`},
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
		{"request can't be translated", &providers.RequestError{Message: "role \"tool\" is not supported"}, http.StatusBadRequest, "invalid_request_error"},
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
	s := newServer(p, time.Minute, time.Second)

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // the client has already disconnected
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(validBody)).WithContext(ctx)
	rec := httptest.NewRecorder()

	s.chat(rec, req)

	if rec.Body.Len() != 0 {
		t.Errorf("wrote %q, want nothing for a cancelled client", rec.Body)
	}
}

func TestChatStreamRelay(t *testing.T) {
	p := &fakeProvider{stream: scripted(0, io.EOF, "Hel", "lo")}

	rec := doStream(t, p, time.Second)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body)
	}
	for header, want := range map[string]string{
		"Content-Type":     "text/event-stream",
		"Cache-Control":    "no-cache",
		"X-Baton-Provider": "fake",
	} {
		if got := rec.Header().Get(header); got != want {
			t.Errorf("%s = %q, want %q", header, got, want)
		}
	}
	if rec.Header().Get("X-Baton-Request-Id") == "" {
		t.Error("X-Baton-Request-Id is missing")
	}
	if !rec.Flushed {
		t.Error("response was never flushed")
	}

	want := []sseEvent{{content: "Hel"}, {content: "lo"}, {done: true}}
	if got := parseSSE(t, rec.Body.String()); !slices.Equal(got, want) {
		t.Errorf("events = %+v, want %+v", got, want)
	}
	if !p.gotReq.Stream {
		t.Error("provider got stream=false, want true")
	}
	if !p.stream.closed.Load() {
		t.Error("stream was not closed")
	}
}

// TestChatStreamNoChunks: [DONE] straight away is odd, but a valid empty stream.
func TestChatStreamNoChunks(t *testing.T) {
	rec := doStream(t, &fakeProvider{stream: scripted(0, io.EOF)}, time.Second)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if got, want := parseSSE(t, rec.Body.String()), []sseEvent{{done: true}}; !slices.Equal(got, want) {
		t.Errorf("events = %+v, want %+v", got, want)
	}
}

// TestChatStreamFailsBeforeFirstChunk: nothing has been sent yet, so the
// client gets a normal JSON error with a real status code.
func TestChatStreamFailsBeforeFirstChunk(t *testing.T) {
	tests := []struct {
		name       string
		p          *fakeProvider
		wantStatus int
		wantType   string
	}{
		{
			"provider 5xx",
			&fakeProvider{streamErr: &providers.UpstreamError{StatusCode: 500, Body: []byte(`{}`)}},
			http.StatusBadGateway, "upstream_error",
		},
		{
			"provider 4xx passed through",
			&fakeProvider{streamErr: &providers.UpstreamError{
				StatusCode: 429, Body: []byte(`{"error":{"message":"slow down","type":"rate_limit_error"}}`),
			}},
			http.StatusTooManyRequests, "rate_limit_error",
		},
		{
			"first Recv fails",
			&fakeProvider{stream: scripted(0, errors.New("connection reset"))},
			http.StatusBadGateway, "upstream_error",
		},
		{
			"provider stalls before first chunk",
			&fakeProvider{stream: scripted(0, nil)},
			http.StatusGatewayTimeout, "timeout",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			start := time.Now()
			rec := doStream(t, tt.p, 50*time.Millisecond)

			if rec.Code != tt.wantStatus {
				t.Errorf("status = %d, want %d", rec.Code, tt.wantStatus)
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", ct)
			}
			if got := errorType(t, rec); got != tt.wantType {
				t.Errorf("error type = %q, want %q", got, tt.wantType)
			}
			if tt.p.stream != nil && !tt.p.stream.closed.Load() {
				t.Error("stream was not closed")
			}
			if elapsed := time.Since(start); elapsed > time.Second {
				t.Errorf("took %v, want the 50ms idle timeout to cut it off", elapsed)
			}
		})
	}
}

// TestChatStreamFailsMidway: the 200 is already sent, so the failure becomes
// an error event, and the stream ends without [DONE].
func TestChatStreamFailsMidway(t *testing.T) {
	tests := []struct {
		name     string
		end      error // nil: the provider stalls
		wantType string
	}{
		{"provider error event", &providers.StreamError{Message: "overloaded", Type: "server_error"}, "server_error"},
		{"connection dropped", errors.New("unexpected EOF"), "upstream_error"},
		{"provider stalls", nil, "timeout"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := &fakeProvider{stream: scripted(0, tt.end, "Hel")}

			rec := doStream(t, p, 50*time.Millisecond)

			if rec.Code != http.StatusOK {
				t.Errorf("status = %d, want 200 (already sent before the failure)", rec.Code)
			}
			want := []sseEvent{{content: "Hel"}, {errType: tt.wantType}}
			if got := parseSSE(t, rec.Body.String()); !slices.Equal(got, want) {
				t.Errorf("events = %+v, want %+v", got, want)
			}
			if !p.stream.closed.Load() {
				t.Error("stream was not closed")
			}
		})
	}
}

// TestChatStreamIdleTimerResets: chunks arrive every 30ms, so the whole stream
// takes longer than the 100ms idle timeout, but no single gap does.
func TestChatStreamIdleTimerResets(t *testing.T) {
	p := &fakeProvider{stream: scripted(30*time.Millisecond, io.EOF, "a", "b", "c", "d", "e")}

	start := time.Now()
	rec := doStream(t, p, 100*time.Millisecond)

	if elapsed := time.Since(start); elapsed < 100*time.Millisecond {
		t.Fatalf("stream took %v; it must outlast the idle timeout for this test to mean anything", elapsed)
	}
	want := []sseEvent{{content: "a"}, {content: "b"}, {content: "c"}, {content: "d"}, {content: "e"}, {done: true}}
	if got := parseSSE(t, rec.Body.String()); !slices.Equal(got, want) {
		t.Errorf("events = %+v, want %+v", got, want)
	}
}

// TestChatStreamClientCancelled: nothing is written once the client has gone.
func TestChatStreamClientCancelled(t *testing.T) {
	p := &fakeProvider{stream: scripted(time.Hour, io.EOF, "Hel")} // only the cancel can end it
	s := newServer(p, time.Second, time.Minute)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(streamBody)).WithContext(ctx)
	rec := httptest.NewRecorder()

	s.chat(rec, req)

	if rec.Body.Len() != 0 {
		t.Errorf("wrote %q, want nothing for a cancelled client", rec.Body)
	}
	if !p.stream.closed.Load() {
		t.Error("stream was not closed")
	}
}

// TestChatStreamOverHTTP runs the gateway as a real server. It checks that the
// first chunk reaches the client while the provider is still holding back the
// rest (so it was flushed, not buffered), and that hanging up cancels the
// upstream stream.
func TestChatStreamOverHTTP(t *testing.T) {
	upstreamCancelled := make(chan struct{})
	stream := &fakeStream{recv: func(ctx context.Context, i int) (*api.ChatChunk, error) {
		if i == 0 {
			return contentChunk("Hel"), nil
		}
		<-ctx.Done() // hold back everything else until the client hangs up
		close(upstreamCancelled)
		return nil, ctx.Err()
	}}
	// The idle timeout only matters if the test fails: it unblocks the handler
	// so srv.Close in Cleanup doesn't wait long.
	s := newServer(&fakeProvider{stream: stream}, time.Second, 3*time.Second)
	srv := httptest.NewServer(s.routes())
	t.Cleanup(srv.Close)

	// Everything up to the first line runs under the 1s limit. Without a flush
	// even the response headers stay buffered, so Post itself would block.
	type result struct {
		resp *http.Response
		line string
		err  error
	}
	got := make(chan result, 1)
	go func() {
		resp, err := srv.Client().Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(streamBody))
		if err != nil {
			got <- result{err: err}
			return
		}
		line, err := bufio.NewReader(resp.Body).ReadString('\n')
		got <- result{resp, line, err}
	}()
	var res result
	select {
	case res = <-got:
	case <-time.After(time.Second):
		t.Fatal("first chunk never arrived: it was buffered, not flushed")
	}
	if res.err != nil {
		t.Fatalf("reading the first chunk: %v", res.err)
	}
	if !strings.HasPrefix(res.line, "data: ") || !strings.Contains(res.line, `"Hel"`) {
		t.Errorf("first line = %q, want the Hel chunk", res.line)
	}

	_ = res.resp.Body.Close() // the client hangs up mid-stream

	select {
	case <-upstreamCancelled:
	case <-time.After(time.Second):
		t.Fatal("the upstream stream was never cancelled after the client hung up")
	}
	deadline := time.Now().Add(time.Second)
	for !stream.closed.Load() && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond) // Close runs as the handler returns
	}
	if !stream.closed.Load() {
		t.Error("stream was not closed")
	}
}

// TestChatUnknownModel: a model with no alias gets a 404, and no provider is called.
func TestChatUnknownModel(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%v", stream), func(t *testing.T) {
			p := &fakeProvider{resp: okResp, stream: scripted(0, io.EOF, "hi")}
			body := fmt.Sprintf(`{"model":"nope","messages":[{"role":"user","content":"hi"}],"stream":%v}`, stream)

			rec := doChat(t, p, time.Second, body)

			if rec.Code != http.StatusNotFound {
				t.Errorf("status = %d, want 404", rec.Code)
			}
			if got := errorType(t, rec); got != "invalid_request_error" {
				t.Errorf("error type = %q, want invalid_request_error", got)
			}
			if !strings.Contains(rec.Body.String(), `\"nope\"`) {
				t.Errorf("error message %s should name the model", rec.Body)
			}
			if p.gotReq.Messages != nil {
				t.Error("provider was called for an unknown model")
			}
		})
	}
}

// TestChatRewritesModel: the provider gets its own model name, not the alias.
func TestChatRewritesModel(t *testing.T) {
	t.Run("non-streaming", func(t *testing.T) {
		p := &fakeProvider{resp: okResp}
		rec := doChat(t, p, time.Second, validBody)

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if p.gotReq.Model != upstreamModel {
			t.Errorf("provider got model %q, want %q", p.gotReq.Model, upstreamModel)
		}
	})
	t.Run("streaming", func(t *testing.T) {
		p := &fakeProvider{stream: scripted(0, io.EOF, "hi")}
		rec := doStream(t, p, time.Second)

		if rec.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200", rec.Code)
		}
		if p.gotReq.Model != upstreamModel {
			t.Errorf("provider got model %q, want %q", p.gotReq.Model, upstreamModel)
		}
	})
}

// TestChatRoutesByModel: two aliases on two providers each reach their own,
// and X-Baton-Provider names the one that answered.
func TestChatRoutesByModel(t *testing.T) {
	a := &namedProvider{fakeProvider: fakeProvider{resp: okResp}, name: "provider-a"}
	b := &namedProvider{fakeProvider: fakeProvider{resp: okResp}, name: "provider-b"}
	s := &server{timeout: time.Second, router: router.NewStatic(map[string][]router.Target{
		"fast":  {{Provider: a, Model: "a-model"}},
		"smart": {{Provider: b, Model: "b-model"}},
	})}

	for _, tt := range []struct {
		alias, wantProvider string
		want, other         *namedProvider
		wantModel           string
	}{
		{"fast", "provider-a", a, b, "a-model"},
		{"smart", "provider-b", b, a, "b-model"},
	} {
		t.Run(tt.alias, func(t *testing.T) {
			a.gotReq, b.gotReq = api.ChatRequest{}, api.ChatRequest{}
			body := `{"model":"` + tt.alias + `","messages":[{"role":"user","content":"hi"}]}`
			rec := httptest.NewRecorder()
			s.routes().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200", rec.Code)
			}
			if got := rec.Header().Get("X-Baton-Provider"); got != tt.wantProvider {
				t.Errorf("X-Baton-Provider = %q, want %q", got, tt.wantProvider)
			}
			if tt.want.gotReq.Model != tt.wantModel {
				t.Errorf("%s got model %q, want %q", tt.wantProvider, tt.want.gotReq.Model, tt.wantModel)
			}
			if tt.other.gotReq.Model != "" {
				t.Errorf("the other provider was called too")
			}
		})
	}
}

// namedProvider is a fakeProvider with a name of its own, for tests with
// more than one provider.
type namedProvider struct {
	fakeProvider
	name string
}

func (n *namedProvider) Name() string { return n.name }
