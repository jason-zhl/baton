package providers

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/jason-zhl/baton/internal/api"
)

func newAnthropic(t *testing.T, handler http.HandlerFunc) *Anthropic {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return NewAnthropic("anthropic", srv.URL+"/v1", "sk-ant-test", srv.Client())
}

func fixture(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// captured is what the fake Anthropic server received.
type captured struct {
	path    string
	headers http.Header
	body    map[string]any
}

// capturing returns a handler that records the request into c, then replies with reply.
func capturing(t *testing.T, c *captured, reply string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		c.path, c.headers = r.URL.Path, r.Header.Clone()
		if err := json.NewDecoder(r.Body).Decode(&c.body); err != nil {
			t.Errorf("server could not decode request: %v", err)
		}
		_, _ = io.WriteString(w, reply)
	}
}

func TestAnthropicChatTranslatesRequest(t *testing.T) {
	var got captured
	p := newAnthropic(t, capturing(t, &got, fixture(t, "anthropic_message.json")))

	req := api.ChatRequest{
		Model: "claude-opus-5-5",
		Messages: []api.Message{
			{Role: "system", Content: "Be brief."},
			{Role: "user", Content: "Hi"},
			{Role: "developer", Content: "Use English."},
			{Role: "user", Content: "How are you?"},
		},
		Temperature: ptr(0.2),
		TopP:        ptr(0.9),
	}
	if _, err := p.Chat(context.Background(), req); err != nil {
		t.Fatalf("Chat: %v", err)
	}

	if got.path != "/v1/messages" {
		t.Errorf("path = %q, want /v1/messages", got.path)
	}
	for header, want := range map[string]string{
		"x-api-key":         "sk-ant-test",
		"anthropic-version": anthropicVersion,
		"anthropic-beta":    anthropicFallbackBeta,
		"Content-Type":      "application/json",
		"Authorization":     "",
	} {
		if v := got.headers.Get(header); v != want {
			t.Errorf("%s = %q, want %q", header, v, want)
		}
	}

	if got.body["system"] != "Be brief.\n\nUse English." {
		t.Errorf("system = %q, want both system messages joined", got.body["system"])
	}
	msgs, _ := got.body["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages = %v, want the two user messages merged into one", got.body["messages"])
	}
	if m := msgs[0].(map[string]any); m["role"] != "user" || m["content"] != "Hi\n\nHow are you?" {
		t.Errorf("message = %v, want merged user message", m)
	}
	if got.body["max_tokens"] != float64(defaultMaxTokens) {
		t.Errorf("max_tokens = %v, want default %d", got.body["max_tokens"], defaultMaxTokens)
	}
	if got.body["fallbacks"] != "default" {
		t.Errorf("fallbacks = %v, want default", got.body["fallbacks"])
	}
	for _, field := range []string{"temperature", "top_p", "stream"} {
		if _, ok := got.body[field]; ok {
			t.Errorf("%s was sent, want it left out", field)
		}
	}
}

func TestAnthropicRequestOptions(t *testing.T) {
	var got captured
	p := newAnthropic(t, capturing(t, &got, fixture(t, "anthropic_message.json")))

	req := api.ChatRequest{
		Model:     "claude-haiku-5-5", // not a fallback model
		Messages:  []api.Message{{Role: "user", Content: "Hi"}},
		MaxTokens: ptr(256),
	}
	if _, err := p.Chat(context.Background(), req); err != nil {
		t.Fatalf("Chat: %v", err)
	}

	if got.body["max_tokens"] != float64(256) {
		t.Errorf("max_tokens = %v, want the client's 256", got.body["max_tokens"])
	}
	if _, ok := got.body["fallbacks"]; ok {
		t.Error("fallbacks sent for a model that doesn't support it")
	}
	if v := got.headers.Get("anthropic-beta"); v != "" {
		t.Errorf("anthropic-beta = %q, want none", v)
	}
	if _, ok := got.body["system"]; ok {
		t.Error("empty system was sent")
	}
}

func TestAnthropicChatResponse(t *testing.T) {
	p := newAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, fixture(t, "anthropic_message.json"))
	})

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}

	if resp.ID != "msg_011CiFyHhkza7Yit7x2nZ8qw" || resp.Object != "chat.completion" || resp.Model != "claude-opus-5-5" || resp.Created == 0 {
		t.Errorf("response = %+v", resp)
	}
	if len(resp.Choices) != 1 {
		t.Fatalf("got %d choices, want 1", len(resp.Choices))
	}
	c := resp.Choices[0]
	if c.Message.Role != "assistant" || c.Message.Content != "Hi there, hope you're well!" {
		t.Errorf("message = %+v, want only the text", c.Message)
	}
	if c.FinishReason != "stop" {
		t.Errorf("finish_reason = %q, want stop", c.FinishReason)
	}
	if want := (api.Usage{PromptTokens: 16, CompletionTokens: 87, TotalTokens: 103}); resp.Usage != want {
		t.Errorf("usage = %+v, want %+v", resp.Usage, want)
	}
}

func TestAnthropicFinishReason(t *testing.T) {
	for stop, want := range map[string]string{
		"end_turn":      "stop",
		"stop_sequence": "stop",
		"pause_turn":    "stop",
		"max_tokens":    "length",
		"tool_use":      "tool_calls",
		"refusal":       "content_filter",
		"something_new": "stop",
	} {
		if got := anthropicFinishReason(stop); got != want {
			t.Errorf("anthropicFinishReason(%q) = %q, want %q", stop, got, want)
		}
	}
}

func TestAnthropicRequestErrors(t *testing.T) {
	called := false
	p := newAnthropic(t, func(w http.ResponseWriter, r *http.Request) { called = true })

	for name, msgs := range map[string][]api.Message{
		"unsupported role": {{Role: "user", Content: "Hi"}, {Role: "tool", Content: "42"}},
		"only system":      {{Role: "system", Content: "Be brief."}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := p.Chat(context.Background(), api.ChatRequest{Model: "m", Messages: msgs})
			var reqErr *RequestError
			if !errors.As(err, &reqErr) {
				t.Errorf("error = %v, want *RequestError", err)
			}
		})
	}
	if called {
		t.Error("the provider was called for a request that can't be translated")
	}
}

func TestAnthropicUpstreamError(t *testing.T) {
	tests := []struct {
		name, body       string
		status           int
		wantType, wantIn string
	}{
		{
			"anthropic error body", `{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"},"request_id":"req_1"}`,
			http.StatusBadRequest, "invalid_request_error", "max_tokens: too large",
		},
		{"overloaded", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, 529, "overloaded_error", "Overloaded"},
		{"not JSON", "Bad Gateway", http.StatusBadGateway, "upstream_error", "Bad Gateway"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.status)
				_, _ = io.WriteString(w, tt.body)
			})

			_, err := p.Chat(context.Background(), testRequest())

			var upErr *UpstreamError
			if !errors.As(err, &upErr) || upErr.StatusCode != tt.status {
				t.Fatalf("error = %v, want *UpstreamError with %d", err, tt.status)
			}
			var body struct {
				Error struct{ Type, Message string } `json:"error"`
			}
			if err := json.Unmarshal(upErr.Body, &body); err != nil {
				t.Fatalf("body %s is not JSON: %v", upErr.Body, err)
			}
			if body.Error.Type != tt.wantType || !strings.Contains(body.Error.Message, tt.wantIn) {
				t.Errorf("body = %s, want OpenAI shape with type %q", upErr.Body, tt.wantType)
			}
		})
	}
}

func TestAnthropicStream(t *testing.T) {
	var got captured
	p := newAnthropic(t, capturing(t, &got, fixture(t, "anthropic_stream.txt")))

	s, err := p.ChatStream(context.Background(), api.ChatRequest{Model: "claude-opus-5-5", Messages: []api.Message{{Role: "user", Content: "Hi"}}})
	if err != nil {
		t.Fatalf("ChatStream: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })

	type want struct {
		role, content, finish string
	}
	wants := []want{{role: "assistant"}, {content: "Hi there, h"}, {content: "ope you're well!"}, {finish: "stop"}}
	for i, w := range wants {
		c, err := s.Recv()
		if err != nil {
			t.Fatalf("Recv %d: %v", i, err)
		}
		if c.ID != "msg_011CiFyHoPL2AhkSQVyUUuie" || c.Model != "claude-opus-5-5" || c.Object != "chat.completion.chunk" || c.Created == 0 {
			t.Errorf("chunk %d header = %+v", i, c)
		}
		ch := c.Choices[0]
		finish := ""
		if ch.FinishReason != nil {
			finish = *ch.FinishReason
		}
		if g := (want{ch.Delta.Role, ch.Delta.Content, finish}); g != w {
			t.Errorf("chunk %d = %+v, want %+v", i, g, w)
		}
	}
	for range 2 {
		if _, err := s.Recv(); !errors.Is(err, io.EOF) {
			t.Fatalf("Recv after message_stop = %v, want io.EOF", err)
		}
	}

	if got.body["stream"] != true || got.body["max_tokens"] != float64(defaultMaxTokensSSE) {
		t.Errorf("stream = %v, max_tokens = %v, want true and %d", got.body["stream"], got.body["max_tokens"], defaultMaxTokensSSE)
	}
	if got.headers.Get("Accept") != "text/event-stream" {
		t.Errorf("Accept = %q", got.headers.Get("Accept"))
	}
}

func TestAnthropicStreamErrors(t *testing.T) {
	const start = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"x\"}}\n\n"
	tests := []struct {
		name  string
		body  string
		check func(t *testing.T, err error)
	}{
		{"cut off before message_stop", start, func(t *testing.T, err error) {
			if !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Errorf("err = %v, want io.ErrUnexpectedEOF", err)
			}
		}},
		{"error event", start + "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
			func(t *testing.T, err error) {
				var se *StreamError
				if !errors.As(err, &se) || se.Type != "overloaded_error" {
					t.Errorf("err = %v, want *StreamError overloaded_error", err)
				}
			}},
		{"invalid event", start + "data: {nope\n\n", func(t *testing.T, err error) {
			var syntaxErr *json.SyntaxError
			if !errors.As(err, &syntaxErr) {
				t.Errorf("err = %v, want a JSON syntax error", err)
			}
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newAnthropic(t, func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, tt.body) })
			s, err := p.ChatStream(context.Background(), testRequest())
			if err != nil {
				t.Fatalf("ChatStream: %v", err)
			}
			t.Cleanup(func() { _ = s.Close() })

			if c, err := s.Recv(); err != nil || c.Choices[0].Delta.Role != "assistant" {
				t.Fatalf("first Recv = %+v, %v; want the role chunk", c, err)
			}
			_, err = s.Recv()
			tt.check(t, err)
		})
	}
}

// TestAnthropicChatBlocksAndUsage: text blocks are joined, other blocks skipped,
// and cached input counts toward prompt tokens.
func TestAnthropicChatBlocksAndUsage(t *testing.T) {
	p := newAnthropic(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"id":"m","model":"x","stop_reason":"end_turn","content":[
			{"type":"thinking","thinking":"secret reasoning"},
			{"type":"some_future_block","text":"internal"},
			{"type":"text","text":"Hello"},
			{"type":"text","text":" there!"}],
			"usage":{"input_tokens":10,"cache_read_input_tokens":100,"cache_creation_input_tokens":5,"output_tokens":7}}`)
	})

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if got := resp.Choices[0].Message.Content; got != "Hello there!" {
		t.Errorf("content = %q, want only the text blocks, joined", got)
	}
	// prompt = input 10 + cache read 100 + cache creation 5
	if want := (api.Usage{PromptTokens: 115, CompletionTokens: 7, TotalTokens: 122}); resp.Usage != want {
		t.Errorf("usage = %+v, want %+v", resp.Usage, want)
	}
}
