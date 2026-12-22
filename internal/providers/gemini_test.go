package providers

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jason-zhl/baton/internal/api"
)

func newGemini(t *testing.T, handler http.HandlerFunc) *Gemini {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return NewGemini("gemini", srv.URL+"/v1beta", "gm-test", srv.Client())
}

// geminiCapture records what the fake Gemini server received.
type geminiCapture struct {
	path, query string
	headers     http.Header
	body        map[string]any
}

func geminiCapturing(t *testing.T, c *geminiCapture, reply string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		c.path, c.query, c.headers = r.URL.Path, r.URL.RawQuery, r.Header.Clone()
		if err := json.NewDecoder(r.Body).Decode(&c.body); err != nil {
			t.Errorf("server could not decode request: %v", err)
		}
		_, _ = io.WriteString(w, reply)
	}
}

// geminiThinkingReply has thought parts, several text parts and cached tokens.
const geminiThinkingReply = `{"responseId":"r1","modelVersion":"gemini-test-001",
	"candidates":[{"content":{"role":"model","parts":[
		{"text":"secret reasoning","thought":true},
		{"text":"Hello"},
		{"text":" there!"}]},
	"finishReason":"STOP"}],
	"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"thoughtsTokenCount":40,"cachedContentTokenCount":4,"totalTokenCount":55}}`

func TestGeminiTranslatesRequest(t *testing.T) {
	var got geminiCapture
	p := newGemini(t, geminiCapturing(t, &got, fixture(t, "gemini_message.json")))

	req := api.ChatRequest{
		Model: "gemini-test",
		Messages: []api.Message{
			{Role: "system", Content: "Be brief."},
			{Role: "user", Content: "Hi"},
			{Role: "assistant", Content: "Hello."},
			{Role: "user", Content: "How are you?"},
		},
		Temperature: ptr(0.2),
		TopP:        ptr(0.9),
		MaxTokens:   ptr(256),
	}
	if _, err := p.Chat(context.Background(), req); err != nil {
		t.Fatalf("Chat: %v", err)
	}

	if got.path != "/v1beta/models/gemini-test:generateContent" || got.query != "" {
		t.Errorf("url = %s?%s", got.path, got.query)
	}
	if v := got.headers.Get("x-goog-api-key"); v != "gm-test" {
		t.Errorf("x-goog-api-key = %q", v)
	}
	if v := got.headers.Get("Authorization"); v != "" {
		t.Errorf("Authorization = %q, want none", v)
	}

	want := `{
		"contents":[
			{"role":"user","parts":[{"text":"Hi"}]},
			{"role":"model","parts":[{"text":"Hello."}]},
			{"role":"user","parts":[{"text":"How are you?"}]}],
		"systemInstruction":{"parts":[{"text":"Be brief."}]},
		"generationConfig":{"maxOutputTokens":256,"temperature":0.2,"topP":0.9}}`
	assertJSON(t, got.body, want)
}

func TestGeminiRequestLeavesOutUnset(t *testing.T) {
	var got geminiCapture
	p := newGemini(t, geminiCapturing(t, &got, fixture(t, "gemini_message.json")))

	req := api.ChatRequest{Model: "gemini-test", Messages: []api.Message{{Role: "user", Content: "Hi"}}}
	if _, err := p.Chat(context.Background(), req); err != nil {
		t.Fatalf("Chat: %v", err)
	}
	assertJSON(t, got.body, `{"contents":[{"role":"user","parts":[{"text":"Hi"}]}]}`)
}

func TestGeminiChatResponse(t *testing.T) {
	p := newGemini(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, fixture(t, "gemini_message.json"))
	})

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if resp.ID != "G_Mpa4cTt4XK0w-339KRDw" || resp.Object != "chat.completion" || resp.Model != "gemini-3.5-flash-lite" || resp.Created == 0 {
		t.Errorf("response = %+v", resp)
	}
	c := resp.Choices[0]
	if c.Message.Role != "assistant" || c.Message.Content != "Hello, how are you today?" || c.FinishReason != "stop" {
		t.Errorf("choice = %+v", c)
	}
	if want := (api.Usage{PromptTokens: 7, CompletionTokens: 7, TotalTokens: 14}); resp.Usage != want {
		t.Errorf("usage = %+v, want %+v", resp.Usage, want)
	}
}

// TestGeminiChatPartsAndUsage: thought parts are skipped, text parts joined,
// and thinking tokens count as completion tokens.
func TestGeminiChatPartsAndUsage(t *testing.T) {
	p := newGemini(t, func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, geminiThinkingReply) })

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if resp.ID != "r1" || resp.Model != "gemini-test-001" {
		t.Errorf("response = %+v", resp)
	}
	c := resp.Choices[0]
	if c.Message.Role != "assistant" || c.Message.Content != "Hello there!" {
		t.Errorf("message = %+v, want the non-thought parts, joined", c.Message)
	}
	if c.FinishReason != "stop" {
		t.Errorf("finish_reason = %q, want stop", c.FinishReason)
	}
	// completion = candidates 5 + thoughts 40; cached tokens are already in the prompt count
	if want := (api.Usage{PromptTokens: 10, CompletionTokens: 45, TotalTokens: 55}); resp.Usage != want {
		t.Errorf("usage = %+v, want %+v", resp.Usage, want)
	}
}

func TestGeminiChatBlockedPrompt(t *testing.T) {
	p := newGemini(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":3}}`)
	})

	resp, err := p.Chat(context.Background(), testRequest())
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if c := resp.Choices[0]; c.Message.Content != "" || c.FinishReason != "content_filter" {
		t.Errorf("choice = %+v, want empty content_filter", c)
	}
	if resp.ID == "" || resp.Model != testRequest().Model {
		t.Errorf("id = %q, model = %q, want a generated id and the requested model", resp.ID, resp.Model)
	}
}

func TestGeminiFinishReason(t *testing.T) {
	for reason, want := range map[string]string{
		"STOP":               "stop",
		"MAX_TOKENS":         "length",
		"SAFETY":             "content_filter",
		"RECITATION":         "content_filter",
		"PROHIBITED_CONTENT": "content_filter",
		"OTHER":              "stop",
		"SOMETHING_NEW":      "stop",
	} {
		if got := geminiFinishReason(reason); got != want {
			t.Errorf("geminiFinishReason(%q) = %q, want %q", reason, got, want)
		}
	}
}

func TestGeminiRequestErrors(t *testing.T) {
	called := false
	p := newGemini(t, func(w http.ResponseWriter, r *http.Request) { called = true })

	_, err := p.Chat(context.Background(), api.ChatRequest{Model: "m", Messages: []api.Message{{Role: "tool", Content: "42"}}})
	var reqErr *RequestError
	if !errors.As(err, &reqErr) {
		t.Errorf("error = %v, want *RequestError", err)
	}
	if called {
		t.Error("the provider was called for a request that can't be translated")
	}
}

func TestGeminiUpstreamError(t *testing.T) {
	tests := []struct {
		name, body       string
		status           int
		wantType, wantIn string
	}{
		{
			"gemini error body", `{"error":{"code":400,"message":"API key not valid.","status":"INVALID_ARGUMENT"}}`,
			http.StatusBadRequest, "INVALID_ARGUMENT", "API key not valid.",
		},
		{"not JSON", "Bad Gateway", http.StatusBadGateway, "upstream_error", "Bad Gateway"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newGemini(t, func(w http.ResponseWriter, r *http.Request) {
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

func TestGeminiStream(t *testing.T) {
	var got geminiCapture
	p := newGemini(t, geminiCapturing(t, &got, fixture(t, "gemini_stream.txt")))

	s, err := p.ChatStream(context.Background(), api.ChatRequest{Model: "gemini-test", Messages: []api.Message{{Role: "user", Content: "Hi"}}})
	if err != nil {
		t.Fatalf("ChatStream: %v", err)
	}
	t.Cleanup(func() { _ = s.Close() })

	type want struct {
		role, content, finish string
	}
	wants := []want{
		{role: "assistant"},
		{content: "Rivers flow from"},
		{content: " high mountains down to the vast ocean. \nThey carve deep valleys and shape"},
		{content: " the landscape over thousands of years. \nThese moving waters provide essential habitats for plants, animals, and human communities."},
		{finish: "stop"}, // the last event's only part is empty text with a thoughtSignature
	}
	for i, w := range wants {
		c, err := s.Recv()
		if err != nil {
			t.Fatalf("Recv %d: %v", i, err)
		}
		if c.ID != "HfMpa4b2PPvBytMP5uOcqA0" || c.Model != "gemini-3.5-flash-lite" || c.Object != "chat.completion.chunk" || c.Created == 0 {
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
			t.Fatalf("Recv after finish = %v, want io.EOF", err)
		}
	}

	if got.path != "/v1beta/models/gemini-test:streamGenerateContent" || got.query != "alt=sse" {
		t.Errorf("url = %s?%s", got.path, got.query)
	}
	if got.headers.Get("Accept") != "text/event-stream" {
		t.Errorf("Accept = %q", got.headers.Get("Accept"))
	}
}

func TestGeminiStreamEnds(t *testing.T) {
	const first = `data: {"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}` + "\n\n"
	tests := []struct {
		name  string
		body  string
		want  []string // content of each chunk after the role chunk; "finish:x" for a finish chunk
		check func(t *testing.T, err error)
	}{
		{"cut off before finishReason", first, []string{"Hi"}, func(t *testing.T, err error) {
			if !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Errorf("err = %v, want io.ErrUnexpectedEOF", err)
			}
		}},
		{"error event", first + `data: {"error":{"code":503,"message":"Overloaded","status":"UNAVAILABLE"}}` + "\n\n", []string{"Hi"},
			func(t *testing.T, err error) {
				var se *StreamError
				if !errors.As(err, &se) || se.Type != "UNAVAILABLE" {
					t.Errorf("err = %v, want *StreamError UNAVAILABLE", err)
				}
			}},
		{"invalid event", first + "data: {nope\n\n", []string{"Hi"}, func(t *testing.T, err error) {
			var syntaxErr *json.SyntaxError
			if !errors.As(err, &syntaxErr) {
				t.Errorf("err = %v, want a JSON syntax error", err)
			}
		}},
		{"thought parts skipped", `data: {"candidates":[{"content":{"parts":[{"text":"thinking","thought":true},{"text":"Hi"}]},"finishReason":"STOP"}]}` + "\n\n",
			[]string{"Hi", "finish:stop"}, func(t *testing.T, err error) {
				if !errors.Is(err, io.EOF) {
					t.Errorf("err = %v, want io.EOF", err)
				}
			}},
		{"blocked prompt", `data: {"promptFeedback":{"blockReason":"SAFETY"}}` + "\n\n", []string{"finish:content_filter"},
			func(t *testing.T, err error) {
				if !errors.Is(err, io.EOF) {
					t.Errorf("err = %v, want io.EOF", err)
				}
			}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := newGemini(t, func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, tt.body) })
			s, err := p.ChatStream(context.Background(), testRequest())
			if err != nil {
				t.Fatalf("ChatStream: %v", err)
			}
			t.Cleanup(func() { _ = s.Close() })

			c, err := s.Recv()
			if err != nil || c.Choices[0].Delta.Role != "assistant" || c.ID == "" {
				t.Fatalf("first Recv = %+v, %v; want the role chunk with an id", c, err)
			}
			for _, w := range tt.want {
				c, err := s.Recv()
				if err != nil {
					t.Fatalf("Recv: %v, want %q", err, w)
				}
				g := c.Choices[0].Delta.Content
				if fr := c.Choices[0].FinishReason; fr != nil {
					g = "finish:" + *fr
				}
				if g != w {
					t.Errorf("chunk = %q, want %q", g, w)
				}
			}
			_, err = s.Recv()
			tt.check(t, err)
		})
	}
}

// assertJSON compares a decoded body with the JSON in want.
func assertJSON(t *testing.T, got map[string]any, want string) {
	t.Helper()
	var w map[string]any
	if err := json.Unmarshal([]byte(want), &w); err != nil {
		t.Fatal(err)
	}
	gb, _ := json.Marshal(got)
	wb, _ := json.Marshal(w)
	if string(gb) != string(wb) {
		t.Errorf("body =\n%s\nwant\n%s", gb, wb)
	}
}
