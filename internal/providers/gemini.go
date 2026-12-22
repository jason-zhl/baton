package providers

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/jason-zhl/baton/internal/api"
)

// Gemini is the adapter for the Gemini generateContent API.
type Gemini struct {
	name    string
	baseURL string // includes /v1beta, e.g. https://generativelanguage.googleapis.com/v1beta
	apiKey  string
	client  *http.Client
}

func NewGemini(name, baseURL, apiKey string, client *http.Client) *Gemini {
	return &Gemini{name: name, baseURL: baseURL, apiKey: apiKey, client: client}
}

func (p *Gemini) Name() string { return p.name }

type geminiRequest struct {
	Contents          []geminiContent `json:"contents"`
	SystemInstruction *geminiContent  `json:"systemInstruction,omitempty"`
	GenerationConfig  *geminiConfig   `json:"generationConfig,omitempty"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiPart struct {
	Text    string `json:"text"`
	Thought bool   `json:"thought,omitempty"`
}

type geminiConfig struct {
	MaxOutputTokens *int     `json:"maxOutputTokens,omitempty"`
	Temperature     *float64 `json:"temperature,omitempty"`
	TopP            *float64 `json:"topP,omitempty"`
}

// geminiResponse is both the Chat response and each stream event.
type geminiResponse struct {
	ResponseID   string `json:"responseId"`
	ModelVersion string `json:"modelVersion"`
	Candidates   []struct {
		Content      geminiContent `json:"content"`
		FinishReason string        `json:"finishReason"`
	} `json:"candidates"`
	PromptFeedback struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
	UsageMetadata struct {
		PromptTokenCount     int `json:"promptTokenCount"`
		CandidatesTokenCount int `json:"candidatesTokenCount"`
		ThoughtsTokenCount   int `json:"thoughtsTokenCount"`
	} `json:"usageMetadata"`
	Error *geminiError `json:"error"`
}

type geminiError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Status  string `json:"status"`
}

// result returns the answer text and the OpenAI finish_reason, "" if not finished.
func (r *geminiResponse) result() (text, finish string) {
	if len(r.Candidates) == 0 {
		if r.PromptFeedback.BlockReason != "" {
			return "", "content_filter"
		}
		return "", ""
	}
	c := r.Candidates[0]
	var b strings.Builder
	for _, part := range c.Content.Parts {
		if !part.Thought {
			b.WriteString(part.Text)
		}
	}
	if c.FinishReason != "" {
		finish = geminiFinishReason(c.FinishReason)
	}
	return b.String(), finish
}

func toGemini(req api.ChatRequest) (geminiRequest, error) {
	system, turns, err := splitMessages(req.Messages)
	if err != nil {
		return geminiRequest{}, err
	}

	var out geminiRequest
	for _, t := range turns {
		role := t.Role
		if role == "assistant" {
			role = "model"
		}
		out.Contents = append(out.Contents, geminiContent{Role: role, Parts: []geminiPart{{Text: t.Content}}})
	}
	if system != "" {
		out.SystemInstruction = &geminiContent{Parts: []geminiPart{{Text: system}}}
	}
	if req.MaxTokens != nil || req.Temperature != nil || req.TopP != nil {
		out.GenerationConfig = &geminiConfig{MaxOutputTokens: req.MaxTokens, Temperature: req.Temperature, TopP: req.TopP}
	}
	return out, nil
}

func (p *Gemini) url(model string, stream bool) string {
	if stream {
		return p.baseURL + "/models/" + url.PathEscape(model) + ":streamGenerateContent?alt=sse"
	}
	return p.baseURL + "/models/" + url.PathEscape(model) + ":generateContent"
}

// post sends req; a non-200 becomes *UpstreamError with an OpenAI-format body.
func (p *Gemini) post(ctx context.Context, req api.ChatRequest) (*http.Response, error) {
	greq, err := toGemini(req)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(greq)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.url(req.Model, req.Stream), bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if req.Stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}
	if p.apiKey != "" {
		httpReq.Header.Set("x-goog-api-key", p.apiKey)
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		defer drainAndClose(resp.Body)
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Body: geminiToOpenAIError(b)}
	}
	return resp, nil
}

// geminiToOpenAIError rewrites a Gemini error body into OpenAI's error shape.
func geminiToOpenAIError(body []byte) []byte {
	var e struct {
		Error geminiError `json:"error"`
	}
	if err := json.Unmarshal(body, &e); err != nil || e.Error.Status == "" {
		e.Error.Status, e.Error.Message = "upstream_error", strings.TrimSpace(string(body))
	}
	out, _ := json.Marshal(map[string]any{"error": map[string]string{"type": e.Error.Status, "message": e.Error.Message}})
	return out
}

func (p *Gemini) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	req.Stream = false

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	defer drainAndClose(resp.Body)

	var gr geminiResponse
	if err := json.NewDecoder(resp.Body).Decode(&gr); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}

	text, finish := gr.result()
	if finish == "" {
		finish = "stop"
	}
	u := gr.UsageMetadata
	completion := u.CandidatesTokenCount + u.ThoughtsTokenCount
	return &api.ChatResponse{
		ID:      orNewID(gr.ResponseID),
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   orDefault(gr.ModelVersion, req.Model),
		Choices: []api.Choice{{
			Message:      api.Message{Role: "assistant", Content: text},
			FinishReason: finish,
		}},
		Usage: api.Usage{
			PromptTokens:     u.PromptTokenCount, // already includes cached tokens
			CompletionTokens: completion,
			TotalTokens:      u.PromptTokenCount + completion,
		},
	}, nil
}

// geminiFinishReason maps a Gemini finishReason to OpenAI's finish_reason.
func geminiFinishReason(reason string) string {
	switch reason {
	case "MAX_TOKENS":
		return "length"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY":
		return "content_filter"
	default: // STOP, OTHER, ...
		return "stop"
	}
}

func (p *Gemini) ChatStream(ctx context.Context, req api.ChatRequest) (Stream, error) {
	req.Stream = true

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	return &geminiStream{sse: newSSEReader(resp.Body), model: req.Model, created: time.Now().Unix()}, nil
}

// geminiStream turns Gemini's response events into OpenAI-format chunks.
// One event can produce several chunks, so they queue in pending.
type geminiStream struct {
	sse      *sseReader
	pending  []*api.ChatChunk
	id       string
	model    string
	created  int64
	started  bool // role chunk queued
	finished bool // finish chunk queued
}

func (s *geminiStream) Recv() (*api.ChatChunk, error) {
	for len(s.pending) == 0 {
		if s.finished {
			return nil, io.EOF
		}
		ev, err := s.sse.next()
		if errors.Is(err, io.EOF) {
			return nil, io.ErrUnexpectedEOF // no finishReason: cut off
		}
		if err != nil {
			return nil, err
		}

		var r geminiResponse
		if err := json.Unmarshal(ev.data, &r); err != nil {
			return nil, fmt.Errorf("decode event: %w", err)
		}
		if r.Error != nil {
			return nil, &StreamError{Type: orDefault(r.Error.Status, "upstream_error"), Message: r.Error.Message}
		}
		s.queue(&r)
	}

	c := s.pending[0]
	s.pending = s.pending[1:]
	return c, nil
}

func (s *geminiStream) queue(r *geminiResponse) {
	if !s.started {
		s.started = true
		s.id = orNewID(r.ResponseID)
		s.model = orDefault(r.ModelVersion, s.model)
		s.pending = append(s.pending, s.chunk(api.Delta{Role: "assistant"}, nil))
	}
	text, finish := r.result()
	if text != "" {
		s.pending = append(s.pending, s.chunk(api.Delta{Content: text}, nil))
	}
	if finish != "" {
		s.finished = true
		s.pending = append(s.pending, s.chunk(api.Delta{}, &finish))
	}
}

func (s *geminiStream) chunk(d api.Delta, finishReason *string) *api.ChatChunk {
	return &api.ChatChunk{
		ID:      s.id,
		Object:  "chat.completion.chunk",
		Created: s.created,
		Model:   s.model,
		Choices: []api.ChunkChoice{{Delta: d, FinishReason: finishReason}},
	}
}

func (s *geminiStream) Close() error {
	return s.sse.close()
}

func orDefault(v, def string) string {
	if v == "" {
		return def
	}
	return v
}

func orNewID(id string) string {
	if id != "" {
		return id
	}
	b := make([]byte, 12)
	_, _ = rand.Read(b)
	return "chatcmpl-" + hex.EncodeToString(b)
}
