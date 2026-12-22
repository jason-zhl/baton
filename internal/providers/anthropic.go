package providers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/jason-zhl/baton/internal/api"
)

const (
	anthropicVersion      = "2026-10-21"
	anthropicFallbackBeta = "server-side-fallback-2026-07-01"
	defaultMaxTokens      = 16000
	defaultMaxTokensSSE   = 64000
)

// anthropicFallbackModels accept the server-side refusal fallback.
var anthropicFallbackModels = map[string]bool{
	"claude-fable-5-2":  true,
	"claude-fable-5-1":  true,
	"claude-opus-5-5":   true,
	"claude-opus-5":     true,
	"claude-sonnet-5-5": true,
}

// Anthropic is the adapter for the Anthropic Messages API.
type Anthropic struct {
	name    string
	baseURL string // includes /v1, e.g. https://api.anthropic.com/v1
	apiKey  string
	client  *http.Client
}

func NewAnthropic(name, baseURL, apiKey string, client *http.Client) *Anthropic {
	return &Anthropic{name: name, baseURL: baseURL, apiKey: apiKey, client: client}
}

func (p *Anthropic) Name() string { return p.name }

type anthropicRequest struct {
	Model     string             `json:"model"`
	System    string             `json:"system,omitempty"`
	Messages  []anthropicMessage `json:"messages"`
	MaxTokens int                `json:"max_tokens"`
	Stream    bool               `json:"stream,omitempty"`
	Fallbacks string             `json:"fallbacks,omitempty"`
}

type anthropicMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type anthropicResponse struct {
	ID         string `json:"id"`
	Model      string `json:"model"`
	StopReason string `json:"stop_reason"`
	Content    []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Usage struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	} `json:"usage"`
}

// toAnthropic translates an OpenAI-format request.
func (p *Anthropic) toAnthropic(req api.ChatRequest) (anthropicRequest, error) {
	out := anthropicRequest{Model: req.Model, Stream: req.Stream, MaxTokens: defaultMaxTokens}
	if req.Stream {
		out.MaxTokens = defaultMaxTokensSSE
	}
	if req.MaxTokens != nil {
		out.MaxTokens = *req.MaxTokens
	}
	if anthropicFallbackModels[req.Model] {
		out.Fallbacks = "default"
	}
	if req.Temperature != nil || req.TopP != nil {
		slog.Debug("dropping sampling parameters the Anthropic API rejects",
			"provider", p.name, "temperature", req.Temperature, "top_p", req.TopP)
	}

	var system []string
	for _, m := range req.Messages {
		switch m.Role {
		case "system", "developer":
			system = append(system, m.Content)
		case "user", "assistant":
			if n := len(out.Messages); n > 0 && out.Messages[n-1].Role == m.Role {
				out.Messages[n-1].Content += "\n\n" + m.Content // the API expects alternating roles
				continue
			}
			out.Messages = append(out.Messages, anthropicMessage{Role: m.Role, Content: m.Content})
		default:
			return anthropicRequest{}, &RequestError{Message: fmt.Sprintf("role %q is not supported", m.Role)}
		}
	}
	if len(out.Messages) == 0 {
		return anthropicRequest{}, &RequestError{Message: "at least one user or assistant message is required"}
	}
	out.System = strings.Join(system, "\n\n")
	return out, nil
}

// post sends req; a non-200 becomes *UpstreamError with an OpenAI-format body.
func (p *Anthropic) post(ctx context.Context, req api.ChatRequest) (*http.Response, error) {
	areq, err := p.toAnthropic(req)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(areq)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+"/messages", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("anthropic-version", anthropicVersion)
	if areq.Fallbacks != "" {
		httpReq.Header.Set("anthropic-beta", anthropicFallbackBeta)
	}
	if req.Stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}
	if p.apiKey != "" {
		httpReq.Header.Set("x-api-key", p.apiKey)
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		defer drainAndClose(resp.Body)
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Body: p.toOpenAIError(b)}
	}
	return resp, nil
}

// toOpenAIError rewrites an Anthropic error body into OpenAI's error shape.
func (p *Anthropic) toOpenAIError(body []byte) []byte {
	var e struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
		RequestID string `json:"request_id"`
	}
	if err := json.Unmarshal(body, &e); err != nil || e.Error.Type == "" {
		e.Error.Type, e.Error.Message = "upstream_error", strings.TrimSpace(string(body))
	}
	if e.RequestID != "" {
		slog.Info("anthropic error", "provider", p.name, "type", e.Error.Type, "request_id", e.RequestID)
	}
	out, _ := json.Marshal(map[string]any{"error": map[string]string{"type": e.Error.Type, "message": e.Error.Message}})
	return out
}

func (p *Anthropic) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	req.Stream = false

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	defer drainAndClose(resp.Body)

	var ar anthropicResponse
	if err := json.NewDecoder(resp.Body).Decode(&ar); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}

	var text strings.Builder
	for _, block := range ar.Content {
		if block.Type == "text" { // skip thinking, fallback and other blocks
			text.WriteString(block.Text)
		}
	}
	prompt := ar.Usage.InputTokens + ar.Usage.CacheReadInputTokens + ar.Usage.CacheCreationInputTokens
	return &api.ChatResponse{
		ID:      ar.ID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   ar.Model,
		Choices: []api.Choice{{
			Message:      api.Message{Role: "assistant", Content: text.String()},
			FinishReason: finishReason(ar.StopReason),
		}},
		Usage: api.Usage{
			PromptTokens:     prompt,
			CompletionTokens: ar.Usage.OutputTokens,
			TotalTokens:      prompt + ar.Usage.OutputTokens,
		},
	}, nil
}

// finishReason maps an Anthropic stop_reason to OpenAI's finish_reason.
func finishReason(stop string) string {
	switch stop {
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	case "refusal":
		return "content_filter"
	default: // end_turn, stop_sequence, pause_turn
		return "stop"
	}
}

func (p *Anthropic) ChatStream(ctx context.Context, req api.ChatRequest) (Stream, error) {
	req.Stream = true

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	return &anthropicStream{sse: newSSEReader(resp.Body), created: time.Now().Unix()}, nil
}

// anthropicStream turns Anthropic's named events into OpenAI-format chunks.
type anthropicStream struct {
	sse     *sseReader
	id      string // from message_start
	model   string // from message_start
	created int64
	done    bool // message_stop was seen
}

type anthropicEvent struct {
	Type    string `json:"type"`
	Message struct {
		ID    string `json:"id"`
		Model string `json:"model"`
	} `json:"message"`
	Delta struct {
		Type       string `json:"type"`
		Text       string `json:"text"`
		StopReason string `json:"stop_reason"`
	} `json:"delta"`
	Error *StreamError `json:"error"`
}

func (s *anthropicStream) Recv() (*api.ChatChunk, error) {
	if s.done {
		return nil, io.EOF
	}

	for {
		ev, err := s.sse.next()
		if errors.Is(err, io.EOF) {
			return nil, io.ErrUnexpectedEOF // no message_stop: cut off
		}
		if err != nil {
			return nil, err
		}

		var e anthropicEvent
		if err := json.Unmarshal(ev.data, &e); err != nil {
			return nil, fmt.Errorf("decode event: %w", err)
		}

		switch e.Type {
		case "message_start":
			s.id, s.model = e.Message.ID, e.Message.Model
			return s.chunk(api.Delta{Role: "assistant"}, nil), nil
		case "content_block_delta":
			if e.Delta.Type == "text_delta" {
				return s.chunk(api.Delta{Content: e.Delta.Text}, nil), nil
			}
		case "message_delta":
			if e.Delta.StopReason != "" {
				fr := finishReason(e.Delta.StopReason)
				return s.chunk(api.Delta{}, &fr), nil
			}
		case "message_stop":
			s.done = true
			return nil, io.EOF
		case "error":
			if e.Error == nil {
				e.Error = &StreamError{Type: "upstream_error", Message: "provider stream error"}
			}
			return nil, e.Error
		}
		// Anything else (ping, thinking deltas, block start/stop) produces no chunk.
	}
}

func (s *anthropicStream) chunk(d api.Delta, finishReason *string) *api.ChatChunk {
	return &api.ChatChunk{
		ID:      s.id,
		Object:  "chat.completion.chunk",
		Created: s.created,
		Model:   s.model,
		Choices: []api.ChunkChoice{{Delta: d, FinishReason: finishReason}},
	}
}

func (s *anthropicStream) Close() error {
	return s.sse.close()
}
