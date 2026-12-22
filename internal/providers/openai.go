package providers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/jason-zhl/baton/internal/api"
)

// OpenAICompatible is the adapter for OpenAI-format APIs: OpenAI, Ollama, vLLM, the mock.
type OpenAICompatible struct {
	name    string
	baseURL string // includes /v1, e.g. http://localhost:9000/v1
	apiKey  string // empty for the mock and local Ollama
	client  *http.Client
}

func NewOpenAICompatible(name, baseURL, apiKey string, client *http.Client) *OpenAICompatible {
	return &OpenAICompatible{name: name, baseURL: baseURL, apiKey: apiKey, client: client}
}

func (p *OpenAICompatible) Name() string { return p.name }

// drainAndClose empties and closes body so its connection can be reused.
func drainAndClose(body io.ReadCloser) {
	_, _ = io.Copy(io.Discard, body)
	_ = body.Close()
}

// post sends req; a non-200 becomes *UpstreamError. The caller closes resp.Body.
func (p *OpenAICompatible) post(ctx context.Context, req api.ChatRequest) (*http.Response, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if req.Stream {
		httpReq.Header.Set("Accept", "text/event-stream")
	}
	if p.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+p.apiKey)
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode != http.StatusOK {
		defer drainAndClose(resp.Body)
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Body: b}
	}
	return resp, nil
}

func (p *OpenAICompatible) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	req.Stream = false // req is a copy

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	defer drainAndClose(resp.Body)

	var out api.ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}
	return &out, nil
}

// ChatStream returns errors before the stream opens; later ones come from Recv.
func (p *OpenAICompatible) ChatStream(ctx context.Context, req api.ChatRequest) (Stream, error) {
	req.Stream = true

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}
	return &openaiStream{sse: newSSEReader(resp.Body)}, nil
}

// openaiStream decodes OpenAI stream events, which are already Baton's chunk format.
type openaiStream struct {
	sse  *sseReader
	done bool // [DONE] was seen
}

func (s *openaiStream) Recv() (*api.ChatChunk, error) {
	if s.done {
		return nil, io.EOF
	}

	ev, err := s.sse.next()
	if errors.Is(err, io.EOF) {
		return nil, io.ErrUnexpectedEOF // no [DONE]: cut off
	}
	if err != nil {
		return nil, err
	}

	if string(ev.data) == "[DONE]" {
		s.done = true
		return nil, io.EOF
	}

	// Error events would otherwise decode as empty chunks.
	var msg struct {
		api.ChatChunk
		Error *StreamError `json:"error"`
	}
	if err := json.Unmarshal(ev.data, &msg); err != nil {
		return nil, fmt.Errorf("decode chunk: %w", err)
	}
	if msg.Error != nil {
		return nil, msg.Error
	}
	return &msg.ChatChunk, nil
}

func (s *openaiStream) Close() error {
	return s.sse.close()
}
