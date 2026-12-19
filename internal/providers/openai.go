package providers

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"

	"github.com/jason-zhl/baton/internal/api"
)

// OpenAICompatible talks to any server that speaks the OpenAI Chat Completions
// API: OpenAI itself, Ollama, vLLM, and Baton's mock provider.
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

func (p *OpenAICompatible) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.baseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if p.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+p.apiKey)
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return nil, err // network error, or ctx cancelled / timed out
	}
	defer func() {
		// Errors are ignored: the response is already handled, and a failure here
		// only means the connection won't be reused.
		_, _ = io.Copy(io.Discard, resp.Body) // read to the end so the connection can be reused
		_ = resp.Body.Close()
	}()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Body: b}
	}

	var out api.ChatResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}
	return &out, nil
}
