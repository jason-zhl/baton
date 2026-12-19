package providers

import (
	"bufio"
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

// drainAndClose reads the rest of body and closes it, so the connection can be
// reused. Errors are ignored: a failure only means the connection won't be reused.
func drainAndClose(body io.ReadCloser) {
	_, _ = io.Copy(io.Discard, body)
	_ = body.Close()
}

// post sends req to the chat completions endpoint. A non-200 answer comes back
// as *UpstreamError, with its body already read and closed; on success the
// caller owns resp.Body and must close it.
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
		return nil, err // network error, or ctx cancelled / timed out
	}

	if resp.StatusCode != http.StatusOK {
		defer drainAndClose(resp.Body)
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return nil, &UpstreamError{StatusCode: resp.StatusCode, Body: b}
	}
	return resp, nil
}

func (p *OpenAICompatible) Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error) {
	req.Stream = false // req is a copy: this doesn't change the caller's value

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

// ChatStream starts a streamed completion. Errors before the stream opens
// (network, non-200 status) are returned here; errors after that come from Recv.
func (p *OpenAICompatible) ChatStream(ctx context.Context, req api.ChatRequest) (Stream, error) {
	req.Stream = true

	resp, err := p.post(ctx, req)
	if err != nil {
		return nil, err
	}

	sc := bufio.NewScanner(resp.Body)
	// Lines longer than the default 64 KB limit make Scan fail; large
	// tool-call arguments can come close, so allow up to 1 MB.
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20)
	return &sseStream{body: resp.Body, scanner: sc}, nil
}

// sseStream reads OpenAI-style server-sent events from a response body.
// It assumes one "data:" line per event, which is what OpenAI-compatible
// servers send.
type sseStream struct {
	body    io.ReadCloser
	scanner *bufio.Scanner
	done    bool // [DONE] was seen
}

func (s *sseStream) Recv() (*api.ChatChunk, error) {
	if s.done {
		return nil, io.EOF
	}

	for s.scanner.Scan() {
		line := s.scanner.Bytes() // the scanner strips the line ending, \n or \r\n

		// Skip blank lines (event separators), ": comments" (keep-alives), and
		// fields OpenAI doesn't use (event:, id:, retry:).
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue
		}
		data = bytes.TrimPrefix(data, []byte(" ")) // the space after "data:" is optional

		if string(data) == "[DONE]" {
			s.done = true
			return nil, io.EOF
		}

		// A provider can report a failure partway through as an error event.
		// Without checking for it, it would decode as an empty chunk.
		var ev struct {
			api.ChatChunk
			Error *StreamError `json:"error"`
		}
		if err := json.Unmarshal(data, &ev); err != nil {
			return nil, fmt.Errorf("decode chunk: %w", err)
		}
		if ev.Error != nil {
			return nil, ev.Error
		}
		return &ev.ChatChunk, nil
	}

	if err := s.scanner.Err(); err != nil {
		return nil, err // read failed: connection dropped, or ctx cancelled
	}
	return nil, io.ErrUnexpectedEOF // body ended without [DONE]: the stream was cut off
}

// Close closes the body without draining it: the rest of an abandoned stream
// could take a long time to arrive, and isn't worth it to save the connection.
func (s *sseStream) Close() error {
	return s.body.Close()
}
