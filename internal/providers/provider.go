// Package providers holds one adapter per LLM provider behind a common interface.
package providers

import (
	"context"
	"fmt"

	"github.com/jason-zhl/baton/internal/api"
)

// Provider is what the gateway calls. Each LLM provider gets an adapter.
type Provider interface {
	Name() string
	Chat(ctx context.Context, req api.ChatRequest) (*api.ChatResponse, error)
	ChatStream(ctx context.Context, req api.ChatRequest) (Stream, error)
}

// Stream is an open streamed response. The caller must Close it.
type Stream interface {
	// Recv returns the next chunk. It returns io.EOF after the provider's
	// final [DONE], and any other error if the stream broke partway through.
	Recv() (*api.ChatChunk, error)
	Close() error
}

// StreamError is an error event a provider sent partway through a stream,
// after the 200 status was already sent.
type StreamError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

func (e *StreamError) Error() string {
	return fmt.Sprintf("provider stream error (%s): %s", e.Type, e.Message)
}

// RequestError means the request can't be translated for this provider.
type RequestError struct {
	Message string
}

func (e *RequestError) Error() string { return e.Message }

// UpstreamError means the provider answered, but with a non-200 status.
type UpstreamError struct {
	StatusCode int
	Body       []byte
}

func (e *UpstreamError) Error() string {
	return fmt.Sprintf("provider returned status %d", e.StatusCode)
}
