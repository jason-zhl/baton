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
}

// UpstreamError means the provider answered, but with a non-200 status.
type UpstreamError struct {
	StatusCode int
	Body       []byte
}

func (e *UpstreamError) Error() string {
	return fmt.Sprintf("provider returned status %d", e.StatusCode)
}
