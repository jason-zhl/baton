package router

import (
	"context"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jason-zhl/baton/internal/api"
)

const validConfig = `
providers:
  mock:
    type: openai
    base_url: http://localhost:9000/v1
  vllm:
    type: openai
    base_url: http://localhost:8000/v1
models:
  fast:
    primary: mock/fast
  big:
    primary: vllm/meta-llama/Llama-3.1-8B
    fallbacks: [mock/fast, mock/slow]
`

func TestParseValid(t *testing.T) {
	cfg, err := parse(strings.NewReader(validConfig))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}

	if got := cfg.Providers["mock"]; got.Type != "openai" || got.BaseURL != "http://localhost:9000/v1" {
		t.Errorf("mock provider = %+v", got)
	}
	big := cfg.Models["big"]
	if big.Primary != "vllm/meta-llama/Llama-3.1-8B" || len(big.Fallbacks) != 2 {
		t.Errorf("big route = %+v", big)
	}
}

func TestParseRejected(t *testing.T) {
	const okProvider = "providers:\n  mock:\n    type: openai\n    base_url: http://localhost:9000/v1\n"
	const okModels = "models:\n  fast:\n    primary: mock/fast\n"

	tests := []struct {
		name    string
		yaml    string
		wantErr string // a substring of the error
	}{
		{"empty file", "", "file is empty"},
		{"invalid YAML", "providers: [", "parse config"},
		{"misspelled field", "providers:\n  mock:\n    type: openai\n    base_ulr: http://x\n" + okModels, "base_ulr"},
		{"no providers", okModels, "no providers"},
		{"no models", okProvider, "no models"},
		{"unknown type", "providers:\n  mock:\n    type: cohere\n    base_url: http://x\n" + okModels, `unknown type "cohere"`},
		{"missing base_url", "providers:\n  mock:\n    type: openai\n" + okModels, "base_url"},
		{"base_url without scheme", "providers:\n  mock:\n    type: openai\n    base_url: localhost:9000\n" + okModels, "base_url"},
		{
			"api key env var not set",
			"providers:\n  mock:\n    type: openai\n    base_url: http://x\n    api_key_env: BATON_TEST_UNSET_KEY\n" + okModels,
			"BATON_TEST_UNSET_KEY is not set",
		},
		{"no primary", okProvider + "models:\n  fast:\n    fallbacks: [mock/fast]\n", "no primary"},
		{"target without slash", okProvider + "models:\n  fast:\n    primary: mock\n", "want provider/model"},
		{"target without model", okProvider + "models:\n  fast:\n    primary: mock/\n", "want provider/model"},
		{"unknown provider", okProvider + "models:\n  fast:\n    primary: nope/fast\n", `unknown provider "nope"`},
		{"unknown fallback provider", okProvider + "models:\n  fast:\n    primary: mock/fast\n    fallbacks: [nope/x]\n", `unknown provider "nope"`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := parse(strings.NewReader(tt.yaml))
			if err == nil {
				t.Fatal("parse succeeded, want error")
			}
			if !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("error = %q, want it to mention %q", err, tt.wantErr)
			}
		})
	}
}

// TestParseReportsAllErrors: every problem is reported at once, not just the first.
func TestParseReportsAllErrors(t *testing.T) {
	_, err := parse(strings.NewReader(`
providers:
  mock:
    type: cohere
    base_url: http://x
models:
  fast:
    primary: nope/fast
`))
	for _, want := range []string{`unknown type "cohere"`, `unknown provider "nope"`} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("error = %v, want it to mention %q", err, want)
		}
	}
}

func TestParseAPIKeyEnvSet(t *testing.T) {
	t.Setenv("BATON_TEST_KEY", "sk-test")
	cfg := "providers:\n  openai:\n    type: openai\n    base_url: https://api.openai.com/v1\n    api_key_env: BATON_TEST_KEY\n" +
		"models:\n  smart:\n    primary: openai/gpt\n"
	if _, err := parse(strings.NewReader(cfg)); err != nil {
		t.Errorf("parse: %v", err)
	}
}

func TestLoad(t *testing.T) {
	// The committed config must always be valid.
	if _, err := Load("../../config/routes.yaml"); err != nil {
		t.Errorf("config/routes.yaml: %v", err)
	}

	if _, err := Load("does-not-exist.yaml"); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file: error = %v, want fs.ErrNotExist", err)
	}
}

func TestResolve(t *testing.T) {
	cfg, err := parse(strings.NewReader(validConfig))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	r, err := New(cfg, http.DefaultClient)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	targets, err := r.Resolve("big")
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	type want struct{ provider, model string }
	wants := []want{{"vllm", "meta-llama/Llama-3.1-8B"}, {"mock", "fast"}, {"mock", "slow"}}
	if len(targets) != len(wants) {
		t.Fatalf("got %d targets, want %d", len(targets), len(wants))
	}
	for i, w := range wants {
		if got := (want{targets[i].Provider.Name(), targets[i].Model}); got != w {
			t.Errorf("target %d = %+v, want %+v", i, got, w)
		}
	}

	// Both aliases that use mock share one adapter, not one each.
	fast, _ := r.Resolve("fast")
	if fast[0].Provider != targets[1].Provider {
		t.Error("the mock targets use different adapters, want one shared adapter")
	}

	if _, err := r.Resolve("nope"); !errors.Is(err, ErrUnknownModel) {
		t.Errorf("unknown model: error = %v, want ErrUnknownModel", err)
	}
}

// TestNewWiresProvider sends a request through a built adapter, to check the
// config's base_url and API key really reach it.
func TestNewWiresProvider(t *testing.T) {
	var gotAuth, gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth, gotPath = r.Header.Get("Authorization"), r.URL.Path
		_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"hi"}}]}`)
	}))
	t.Cleanup(srv.Close)
	t.Setenv("BATON_TEST_KEY", "sk-test")

	cfg, err := parse(strings.NewReader("providers:\n  up:\n    type: openai\n    base_url: " + srv.URL + "/v1\n    api_key_env: BATON_TEST_KEY\n" +
		"models:\n  fast:\n    primary: up/real-model\n"))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	r, err := New(cfg, srv.Client())
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	targets, _ := r.Resolve("fast")
	req := api.ChatRequest{Model: targets[0].Model, Messages: []api.Message{{Role: "user", Content: "hi"}}}
	if _, err := targets[0].Provider.Chat(context.Background(), req); err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if gotPath != "/v1/chat/completions" {
		t.Errorf("path = %q, want /v1/chat/completions", gotPath)
	}
	if gotAuth != "Bearer sk-test" {
		t.Errorf("Authorization = %q, want Bearer sk-test", gotAuth)
	}
}
