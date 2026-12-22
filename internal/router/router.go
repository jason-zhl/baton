// Package router loads the routing config (provider instances and model
// aliases) and resolves the model a client asks for to the provider that
// serves it.
package router

import (
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"

	"github.com/jason-zhl/baton/internal/providers"
	"go.yaml.in/yaml/v3"
)

// Config mirrors the routing config file (config/routes.yaml).
type Config struct {
	Providers map[string]ProviderConfig `yaml:"providers"`
	Models    map[string]ModelRoute     `yaml:"models"`
}

type ProviderConfig struct {
	Type      string `yaml:"type"`
	BaseURL   string `yaml:"base_url"`
	APIKeyEnv string `yaml:"api_key_env"`
}

type ModelRoute struct {
	Primary   string   `yaml:"primary"`
	Fallbacks []string `yaml:"fallbacks"`
}

// factory builds an adapter from a provider's settings.
type factory func(name, baseURL, apiKey string, client *http.Client) providers.Provider

var factories = map[string]factory{
	"openai": func(name, baseURL, apiKey string, client *http.Client) providers.Provider {
		return providers.NewOpenAICompatible(name, baseURL, apiKey, client)
	},
	"anthropic": func(name, baseURL, apiKey string, client *http.Client) providers.Provider {
		return providers.NewAnthropic(name, baseURL, apiKey, client)
	},
	"gemini": func(name, baseURL, apiKey string, client *http.Client) providers.Provider {
		return providers.NewGemini(name, baseURL, apiKey, client)
	},
}

// Load reads the config file at path and validates it.
func Load(path string) (*Config, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	return parse(f)
}

// parse decodes and validates a config
func parse(r io.Reader) (*Config, error) {
	dec := yaml.NewDecoder(r)
	dec.KnownFields(true)

	var cfg Config
	if err := dec.Decode(&cfg); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, errors.New("parse config: file is empty")
		}
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

// validate configs, report all errors at once
func (c *Config) validate() error {
	var errs []error
	if len(c.Providers) == 0 {
		errs = append(errs, errors.New("no providers configured"))
	}
	if len(c.Models) == 0 {
		errs = append(errs, errors.New("no models configured"))
	}
	for _, name := range slices.Sorted(maps.Keys(c.Providers)) {
		pc := c.Providers[name]
		if _, ok := factories[pc.Type]; !ok {
			errs = append(errs, fmt.Errorf("provider %q: unknown type %q", name, pc.Type))
		}
		if u, err := url.Parse(pc.BaseURL); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			errs = append(errs, fmt.Errorf("provider %q: base_url %q must be an http(s) URL", name, pc.BaseURL))
		}
		if pc.APIKeyEnv != "" && os.Getenv(pc.APIKeyEnv) == "" {
			errs = append(errs, fmt.Errorf("provider %q: environment variable %s is not set", name, pc.APIKeyEnv))
		}
	}

	for _, alias := range slices.Sorted(maps.Keys(c.Models)) {
		route := c.Models[alias]
		if route.Primary == "" {
			errs = append(errs, fmt.Errorf("model %q: no primary", alias))
		}
		for _, target := range route.targets() {
			if _, _, err := c.parseTarget(target); err != nil {
				errs = append(errs, fmt.Errorf("model %q: %w", alias, err))
			}
		}
	}
	return errors.Join(errs...) // nil if errs is empty
}

// targets returns the primary followed by the fallbacks, in the order to try them.
func (m ModelRoute) targets() []string {
	if m.Primary == "" {
		return m.Fallbacks
	}
	return append([]string{m.Primary}, m.Fallbacks...)
}

// parseTarget splits "provider/model" and checks the provider exists
func (c *Config) parseTarget(target string) (provider, model string, err error) {
	provider, model, ok := strings.Cut(target, "/")
	if !ok || provider == "" || model == "" {
		return "", "", fmt.Errorf("target %q: want provider/model", target)
	}
	if _, ok := c.Providers[provider]; !ok {
		return "", "", fmt.Errorf("target %q: unknown provider %q", target, provider)
	}
	return provider, model, nil
}

type Target struct {
	Provider providers.Provider
	Model    string
}

// Router resolves model aliases to targets
type Router struct {
	routes map[string][]Target
}

var ErrUnknownModel = errors.New("unknown model")

// New builds one adapter per configured provider, all sharing client
func New(cfg *Config, client *http.Client) (*Router, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	built := make(map[string]providers.Provider, len(cfg.Providers))
	for name, pc := range cfg.Providers {
		built[name] = factories[pc.Type](name, pc.BaseURL, os.Getenv(pc.APIKeyEnv), client)
	}

	routes := make(map[string][]Target, len(cfg.Models))
	for alias, route := range cfg.Models {
		for _, target := range route.targets() {
			provider, model, _ := cfg.parseTarget(target)
			routes[alias] = append(routes[alias], Target{Provider: built[provider], Model: model})
		}
	}
	return &Router{routes: routes}, nil
}

func NewStatic(routes map[string][]Target) *Router {
	return &Router{routes: routes}
}

// Resolve returns the targets for model, primary first then fallbacks.
// The caller must not modify the returned slice.
func (r *Router) Resolve(model string) ([]Target, error) {
	targets, ok := r.routes[model]
	if !ok {
		return nil, fmt.Errorf("%w %q", ErrUnknownModel, model)
	}
	return targets, nil
}
