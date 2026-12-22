package providers

import (
	"errors"
	"reflect"
	"testing"

	"github.com/jason-zhl/baton/internal/api"
)

func TestSplitMessages(t *testing.T) {
	msgs := []api.Message{
		{Role: "system", Content: "Be brief."},
		{Role: "user", Content: "Hi"},
		{Role: "developer", Content: "Use English."},
		{Role: "user", Content: "How are you?"},
		{Role: "assistant", Content: "Fine."},
		{Role: "assistant", Content: "You?"},
	}
	system, turns, err := splitMessages(msgs)
	if err != nil {
		t.Fatal(err)
	}
	if system != "Be brief.\n\nUse English." {
		t.Errorf("system = %q", system)
	}
	want := []api.Message{
		{Role: "user", Content: "Hi\n\nHow are you?"},
		{Role: "assistant", Content: "Fine.\n\nYou?"},
	}
	if !reflect.DeepEqual(turns, want) {
		t.Errorf("turns = %+v, want %+v", turns, want)
	}
	if msgs[1].Content != "Hi" {
		t.Error("input was modified")
	}
}

func TestSplitMessagesErrors(t *testing.T) {
	for name, msgs := range map[string][]api.Message{
		"unsupported role": {{Role: "user", Content: "Hi"}, {Role: "tool", Content: "42"}},
		"only system":      {{Role: "system", Content: "Be brief."}},
		"empty":            nil,
	} {
		t.Run(name, func(t *testing.T) {
			var reqErr *RequestError
			if _, _, err := splitMessages(msgs); !errors.As(err, &reqErr) {
				t.Errorf("err = %v, want *RequestError", err)
			}
		})
	}
}
