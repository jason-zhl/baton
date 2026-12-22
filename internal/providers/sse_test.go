package providers

import (
	"bufio"
	"errors"
	"io"
	"strings"
	"testing"
)

// readAll reads every event from body, and returns them with the error that
// ended the read.
func readAll(t *testing.T, body io.Reader) ([]sseEvent, error) {
	t.Helper()
	r := newSSEReader(io.NopCloser(body))
	var events []sseEvent
	for {
		ev, err := r.next()
		if err != nil {
			return events, err
		}
		events = append(events, ev)
		if len(events) > 100 {
			t.Fatal("too many events: next is not making progress")
		}
	}
}

func TestSSEReader(t *testing.T) {
	type ev struct{ name, data string }
	tests := []struct {
		name string
		body string
		want []ev
	}{
		{"one event", "data: hello\n\n", []ev{{"", "hello"}}},
		{"two events", "data: a\n\ndata: b\n\n", []ev{{"", "a"}, {"", "b"}}},
		{"event name", "event: message_start\ndata: {}\n\n", []ev{{"message_start", "{}"}}},
		{"name resets between events", "event: x\ndata: 1\n\ndata: 2\n\n", []ev{{"x", "1"}, {"", "2"}}},
		{"multi-line data joined", "data: line1\ndata: line2\n\n", []ev{{"", "line1\nline2"}}},
		{"no space after colon", "data:hello\n\n", []ev{{"", "hello"}}},
		{"only one space removed", "data:  two spaces\n\n", []ev{{"", " two spaces"}}},
		{"colon in value kept", `data: {"a":"b:c"}` + "\n\n", []ev{{"", `{"a":"b:c"}`}}},
		{"CRLF line endings", "event: e\r\ndata: x\r\n\r\n", []ev{{"e", "x"}}},
		{"comments skipped", ": ping\n\ndata: x\n: mid-event comment\n\n", []ev{{"", "x"}}},
		{"id, retry and unknown fields ignored", "id: 7\nretry: 100\nfoo: bar\ndata: x\n\n", []ev{{"", "x"}}},
		{"event without data dropped", "event: ping\n\ndata: x\n\n", []ev{{"", "x"}}},
		{"extra blank lines", "\n\n\ndata: x\n\n\n\n", []ev{{"", "x"}}},
		{"empty data line", "data:\n\n", []ev{{"", ""}}},
		{"last event without final blank line", "data: a\n\ndata: b", []ev{{"", "a"}, {"", "b"}}},
		{"empty body", "", nil},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			events, err := readAll(t, strings.NewReader(tt.body))
			if !errors.Is(err, io.EOF) {
				t.Fatalf("ended with %v, want io.EOF", err)
			}
			if len(events) != len(tt.want) {
				t.Fatalf("got %d events %q, want %d", len(events), events, len(tt.want))
			}
			for i, w := range tt.want {
				if got := (ev{events[i].name, string(events[i].data)}); got != w {
					t.Errorf("event %d = %+v, want %+v", i, got, w)
				}
			}
		})
	}
}

// TestSSEReaderDataIsCopied: an event's data must stay intact after the next
// read, even though the scanner reuses its buffer.
func TestSSEReaderDataIsCopied(t *testing.T) {
	r := newSSEReader(io.NopCloser(strings.NewReader("data: first\n\ndata: second\n\n")))
	first, err := r.next()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.next(); err != nil {
		t.Fatal(err)
	}
	if string(first.data) != "first" {
		t.Errorf("first event's data became %q after the next read", first.data)
	}
}

func TestSSEReaderLongLines(t *testing.T) {
	long := strings.Repeat("x", 200<<10) // over bufio's default 64 KB line limit
	events, err := readAll(t, strings.NewReader("data: "+long+"\n\n"))
	if !errors.Is(err, io.EOF) || len(events) != 1 || len(events[0].data) != len(long) {
		t.Errorf("200 KB line: %d events, err %v; want 1 event of %d bytes", len(events), err, len(long))
	}

	tooLong := strings.Repeat("x", 2<<20) // over the 1 MB limit
	if _, err := readAll(t, strings.NewReader("data: "+tooLong+"\n\n")); !errors.Is(err, bufio.ErrTooLong) {
		t.Errorf("2 MB line: err = %v, want bufio.ErrTooLong", err)
	}
}

// TestSSEReaderReadError: a failed read (a dropped connection, a cancelled
// context) comes back as that error, not as io.EOF, so callers don't mistake
// it for the end of the body.
func TestSSEReaderReadError(t *testing.T) {
	dropped := errors.New("connection reset")
	body := io.MultiReader(strings.NewReader("data: a\n\ndata: half an ev"), errReader{dropped})

	events, err := readAll(t, body)
	if !errors.Is(err, dropped) {
		t.Errorf("err = %v, want the read error", err)
	}
	if len(events) != 1 || string(events[0].data) != "a" {
		t.Errorf("events = %q, want only the complete first event", events)
	}
}

type errReader struct{ err error }

func (r errReader) Read([]byte) (int, error) { return 0, r.err }
