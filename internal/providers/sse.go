package providers

import (
	"bufio"
	"bytes"
	"io"
)

// sseEvent is one server-sent event.
type sseEvent struct {
	name string // "event:" field
	data []byte // "data:" lines joined with "\n"
}

// sseReader reads server-sent events. Provider streams interpret them
type sseReader struct {
	body    io.ReadCloser
	scanner *bufio.Scanner
}

func newSSEReader(body io.ReadCloser) *sseReader {
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 0, 64<<10), 1<<20) // lines up to 1 MB
	return &sseReader{body: body, scanner: sc}
}

// next returns the next event, or io.EOF when the body ends.
func (r *sseReader) next() (sseEvent, error) {
	var (
		name    string
		data    bytes.Buffer
		hasData bool
	)

	for r.scanner.Scan() {
		line := r.scanner.Bytes()

		if len(line) == 0 { // end of event
			if hasData {
				return sseEvent{name: name, data: data.Bytes()}, nil
			}
			name = "" // events without data are dropped
			continue
		}
		if line[0] == ':' { // comment / keep-alive
			continue
		}

		field, value, _ := bytes.Cut(line, []byte(":"))
		value = bytes.TrimPrefix(value, []byte(" "))

		switch string(field) {
		case "event":
			name = string(value)
		case "data":
			if hasData {
				data.WriteByte('\n')
			}
			data.Write(value) // copies: the scanner reuses its buffer
			hasData = true
		}
	}

	if err := r.scanner.Err(); err != nil {
		return sseEvent{}, err
	}
	if hasData { // last event had no closing blank line
		return sseEvent{name: name, data: data.Bytes()}, nil
	}
	return sseEvent{}, io.EOF
}

// close closes the body without draining it.
func (r *sseReader) close() error {
	return r.body.Close()
}
