package api

import (
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
)

// WriteJSON sends v as JSON with the given status code.
func WriteJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		slog.Warn("write response failed", "err", err)
	}
}

// ErrorBody builds an error in OpenAI's format.
func ErrorBody(errType, msg string) map[string]any {
	return map[string]any{"error": map[string]string{"message": msg, "type": errType}}
}

// WriteEvent sends v as one SSE event and flushes it. An error means the client is gone.
func WriteEvent(w io.Writer, rc *http.ResponseController, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return err
	}
	return rc.Flush()
}

// WriteDone ends an SSE stream the way OpenAI does.
func WriteDone(w io.Writer, rc *http.ResponseController) error {
	if _, err := io.WriteString(w, "data: [DONE]\n\n"); err != nil {
		return err
	}
	return rc.Flush()
}
