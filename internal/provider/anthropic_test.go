package provider

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// newAnthropicTestServer creates an httptest.Server that routes based on exact
// path matching for the Anthropic Messages API.
func newAnthropicTestServer(t *testing.T, handlers map[string]http.HandlerFunc) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if h, ok := handlers[r.URL.Path]; ok {
			h(w, r)
			return
		}
		http.NotFound(w, r)
	}))
}

func TestAnthropicComplete(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}

			// Verify Anthropic-specific headers.
			if got := r.Header.Get("x-api-key"); got != "test-key" {
				t.Errorf("x-api-key = %q, want %q", got, "test-key")
			}
			if got := r.Header.Get("anthropic-version"); got != "2023-06-01" {
				t.Errorf("anthropic-version = %q, want %q", got, "2023-06-01")
			}
			if got := r.Header.Get("Content-Type"); got != "application/json" {
				t.Errorf("Content-Type = %q, want %q", got, "application/json")
			}

			var req anthropicMessagesRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}

			if len(req.Messages) == 0 {
				http.Error(w, "no messages", http.StatusBadRequest)
				return
			}

			resp := anthropicMessagesResponse{
				ID:         "msg_test123",
				Type:       "message",
				Role:       "assistant",
				Model:      req.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "Hello! How can I help you?"},
				},
				Usage: anthropicUsage{
					InputTokens:  10,
					OutputTokens: 8,
				},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages:    []Message{{Role: "user", Content: "Hello"}},
		MaxTokens:   100,
		Temperature: 0.7,
		Stop:        []string{"\n"},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}
	if resp.Content != "Hello! How can I help you?" {
		t.Errorf("Content = %q, want %q", resp.Content, "Hello! How can I help you?")
	}
	if resp.Model != "claude-sonnet-4-20250514" {
		t.Errorf("Model = %q, want %q", resp.Model, "claude-sonnet-4-20250514")
	}
	if resp.FinishReason != "end_turn" {
		t.Errorf("FinishReason = %q, want %q", resp.FinishReason, "end_turn")
	}
	if resp.Usage.PromptTokens != 10 {
		t.Errorf("PromptTokens = %d, want %d", resp.Usage.PromptTokens, 10)
	}
	if resp.Usage.CompletionTokens != 8 {
		t.Errorf("CompletionTokens = %d, want %d", resp.Usage.CompletionTokens, 8)
	}
	if resp.Usage.TotalTokens != 18 {
		t.Errorf("TotalTokens = %d, want %d", resp.Usage.TotalTokens, 18)
	}
}

func TestAnthropicCompleteSystemMessageExtraction(t *testing.T) {
	var receivedReq anthropicMessagesRequest

	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)

			resp := anthropicMessagesResponse{
				ID:         "msg_test456",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "I am a helpful assistant."},
				},
				Usage: anthropicUsage{
					InputTokens:  15,
					OutputTokens: 6,
				},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	_, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{
			{Role: "system", Content: "You are helpful."},
			{Role: "user", Content: "Hello"},
		},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}

	// System message should be extracted as top-level system field.
	if receivedReq.System != "You are helpful." {
		t.Errorf("System = %q, want %q", receivedReq.System, "You are helpful.")
	}

	// Messages should only have the user message.
	if len(receivedReq.Messages) != 1 {
		t.Fatalf("Messages length = %d, want 1", len(receivedReq.Messages))
	}
	if receivedReq.Messages[0].Role != "user" {
		t.Errorf("Messages[0].Role = %q, want %q", receivedReq.Messages[0].Role, "user")
	}
	if receivedReq.Messages[0].Content != "Hello" {
		t.Errorf("Messages[0].Content = %q, want %q", receivedReq.Messages[0].Content, "Hello")
	}
}

func TestAnthropicCompleteDefaultModel(t *testing.T) {
	var receivedReq anthropicMessagesRequest

	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)

			resp := anthropicMessagesResponse{
				ID:         "msg_test789",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "ok"},
				},
				Usage: anthropicUsage{InputTokens: 1, OutputTokens: 1},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL: srv.URL,
		APIKey:  "test-key",
		// DefaultModel left empty; constructor sets default.
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "test"}},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}
	if resp.Model != "claude-sonnet-4-20250514" {
		t.Errorf("Model = %q, want %q", resp.Model, "claude-sonnet-4-20250514")
	}
	if receivedReq.Model != "claude-sonnet-4-20250514" {
		t.Errorf("request Model = %q, want %q", receivedReq.Model, "claude-sonnet-4-20250514")
	}
}

func TestAnthropicCompleteCustomModel(t *testing.T) {
	var receivedReq anthropicMessagesRequest

	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)

			resp := anthropicMessagesResponse{
				ID:         "msg_custom",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "ok"},
				},
				Usage: anthropicUsage{InputTokens: 1, OutputTokens: 1},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "test"}},
		Model:    "claude-opus-4-20250514",
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}
	if resp.Model != "claude-opus-4-20250514" {
		t.Errorf("Model = %q, want %q", resp.Model, "claude-opus-4-20250514")
	}
	if receivedReq.Model != "claude-opus-4-20250514" {
		t.Errorf("request Model = %q, want %q", receivedReq.Model, "claude-opus-4-20250514")
	}
}

func TestAnthropicCompleteTemperatureAndStopSequences(t *testing.T) {
	var receivedReq anthropicMessagesRequest

	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)

			resp := anthropicMessagesResponse{
				ID:         "msg_params",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "response"},
				},
				Usage: anthropicUsage{InputTokens: 5, OutputTokens: 2},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	_, err := p.Complete(context.Background(), &CompletionRequest{
		Messages:    []Message{{Role: "user", Content: "test"}},
		MaxTokens:   256,
		Temperature: 0.5,
		Stop:        []string{"END", "STOP"},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}

	if receivedReq.MaxTokens != 256 {
		t.Errorf("MaxTokens = %d, want 256", receivedReq.MaxTokens)
	}
	if receivedReq.Temperature == nil || *receivedReq.Temperature != 0.5 {
		t.Errorf("Temperature = %v, want 0.5", receivedReq.Temperature)
	}
	if len(receivedReq.StopSequences) != 2 || receivedReq.StopSequences[0] != "END" || receivedReq.StopSequences[1] != "STOP" {
		t.Errorf("StopSequences = %v, want [END STOP]", receivedReq.StopSequences)
	}
}

func TestAnthropicCompleteDefaultMaxTokens(t *testing.T) {
	var receivedReq anthropicMessagesRequest

	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)

			resp := anthropicMessagesResponse{
				ID:         "msg_default_max",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "ok"},
				},
				Usage: anthropicUsage{InputTokens: 1, OutputTokens: 1},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	_, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "test"}},
		// MaxTokens not specified; should default to 4096.
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}

	if receivedReq.MaxTokens != 4096 {
		t.Errorf("MaxTokens = %d, want 4096", receivedReq.MaxTokens)
	}
}

func TestAnthropicCompleteAPIError(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			_ = json.NewEncoder(w).Encode(anthropicErrorResponse{
				Type: "error",
				Error: anthropicErrorDetail{
					Type:    "rate_limit_error",
					Message: "Rate limit exceeded",
				},
			})
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	_, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "Hello"}},
	})
	if err == nil {
		t.Fatal("Complete() expected error, got nil")
	}
	if got := err.Error(); !contains(got, "Rate limit exceeded") {
		t.Errorf("error = %q, want it to contain %q", got, "Rate limit exceeded")
	}
}

func TestAnthropicCompleteEmptyContentBlocks(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			resp := anthropicMessagesResponse{
				ID:         "msg_empty",
				Type:       "message",
				Role:       "assistant",
				Model:      "claude-sonnet-4-20250514",
				StopReason: "end_turn",
				Content:    []anthropicContentBlock{},
				Usage:      anthropicUsage{InputTokens: 5, OutputTokens: 0},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "Hello"}},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}
	if resp.Content != "" {
		t.Errorf("Content = %q, want empty string", resp.Content)
	}
}

func TestAnthropicCompleteMultipleContentBlocks(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			resp := anthropicMessagesResponse{
				ID:         "msg_multi",
				Type:       "message",
				Role:       "assistant",
				Model:      "claude-sonnet-4-20250514",
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "Part one. "},
					{Type: "text", Text: "Part two."},
				},
				Usage: anthropicUsage{InputTokens: 5, OutputTokens: 6},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "Hello"}},
	})
	if err != nil {
		t.Fatalf("Complete() error: %v", err)
	}
	if resp.Content != "Part one. Part two." {
		t.Errorf("Content = %q, want %q", resp.Content, "Part one. Part two.")
	}
}

func TestAnthropicPingSuccess(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			resp := anthropicMessagesResponse{
				ID:         "msg_ping",
				Type:       "message",
				Role:       "assistant",
				Model:      "claude-sonnet-4-20250514",
				StopReason: "end_turn",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "hi"},
				},
				Usage: anthropicUsage{InputTokens: 1, OutputTokens: 1},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL: srv.URL,
		APIKey:  "test-key",
	})

	if err := p.Ping(context.Background()); err != nil {
		t.Fatalf("Ping() error: %v", err)
	}
}

func TestAnthropicPingFailure(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_ = json.NewEncoder(w).Encode(anthropicErrorResponse{
				Type: "error",
				Error: anthropicErrorDetail{
					Type:    "authentication_error",
					Message: "Invalid API key",
				},
			})
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL: srv.URL,
		APIKey:  "bad-key",
	})

	if err := p.Ping(context.Background()); err == nil {
		t.Fatal("Ping() expected error, got nil")
	}
}

func TestAnthropicCompleteNoModel(t *testing.T) {
	p := &AnthropicProvider{
		config: AnthropicConfig{},
		client: &http.Client{Timeout: 30 * time.Second},
	}

	_, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "Hello"}},
	})
	if err == nil {
		t.Fatal("Complete() expected error for missing model, got nil")
	}
	if got := err.Error(); !contains(got, "no model specified") {
		t.Errorf("error = %q, want it to contain %q", got, "no model specified")
	}
}

func TestAnthropicContextCancellation(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			// Simulate slow response; the context should cancel before this completes.
			<-r.Context().Done()
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		BaseURL:      srv.URL,
		APIKey:       "test-key",
		DefaultModel: "claude-sonnet-4-20250514",
		Timeout:      5 * time.Second,
	})

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // Cancel immediately.

	_, err := p.Complete(ctx, &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "Hello"}},
	})
	if err == nil {
		t.Fatal("Complete() expected error for cancelled context, got nil")
	}
}

func TestAnthropicName(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{})
	if got := p.Name(); got != "anthropic" {
		t.Errorf("Name() = %q, want %q", got, "anthropic")
	}
}

func TestAnthropicModels(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{
		DefaultModel: "claude-sonnet-4-20250514",
	})
	models := p.Models()
	if len(models) != 1 {
		t.Fatalf("Models() length = %d, want 1", len(models))
	}
	if models[0] != "claude-sonnet-4-20250514" {
		t.Errorf("Models()[0] = %q, want %q", models[0], "claude-sonnet-4-20250514")
	}
}

func TestAnthropicDefaultTimeout(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{})
	if p.client.Timeout != 300*time.Second {
		t.Errorf("default timeout = %v, want %v", p.client.Timeout, 300*time.Second)
	}
}

func TestAnthropicCustomTimeout(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{Timeout: 60 * time.Second})
	if p.client.Timeout != 60*time.Second {
		t.Errorf("timeout = %v, want %v", p.client.Timeout, 60*time.Second)
	}
}

func TestAnthropicDefaultBaseURL(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{})
	if p.config.BaseURL != "https://api.anthropic.com" {
		t.Errorf("BaseURL = %q, want %q", p.config.BaseURL, "https://api.anthropic.com")
	}
}

func TestAnthropicDefaultModel(t *testing.T) {
	p := NewAnthropicProvider(AnthropicConfig{})
	if p.config.DefaultModel != "claude-sonnet-4-20250514" {
		t.Errorf("DefaultModel = %q, want %q", p.config.DefaultModel, "claude-sonnet-4-20250514")
	}
}

// TestAnthropicJSONModeForcesTool verifies that JSONMode=true injects a
// forced tool_choice on the request and that the adapter reads the tool_use
// block from the response as the completion body. This is the structural fix
// for fact/entity extraction parse failures when the model would otherwise
// wrap its JSON output in markdown code fences.
func TestAnthropicJSONModeForcesTool(t *testing.T) {
	var receivedReq anthropicMessagesRequest
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			if err := json.NewDecoder(r.Body).Decode(&receivedReq); err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			// Reply with the tool_use block the model would emit when forced.
			resp := anthropicMessagesResponse{
				ID:         "msg_test_tool",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "tool_use",
				Content: []anthropicContentBlock{{
					Type:  "tool_use",
					ID:    "toolu_abc",
					Name:  jsonEmitToolName,
					Input: json.RawMessage(`{"facts":[{"subject":"Eiffel Tower","predicate":"located_in","object":"Paris"}]}`),
				}},
				Usage: anthropicUsage{InputTokens: 12, OutputTokens: 34},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		APIKey:       "test-key",
		DefaultModel: "claude-haiku-4-5",
		BaseURL:      srv.URL,
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "extract facts"}},
		JSONMode: true,
	})
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}

	// Request must have one forced tool with the canonical name.
	if len(receivedReq.Tools) != 1 {
		t.Fatalf("expected exactly one tool in request; got %d (%+v)", len(receivedReq.Tools), receivedReq.Tools)
	}
	if receivedReq.Tools[0].Name != jsonEmitToolName {
		t.Errorf("tool name = %q, want %q", receivedReq.Tools[0].Name, jsonEmitToolName)
	}

	// input_schema must be the generic-object shape that accepts any JSON
	// object — a future refactor that closes the schema would break every
	// extraction caller, so assert it explicitly.
	schema := receivedReq.Tools[0].InputSchema
	if schema["type"] != "object" {
		t.Errorf("input_schema.type = %v, want \"object\"", schema["type"])
	}
	if schema["additionalProperties"] != true {
		t.Errorf("input_schema.additionalProperties = %v, want true", schema["additionalProperties"])
	}
	if _, ok := schema["properties"]; !ok {
		t.Errorf("input_schema.properties must be present (some Anthropic-compatible relays require it)")
	}

	// tool_choice must force this specific tool.
	if receivedReq.ToolChoice == nil {
		t.Fatal("tool_choice = nil, want forced tool")
	}
	if receivedReq.ToolChoice.Type != "tool" {
		t.Errorf("tool_choice.type = %q, want \"tool\"", receivedReq.ToolChoice.Type)
	}
	if receivedReq.ToolChoice.Name != jsonEmitToolName {
		t.Errorf("tool_choice.name = %q, want %q", receivedReq.ToolChoice.Name, jsonEmitToolName)
	}

	// Response content must be the tool_use input, surfaced as clean JSON.
	wantContent := `{"facts":[{"subject":"Eiffel Tower","predicate":"located_in","object":"Paris"}]}`
	if resp.Content != wantContent {
		t.Errorf("Content = %q, want %q", resp.Content, wantContent)
	}
	if resp.FinishReason != "tool_use" {
		t.Errorf("FinishReason = %q, want tool_use", resp.FinishReason)
	}
}

// TestAnthropicJSONModeErrorsWhenToolUseMissing pins the documented behavior
// of JSONMode=true responses that don't carry a usable `emit_json` tool_use
// block: the adapter must surface a structured error rather than returning
// empty Content. An empty Content would silently short-circuit the caller's
// parser (parseFacts/parseEntities treat raw=="" as a zero-result envelope
// with no error), hiding refusals, max_tokens truncations before the tool
// block, and relay strips of `tools`. Three variants are covered.
func TestAnthropicJSONModeErrorsWhenToolUseMissing(t *testing.T) {
	cases := []struct {
		name   string
		blocks []anthropicContentBlock
		stop   string
	}{
		{
			name: "text-only refusal",
			blocks: []anthropicContentBlock{
				{Type: "text", Text: "I cannot help with that."},
			},
			stop: "end_turn",
		},
		{
			name: "tool_use with wrong name",
			blocks: []anthropicContentBlock{
				{Type: "tool_use", ID: "toolu_x", Name: "some_other_tool", Input: json.RawMessage(`{"x":1}`)},
			},
			stop: "tool_use",
		},
		{
			name: "tool_use with empty Input",
			blocks: []anthropicContentBlock{
				{Type: "tool_use", ID: "toolu_x", Name: jsonEmitToolName, Input: json.RawMessage(``)},
			},
			stop: "tool_use",
		},
		{
			name: "tool_use with literal null Input",
			blocks: []anthropicContentBlock{
				{Type: "tool_use", ID: "toolu_x", Name: jsonEmitToolName, Input: json.RawMessage(`null`)},
			},
			stop: "tool_use",
		},
		{
			name:   "no blocks at all",
			blocks: []anthropicContentBlock{},
			stop:   "end_turn",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
				"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
					resp := anthropicMessagesResponse{
						ID:         "msg_missing",
						Type:       "message",
						Role:       "assistant",
						Model:      "claude-haiku-4-5",
						StopReason: tc.stop,
						Content:    tc.blocks,
					}
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(resp)
				},
			})
			defer srv.Close()

			p := NewAnthropicProvider(AnthropicConfig{
				APIKey:       "test-key",
				DefaultModel: "claude-haiku-4-5",
				BaseURL:      srv.URL,
			})
			_, err := p.Complete(context.Background(), &CompletionRequest{
				Messages: []Message{{Role: "user", Content: "extract"}},
				JSONMode: true,
			})
			if err == nil {
				t.Fatalf("expected error when JSONMode response carries no usable emit_json tool_use block; got nil")
			}
			if !strings.Contains(err.Error(), "JSONMode") || !strings.Contains(err.Error(), jsonEmitToolName) {
				t.Errorf("error should mention JSONMode and the tool name; got %q", err)
			}
		})
	}
}

// TestAnthropicJSONModePreambleDropped covers the model preamble case:
// claude-haiku-4-5 sometimes prepends a short "Sure, here:" text block
// before the forced tool_use. Concatenating that onto the JSON would
// break json.Unmarshal at the caller; the adapter must prefer the
// tool_use input exclusively when JSONMode is set.
func TestAnthropicJSONModePreambleDropped(t *testing.T) {
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			resp := anthropicMessagesResponse{
				ID:         "msg_preamble",
				Type:       "message",
				Role:       "assistant",
				Model:      "claude-haiku-4-5",
				StopReason: "tool_use",
				Content: []anthropicContentBlock{
					{Type: "text", Text: "Sure, here you go:"},
					{
						Type:  "tool_use",
						ID:    "toolu_p",
						Name:  jsonEmitToolName,
						Input: json.RawMessage(`{"facts":[]}`),
					},
				},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		APIKey:       "test-key",
		DefaultModel: "claude-haiku-4-5",
		BaseURL:      srv.URL,
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "extract"}},
		JSONMode: true,
	})
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}
	if resp.Content != `{"facts":[]}` {
		t.Errorf("Content = %q, want %q", resp.Content, `{"facts":[]}`)
	}
}

// TestAnthropicJSONModeUnsetDoesNotForceTool ensures non-extraction callers
// still get plain-text completions and never see tools/tool_choice on the
// wire — the structural change is opt-in via JSONMode only.
func TestAnthropicJSONModeUnsetDoesNotForceTool(t *testing.T) {
	var receivedReq anthropicMessagesRequest
	srv := newAnthropicTestServer(t, map[string]http.HandlerFunc{
		"/v1/messages": func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&receivedReq)
			resp := anthropicMessagesResponse{
				ID:         "msg_no_tool",
				Type:       "message",
				Role:       "assistant",
				Model:      receivedReq.Model,
				StopReason: "end_turn",
				Content: []anthropicContentBlock{{
					Type: "text", Text: "hello",
				}},
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(resp)
		},
	})
	defer srv.Close()

	p := NewAnthropicProvider(AnthropicConfig{
		APIKey:       "test-key",
		DefaultModel: "claude-haiku-4-5",
		BaseURL:      srv.URL,
	})

	resp, err := p.Complete(context.Background(), &CompletionRequest{
		Messages: []Message{{Role: "user", Content: "say hi"}},
	})
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}
	if len(receivedReq.Tools) != 0 || receivedReq.ToolChoice != nil {
		t.Fatalf("expected no tools/tool_choice on non-JSONMode request; got tools=%v, tool_choice=%+v",
			receivedReq.Tools, receivedReq.ToolChoice)
	}
	if resp.Content != "hello" {
		t.Errorf("Content = %q, want %q", resp.Content, "hello")
	}
}
