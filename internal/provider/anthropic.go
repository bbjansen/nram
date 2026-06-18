package provider

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Synthetic tool used to coerce a forced JSON response (Anthropic's nearest
// equivalent of OpenAI's response_format: json_object). Captured at package
// scope so each JSONMode call reuses one slice/map allocation.
var (
	anthropicJSONEmitInputSchema = map[string]any{
		"type":                 "object",
		"properties":           map[string]any{},
		"additionalProperties": true,
	}
	anthropicJSONEmitTools = []anthropicTool{{
		Name:        jsonEmitToolName,
		Description: "Emit the structured response as a JSON object. The arguments to this tool ARE the response.",
		InputSchema: anthropicJSONEmitInputSchema,
	}}
	anthropicJSONEmitToolChoice = &anthropicToolChoice{
		Type: "tool",
		Name: jsonEmitToolName,
	}
)

// AnthropicConfig holds the configuration for an Anthropic provider.
type AnthropicConfig struct {
	// APIKey is the API key for authentication (passed via x-api-key header).
	APIKey string

	// DefaultModel is the default model to use for completions when none is specified.
	DefaultModel string

	// BaseURL is the base URL of the Anthropic API. Defaults to "https://api.anthropic.com".
	BaseURL string

	// Timeout is the HTTP client timeout. Defaults to 300s if zero.
	Timeout time.Duration

	// PromptCacheEnabled marks the system instruction prefix as cacheable via
	// cache_control: {type: "ephemeral"}. Below a model's minimum cacheable
	// prefix the hint is a no-op; above it, the prefix is cached.
	PromptCacheEnabled bool
}

// AnthropicProvider implements LLMProvider and ProviderHealth using the native
// Anthropic Messages API. Anthropic does not offer an embedding API, so
// EmbeddingProvider is not implemented.
type AnthropicProvider struct {
	config AnthropicConfig
	client *http.Client
}

// Compile-time interface checks.
var (
	_ LLMProvider    = (*AnthropicProvider)(nil)
	_ ProviderHealth = (*AnthropicProvider)(nil)
)

// NewAnthropicProvider creates a new AnthropicProvider with the given configuration.
func NewAnthropicProvider(config AnthropicConfig) *AnthropicProvider {
	timeout := config.Timeout
	if timeout == 0 {
		timeout = 300 * time.Second
	}

	if config.BaseURL == "" {
		config.BaseURL = "https://api.anthropic.com"
	}
	config.BaseURL = strings.TrimRight(config.BaseURL, "/")

	if config.DefaultModel == "" {
		config.DefaultModel = "claude-sonnet-4-20250514"
	}

	return &AnthropicProvider{
		config: config,
		client: &http.Client{
			Timeout: timeout,
		},
	}
}

// ---------- Anthropic API request/response types ----------

// anthropicMessage is a single message in the Anthropic Messages API format.
type anthropicMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// anthropicMessagesRequest is the request body for POST /v1/messages. System
// is `any` because the Anthropic API accepts either a plain string or an array
// of content blocks (used to attach cache_control to the system prefix).
type anthropicMessagesRequest struct {
	Model         string               `json:"model"`
	MaxTokens     int                  `json:"max_tokens"`
	System        any                  `json:"system,omitempty"`
	Messages      []anthropicMessage   `json:"messages"`
	Temperature   *float64             `json:"temperature,omitempty"`
	StopSequences []string             `json:"stop_sequences,omitempty"`
	Tools         []anthropicTool      `json:"tools,omitempty"`
	ToolChoice    *anthropicToolChoice `json:"tool_choice,omitempty"`
}

// anthropicTool describes a tool the model may call. nram uses this only to
// force structured JSON output via `tool_choice` when JSONMode is requested;
// it does not expose general tool-use to callers.
type anthropicTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"input_schema"`
}

// anthropicToolChoice forces (or biases) the model toward a specific tool.
// With Type="tool" and a Name, the model MUST emit a tool_use block for that
// tool — Anthropic's equivalent of OpenAI's response_format:json_object.
type anthropicToolChoice struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"`
}

// jsonEmitToolName is the synthetic tool used to coerce a JSON response. It
// is never executed; we read the tool_use input as the response body.
const jsonEmitToolName = "emit_json"

// anthropicCacheControl marks a content block as cacheable.
type anthropicCacheControl struct {
	Type string `json:"type"` // "ephemeral"
}

// anthropicSystemBlock is one text block of the system prompt, optionally
// carrying a cache_control breakpoint.
type anthropicSystemBlock struct {
	Type         string                 `json:"type"` // "text"
	Text         string                 `json:"text"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

// anthropicContentBlock is a single block in the response content array.
// `tool_use` blocks carry the structured-output payload when JSONMode is set;
// we ignore Name/ID for any tool other than jsonEmitToolName.
type anthropicContentBlock struct {
	Type  string          `json:"type"`
	Text  string          `json:"text,omitempty"`
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
}

// anthropicUsage is the token usage block returned by the Anthropic API.
// Cache tokens are reported separately from input_tokens: cache reads and
// writes are input the model processed but are billed at different rates.
type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
}

// anthropicMessagesResponse is the response body from POST /v1/messages.
type anthropicMessagesResponse struct {
	ID         string                  `json:"id"`
	Type       string                  `json:"type"`
	Role       string                  `json:"role"`
	Content    []anthropicContentBlock `json:"content"`
	Model      string                  `json:"model"`
	StopReason string                  `json:"stop_reason"`
	Usage      anthropicUsage          `json:"usage"`
}

// anthropicErrorDetail captures the error detail in an Anthropic error response.
type anthropicErrorDetail struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// anthropicErrorResponse is the top-level error response from the Anthropic API.
type anthropicErrorResponse struct {
	Type  string               `json:"type"`
	Error anthropicErrorDetail `json:"error"`
}

// ---------- LLMProvider implementation ----------

// Complete sends a messages request to the Anthropic API.
func (p *AnthropicProvider) Complete(ctx context.Context, req *CompletionRequest) (*CompletionResponse, error) {
	model := req.Model
	if model == "" {
		model = p.config.DefaultModel
	}
	if model == "" {
		return nil, fmt.Errorf("anthropic: no model specified and no default configured")
	}

	// Extract system messages and build the messages list.
	var systemText string
	var messages []anthropicMessage

	for _, m := range req.Messages {
		if m.Role == "system" {
			if systemText != "" {
				systemText += "\n"
			}
			systemText += m.Content
			continue
		}
		messages = append(messages, anthropicMessage(m))
	}

	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 4096
	}

	body := anthropicMessagesRequest{
		Model:     model,
		MaxTokens: maxTokens,
		Messages:  messages,
	}
	if systemText != "" {
		if p.config.PromptCacheEnabled {
			// Send the system prompt as a single cacheable text block. Below
			// the model's minimum cacheable prefix the breakpoint is ignored.
			body.System = []anthropicSystemBlock{{
				Type:         "text",
				Text:         systemText,
				CacheControl: &anthropicCacheControl{Type: "ephemeral"},
			}}
		} else {
			body.System = systemText
		}
	}
	if req.Temperature != 0 {
		t := req.Temperature
		body.Temperature = &t
	}
	if len(req.Stop) > 0 {
		body.StopSequences = req.Stop
	}
	if req.JSONMode {
		// Anthropic's Messages API has no response_format flag. Forcing a
		// single tool_use call is the documented way to coerce a structured
		// JSON response — the model MUST emit a tool_use block matching the
		// schema, and we read its `input` as the response body. The schema is
		// intentionally generic (object, empty properties map, additional
		// properties allowed) so the existing extraction prompts decide the
		// shape. The empty `properties: {}` map is harmless on the canonical
		// Anthropic API and avoids a 400 on stricter Anthropic-compatible
		// relays that require the key to be present.
		body.Tools = anthropicJSONEmitTools
		body.ToolChoice = anthropicJSONEmitToolChoice
	}

	var msgResp anthropicMessagesResponse
	if err := p.doRequest(ctx, http.MethodPost, "/v1/messages", body, &msgResp); err != nil {
		return nil, fmt.Errorf("anthropic: completion request failed: %w", err)
	}

	// Extract content from response blocks. When JSONMode is set the model
	// returns a tool_use block whose `input` is the structured JSON payload;
	// we surface that EXCLUSIVELY as the response body so callers see clean
	// JSON with no markdown fences. Any leading text block (a model
	// preamble like "Sure, here you go:") is dropped — concatenating it onto
	// the JSON would defeat the whole point. Plain text blocks (the
	// non-JSONMode path) are concatenated as before.
	//
	// If JSONMode was requested but the response carries no usable
	// emit_json tool_use block (a safety refusal that arrives as text,
	// max_tokens before the tool_use payload ends, or a relay that strips
	// tools), we fail loudly rather than returning empty Content — the
	// caller's parser would otherwise short-circuit on raw=="" and silently
	// emit a zero-result envelope with no error, hiding the failure.
	var content strings.Builder
	if req.JSONMode {
		ok := false
		for _, block := range msgResp.Content {
			if block.Type != "tool_use" || block.Name != jsonEmitToolName {
				continue
			}
			trimmed := bytes.TrimSpace(block.Input)
			if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
				continue
			}
			content.Write(trimmed)
			ok = true
			break
		}
		if !ok {
			return nil, fmt.Errorf(
				"anthropic: JSONMode response missing %q tool_use block (stop_reason=%q, blocks=%d, preview=%q)",
				jsonEmitToolName, msgResp.StopReason, len(msgResp.Content),
				anthropicTextPreview(msgResp.Content),
			)
		}
	} else {
		for _, block := range msgResp.Content {
			if block.Type == "text" {
				content.WriteString(block.Text)
			}
		}
	}

	// Prompt tokens include cached input (reads + writes): the model processed
	// all of it, so undercounting it would understate usage when caching is on.
	promptTokens := msgResp.Usage.InputTokens +
		msgResp.Usage.CacheCreationInputTokens +
		msgResp.Usage.CacheReadInputTokens
	return &CompletionResponse{
		Content:      content.String(),
		Model:        msgResp.Model,
		FinishReason: msgResp.StopReason,
		Usage: TokenUsage{
			PromptTokens:     promptTokens,
			CompletionTokens: msgResp.Usage.OutputTokens,
			TotalTokens:      promptTokens + msgResp.Usage.OutputTokens,
		},
	}, nil
}

// anthropicTextPreview concatenates leading text blocks from a response and
// trims to a short preview for inclusion in JSONMode-missing error messages.
// Used only on the JSONMode error path; safe to truncate aggressively.
func anthropicTextPreview(blocks []anthropicContentBlock) string {
	const maxPreview = 200
	var b strings.Builder
	for _, blk := range blocks {
		if blk.Type != "text" || blk.Text == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(blk.Text)
		if b.Len() >= maxPreview {
			break
		}
	}
	out := strings.TrimSpace(b.String())
	if len(out) > maxPreview {
		out = out[:maxPreview] + "…"
	}
	return out
}

// Name returns the provider identifier.
func (p *AnthropicProvider) Name() string {
	return "anthropic"
}

// Models returns the configured model identifiers.
func (p *AnthropicProvider) Models() []string {
	var models []string
	if p.config.DefaultModel != "" {
		models = append(models, p.config.DefaultModel)
	}
	return models
}

// ---------- ProviderHealth implementation ----------

// Ping verifies connectivity by sending a minimal completion request.
func (p *AnthropicProvider) Ping(ctx context.Context) error {
	body := anthropicMessagesRequest{
		Model:     p.config.DefaultModel,
		MaxTokens: 1,
		Messages: []anthropicMessage{
			{Role: "user", Content: "hi"},
		},
	}

	var msgResp anthropicMessagesResponse
	if err := p.doRequest(ctx, http.MethodPost, "/v1/messages", body, &msgResp); err != nil {
		return fmt.Errorf("anthropic: ping failed: %w", err)
	}

	return nil
}

// ---------- Internal helpers ----------

// setHeaders sets the standard headers on an outbound request.
func (p *AnthropicProvider) setHeaders(req *http.Request) {
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("anthropic-version", "2023-06-01")
	if p.config.APIKey != "" {
		req.Header.Set("x-api-key", p.config.APIKey)
	}
}

// doRequest marshals the request body, sends it to the given path with
// Anthropic auth headers, and unmarshals the response into dest.
func (p *AnthropicProvider) doRequest(ctx context.Context, method, path string, body any, dest any) error {
	jsonBody, err := json.Marshal(body)
	if err != nil {
		return fmt.Errorf("failed to marshal request: %w", err)
	}

	url := p.config.BaseURL + path
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(jsonBody))
	if err != nil {
		return fmt.Errorf("failed to create request: %w", err)
	}
	p.setHeaders(req)

	resp, err := p.client.Do(req)
	if err != nil {
		return fmt.Errorf("request failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	respBody, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("failed to read response: %w", err)
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var apiErr anthropicErrorResponse
		if json.Unmarshal(respBody, &apiErr) == nil && apiErr.Error.Message != "" {
			return fmt.Errorf("API error (%d): %s [type=%s]",
				resp.StatusCode, apiErr.Error.Message, apiErr.Error.Type)
		}
		return fmt.Errorf("API error (%d): %s", resp.StatusCode, string(respBody))
	}

	if err := json.Unmarshal(respBody, dest); err != nil {
		return fmt.Errorf("failed to unmarshal response: %w", err)
	}

	return nil
}
