package openrouter

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"

	openrouter "github.com/revrost/go-openrouter"

	"github.com/docker/cagent/pkg/chat"
	latest "github.com/docker/cagent/pkg/config/v2"
	"github.com/docker/cagent/pkg/environment"
	"github.com/docker/cagent/pkg/model/provider/options"
	"github.com/docker/cagent/pkg/tools"
)

type Client struct {
	client *openrouter.Client
	config *latest.ModelConfig
}

func NewClient(ctx context.Context, cfg *latest.ModelConfig, env environment.Provider, _opts ...options.Opt) (*Client, error) {
	if cfg == nil {
		return nil, errors.New("model configuration is required")
	}

	key := cfg.TokenKey
	if key == "" {
		key = "OPENROUTER_API_KEY"
	}
	token := env.Get(ctx, key)
	if token == "" {
		return nil, fmt.Errorf("%s environment variable is required", key)
	}

	orOpts := []openrouter.Option{}
	if cfg.ProviderOpts != nil {
		if v, ok := cfg.ProviderOpts["http_referer"].(string); ok && v != "" {
			orOpts = append(orOpts, openrouter.WithHTTPReferer(v))
		}
		if v, ok := cfg.ProviderOpts["x_title"].(string); ok && v != "" {
			orOpts = append(orOpts, openrouter.WithXTitle(v))
		}
	}
	c := openrouter.NewClient(token, orOpts...)
	if cfg.BaseURL != "" {
		cc := openrouter.DefaultConfig(token)
		cc.BaseURL = cfg.BaseURL
		if len(orOpts) > 0 {
			for _, opt := range orOpts { opt(cc) }
		}
		c = openrouter.NewClientWithConfig(*cc)
	}

	return &Client{client: c, config: cfg}, nil
}

func convertMessages(messages []chat.Message) []openrouter.ChatCompletionMessage {
	res := make([]openrouter.ChatCompletionMessage, 0, len(messages))
	for i := range messages {
		m := &messages[i]
		msg := openrouter.ChatCompletionMessage{Role: string(m.Role), Content: openrouter.Content{Text: m.Content}}
		if len(m.MultiContent) > 0 {
			parts := make([]openrouter.ChatMessagePart, 0, len(m.MultiContent))
			for _, p := range m.MultiContent {
				part := openrouter.ChatMessagePart{Type: openrouter.ChatMessagePartType(p.Type), Text: p.Text}
				if p.Type == chat.MessagePartTypeImageURL && p.ImageURL != nil {
					part.ImageURL = &openrouter.ChatMessageImageURL{URL: p.ImageURL.URL, Detail: openrouter.ImageURLDetail(p.ImageURL.Detail)}
				}
				parts = append(parts, part)
			}
			msg.Content = openrouter.Content{Multi: parts}
		}
		if m.FunctionCall != nil {
			msg.FunctionCall = &openrouter.FunctionCall{Name: m.FunctionCall.Name, Arguments: m.FunctionCall.Arguments}
		}
		if len(m.ToolCalls) > 0 {
			calls := make([]openrouter.ToolCall, len(m.ToolCalls))
			for i, tc := range m.ToolCalls {
				calls[i] = openrouter.ToolCall{ID: tc.ID, Type: openrouter.ToolType(tc.Type), Function: openrouter.FunctionCall{Name: tc.Function.Name, Arguments: tc.Function.Arguments}}
			}
			msg.ToolCalls = calls
		}
		if m.ToolCallID != "" { msg.ToolCallID = m.ToolCallID }
		res = append(res, msg)
	}
	return res
}

func buildTools(requestTools []tools.Tool) []openrouter.Tool {
	if len(requestTools) == 0 { return nil }
	toolsOut := make([]openrouter.Tool, len(requestTools))
	for i, t := range requestTools {
		toolsOut[i] = openrouter.Tool{
			Type: openrouter.ToolTypeFunction,
			Function: &openrouter.FunctionDefinition{
				Name:        t.Function.Name,
				Description: t.Function.Description,
				Strict:      t.Function.Strict,
				Parameters:  t.Function.Parameters,
			},
		}
	}
	return toolsOut
}

func (c *Client) CreateChatCompletionStream(ctx context.Context, messages []chat.Message, requestTools []tools.Tool) (chat.MessageStream, error) {
	slog.Debug("Creating OpenRouter chat completion stream", "model", c.config.Model, "message_count", len(messages), "tool_count", len(requestTools))
	if len(messages) == 0 { return nil, errors.New("at least one message is required") }

	trackUsage := true
	if c.config.TrackUsage != nil && *c.config.TrackUsage == false { trackUsage = false }

	req := openrouter.ChatCompletionRequest{
		Model:            c.config.Model,
		Messages:         convertMessages(messages),
		Temperature:      float32(c.config.Temperature),
		TopP:             float32(c.config.TopP),
		FrequencyPenalty: float32(c.config.FrequencyPenalty),
		PresencePenalty:  float32(c.config.PresencePenalty),
		Stream:           true,
		StreamOptions:    &openrouter.StreamOptions{IncludeUsage: trackUsage},
	}
	if c.config.MaxTokens > 0 { req.MaxTokens = c.config.MaxTokens }
	if len(requestTools) > 0 {
		req.Tools = buildTools(requestTools)
		if c.config.ParallelToolCalls != nil { req.ParallelToolCalls = *c.config.ParallelToolCalls }
	}
	if b, err := json.Marshal(req); err == nil { slog.Debug("OpenRouter request", "request", string(b)) }

	stream, err := c.client.CreateChatCompletionStream(ctx, req)
	if err != nil { return nil, err }
	return newStreamAdapter(stream, trackUsage), nil
}

func (c *Client) CreateChatCompletion(ctx context.Context, messages []chat.Message) (string, error) {
	req := openrouter.ChatCompletionRequest{ Model: c.config.Model, Messages: convertMessages(messages) }
	if c.config.MaxTokens > 0 { req.MaxTokens = c.config.MaxTokens }
	resp, err := c.client.CreateChatCompletion(ctx, req)
	if err != nil { return "", err }
	if len(resp.Choices) == 0 { return "", nil }
	return resp.Choices[0].Message.Content.Text, nil
}

func (c *Client) ID() string { return c.config.Provider + "/" + c.config.Model }
