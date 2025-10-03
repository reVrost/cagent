package openrouter

import (
	"github.com/revrost/go-openrouter"
	"github.com/docker/cagent/pkg/chat"
	"github.com/docker/cagent/pkg/tools"
)

type StreamAdapter struct {
	stream           *openrouter.ChatCompletionStream
	lastFinishReason chat.FinishReason
	toolCalls        map[int]string
	trackUsage       bool
}

func newStreamAdapter(stream *openrouter.ChatCompletionStream, trackUsage bool) *StreamAdapter {
	return &StreamAdapter{stream: stream, toolCalls: make(map[int]string), trackUsage: trackUsage}
}

func (a *StreamAdapter) Recv() (chat.MessageStreamResponse, error) {
	orResp, err := a.stream.Recv()
	if err != nil { return chat.MessageStreamResponse{}, err }

	resp := chat.MessageStreamResponse{
		ID:      orResp.ID,
		Object:  orResp.Object,
		Created: orResp.Created,
		Model:   orResp.Model,
		Choices: make([]chat.MessageStreamChoice, len(orResp.Choices)),
	}
	if orResp.Usage != nil {
		resp.Usage = &chat.Usage{ InputTokens: orResp.Usage.PromptTokens, OutputTokens: orResp.Usage.CompletionTokens }
		finish := a.lastFinishReason
		if finish == "" { finish = chat.FinishReasonStop }
		resp.Choices = append(resp.Choices, chat.MessageStreamChoice{ FinishReason: finish })
	}
	for i := range orResp.Choices {
		ch := &orResp.Choices[i]
		finish := chat.FinishReason(ch.FinishReason)
		if a.trackUsage && (ch.FinishReason == "stop" || ch.FinishReason == "length") { finish = chat.FinishReasonNull }
		if finish != chat.FinishReasonNull && finish != "" { a.lastFinishReason = finish }
		resp.Choices[i] = chat.MessageStreamChoice{
			Index:        ch.Index,
			FinishReason: finish,
			Delta: chat.MessageDelta{ Role: ch.Delta.Role, Content: ch.Delta.Content, ReasoningContent: ch.Delta.ReasoningContent },
		}
		if ch.Delta.FunctionCall != nil {
			resp.Choices[i].Delta.FunctionCall = &tools.FunctionCall{Name: ch.Delta.FunctionCall.Name, Arguments: ch.Delta.FunctionCall.Arguments}
		}
		if len(ch.Delta.ToolCalls) > 0 {
			resp.Choices[i].Delta.ToolCalls = make([]tools.ToolCall, len(ch.Delta.ToolCalls))
			for j, tc := range ch.Delta.ToolCalls {
				id := tc.ID
				if existing, ok := a.toolCalls[*tc.Index]; ok { id = existing } else { a.toolCalls[*tc.Index] = id }
				resp.Choices[i].Delta.ToolCalls[j] = tools.ToolCall{ ID: id, Type: tools.ToolType(tc.Type), Function: tools.FunctionCall{ Name: tc.Function.Name, Arguments: tc.Function.Arguments } }
			}
		}
	}
	return resp, nil
}

func (a *StreamAdapter) Close() { a.stream.Close() }
