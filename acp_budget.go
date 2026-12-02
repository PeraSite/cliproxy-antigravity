package main

import (
	"fmt"
	"log"
	"net/http"
	"strings"
	"unicode/utf8"
)

type renderedACPMessage struct {
	index     int
	role      string
	header    string
	content   string
	toolCalls string
	dropped   bool
}

func (m renderedACPMessage) bytesLen() int {
	if m.dropped {
		return 0
	}
	n := len(m.header)
	if m.content != "" {
		n += len(m.content)
		if !strings.HasSuffix(m.content, "\n") {
			n++
		}
	}
	if m.toolCalls != "" {
		n += len(m.toolCalls)
		if !strings.HasSuffix(m.toolCalls, "\n") {
			n++
		}
	}
	return n
}

func (m renderedACPMessage) fullBody() string {
	var b strings.Builder
	if m.content != "" {
		b.WriteString(m.content)
		if !strings.HasSuffix(m.content, "\n") {
			b.WriteByte('\n')
		}
	}
	if m.toolCalls != "" {
		b.WriteString(m.toolCalls)
		if !strings.HasSuffix(m.toolCalls, "\n") {
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func utf8Head(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	i := maxBytes
	for i > 0 && !utf8.RuneStart(s[i]) {
		i--
	}
	return s[:i]
}

func utf8Tail(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	i := len(s) - maxBytes
	for i < len(s) && !utf8.RuneStart(s[i]) {
		i++
	}
	return s[i:]
}

func shrinkHeadTail(s string, headBytes, tailBytes int, marker string) string {
	if len(s) <= headBytes+tailBytes+len(marker)+32 {
		return s
	}
	return utf8Head(s, headBytes) + marker + utf8Tail(s, tailBytes)
}

func omissionHint(msgIndex int, omittedBytes int, hasBridge bool) string {
	if hasBridge {
		return fmt.Sprintf("\n...[omitted %d bytes from message %d; call %s%s(message_index=%d) if you need the full text]...\n",
			omittedBytes, msgIndex, mcpToolPrefix, mcpInternalReadOmitted, msgIndex)
	}
	return fmt.Sprintf("\n...[omitted %d bytes from earlier message %d to keep recent turns intact]...\n",
		omittedBytes, msgIndex)
}

func buildACPPromptPreamble(req chatCompletionRequest, convID string, bridge *acpMCPBridge) string {
	var b strings.Builder
	if convID == "" {
		b.WriteString("You are answering a request forwarded through an OpenAI-compatible chat-completions bridge to the official Antigravity CLI.\n")
		b.WriteString("Follow the system and developer instructions in the conversation below, then answer the latest user request. Return only the assistant response.\n")
		if bridge != nil {
			b.WriteString(bridgeReadPolicyMCP)
		} else {
			b.WriteString(bridgeReadPolicy)
		}
	}
	if bridge != nil {
		writeMCPToolInstruction(&b, bridge, req.ToolChoice)
	} else if len(req.Tools) > 0 && !isToolChoiceNone(req.ToolChoice) {
		writeToolInstruction(&b, req.Tools)
	}
	return b.String()
}

// buildBudgetedACPPrompt renders the full ACP prompt and, when compactLimit > 0 and
// the rendered prompt exceeds compactLimit (e.g. a 1MB replay that agy would silently
// truncate from the tail at ~190KB), compacts older middle tool outputs and turns
// while preserving the system prompt and the latest user request verbatim.
// Any omitted message bodies are registered on bridge for on-demand retrieval via
// mcp_c__read_omitted_context.
func buildBudgetedACPPrompt(req chatCompletionRequest, convID, workdir string, compactLimit int, attachments *[]acpPromptBlock, bridge *acpMCPBridge) (string, error) {
	messages := req.Messages
	if convID != "" {
		lastAssistantIdx := -1
		for i := len(messages) - 1; i >= 0; i-- {
			if strings.EqualFold(strings.TrimSpace(messages[i].Role), "assistant") {
				lastAssistantIdx = i
				break
			}
		}
		if lastAssistantIdx >= 0 && lastAssistantIdx < len(messages)-1 {
			messages = messages[lastAssistantIdx+1:]
		}
	}

	if convID != "" && len(messages) == 1 && (strings.TrimSpace(messages[0].Role) == "" || strings.EqualFold(strings.TrimSpace(messages[0].Role), "user")) && len(req.Tools) == 0 && messages[0].ToolCallID == "" && len(messages[0].ToolCalls) == 0 {
		content, err := messageContent(messages[0].Content, workdir, attachments)
		if err != nil {
			return "", pError(errorCodeRequestScoped, fmt.Sprintf("message: %v", err), http.StatusBadRequest)
		}
		if compactLimit > 0 && len(content) > compactLimit {
			content = compactFollowUpText(content, compactLimit)
		}
		return content, nil
	}

	preamble := buildACPPromptPreamble(req, convID, bridge)
	rendered := make([]renderedACPMessage, 0, len(messages))
	for i, msg := range messages {
		role := strings.TrimSpace(strings.ToLower(msg.Role))
		if role == "" {
			role = "user"
		}
		content, err := messageContent(msg.Content, workdir, attachments)
		if err != nil {
			return "", pError(errorCodeRequestScoped, fmt.Sprintf("message %d: %v", i+1, err), http.StatusBadRequest)
		}
		var hdr strings.Builder
		fmt.Fprintf(&hdr, "--- message %d role=%s", i+1, role)
		if msg.Name != "" {
			hdr.WriteString(" name=" + msg.Name)
		}
		if msg.ToolCallID != "" {
			hdr.WriteString(" tool_call_id=" + msg.ToolCallID)
		}
		hdr.WriteString(" ---\n")

		tc := ""
		if len(msg.ToolCalls) > 0 && string(msg.ToolCalls) != "null" && string(msg.ToolCalls) != "[]" {
			tc = "Prior assistant tool calls:\n" + compactJSON(string(msg.ToolCalls)) + "\n"
		}
		rendered = append(rendered, renderedACPMessage{
			index:     i + 1,
			role:      role,
			header:    hdr.String(),
			content:   content,
			toolCalls: tc,
		})
	}

	totalLen := func() int {
		n := len(preamble)
		for _, m := range rendered {
			n += m.bytesLen()
		}
		return n
	}

	assemble := func(extraBanner string) string {
		var b strings.Builder
		b.Grow(totalLen() + len(extraBanner) + 64)
		b.WriteString(preamble)
		if extraBanner != "" {
			b.WriteString(extraBanner)
		}
		droppedRunStart := -1
		droppedRunEnd := -1
		flushDropped := func() {
			if droppedRunStart > 0 {
				if bridge != nil {
					fmt.Fprintf(&b, "--- [omitted earlier messages %d..%d to stay within prompt budget; call %s%s(message_index=N) if needed] ---\n",
						droppedRunStart, droppedRunEnd, mcpToolPrefix, mcpInternalReadOmitted)
				} else {
					fmt.Fprintf(&b, "--- [omitted earlier messages %d..%d to stay within prompt budget] ---\n",
						droppedRunStart, droppedRunEnd)
				}
				droppedRunStart = -1
				droppedRunEnd = -1
			}
		}
		for _, m := range rendered {
			if m.dropped {
				if droppedRunStart < 0 {
					droppedRunStart = m.index
				}
				droppedRunEnd = m.index
				continue
			}
			flushDropped()
			b.WriteString(m.header)
			if m.content != "" {
				b.WriteString(m.content)
				if !strings.HasSuffix(m.content, "\n") {
					b.WriteByte('\n')
				}
			}
			if m.toolCalls != "" {
				b.WriteString(m.toolCalls)
				if !strings.HasSuffix(m.toolCalls, "\n") {
					b.WriteByte('\n')
				}
			}
		}
		flushDropped()
		return b.String()
	}

	origLen := totalLen()
	if compactLimit <= 0 || origLen <= compactLimit {
		return assemble(""), nil
	}

	// Reserve a small headroom for compaction notices / dropped-run banner so the
	// final assembled prompt stays strictly <= compactLimit.
	const bannerHeadroom = 512
	budget := compactLimit - bannerHeadroom
	if budget < 2048 {
		budget = compactLimit
	}

	hasBridge := bridge != nil
	omitted := map[int]string{}
	recordOmitted := func(m renderedACPMessage) {
		if _, exists := omitted[m.index]; !exists {
			omitted[m.index] = m.fullBody()
		}
	}

	// Protect the most recent trailing messages (typically latest user turn + recent tool loop).
	protectStart := len(rendered) - 4
	if protectStart < 0 {
		protectStart = 0
	}

	// Pass 1: Compact huge old tool results and old assistant tool_calls payloads first.
	for i := 0; i < protectStart && totalLen() > budget; i++ {
		if rendered[i].role == "tool" && len(rendered[i].content) > 1200 {
			recordOmitted(rendered[i])
			omittedBytes := len(rendered[i].content) - 800
			marker := omissionHint(rendered[i].index, omittedBytes, hasBridge)
			rendered[i].content = shrinkHeadTail(rendered[i].content, 500, 300, marker)
		}
		if totalLen() <= budget {
			break
		}
		if len(rendered[i].toolCalls) > 1200 {
			recordOmitted(rendered[i])
			omittedBytes := len(rendered[i].toolCalls) - 700
			marker := omissionHint(rendered[i].index, omittedBytes, hasBridge)
			rendered[i].toolCalls = shrinkHeadTail(rendered[i].toolCalls, 500, 200, marker)
		}
	}

	// Pass 2: Compact large old non-system user/assistant messages.
	for i := 0; i < protectStart && totalLen() > budget; i++ {
		if rendered[i].role == "system" || rendered[i].role == "developer" {
			continue
		}
		if len(rendered[i].content) > 1500 {
			recordOmitted(rendered[i])
			omittedBytes := len(rendered[i].content) - 900
			marker := omissionHint(rendered[i].index, omittedBytes, hasBridge)
			rendered[i].content = shrinkHeadTail(rendered[i].content, 600, 300, marker)
		}
	}

	// Pass 3: Collapse older middle non-system messages into one-line stubs.
	for i := 0; i < protectStart && totalLen() > budget; i++ {
		if rendered[i].role == "system" || rendered[i].role == "developer" {
			continue
		}
		if len(rendered[i].content) > 200 || len(rendered[i].toolCalls) > 200 {
			recordOmitted(rendered[i])
			origBytes := len(omitted[rendered[i].index])
			if hasBridge {
				rendered[i].content = fmt.Sprintf("[omitted earlier %s message (%d bytes); call %s%s(message_index=%d) if needed]",
					rendered[i].role, origBytes, mcpToolPrefix, mcpInternalReadOmitted, rendered[i].index)
			} else {
				rendered[i].content = fmt.Sprintf("[omitted earlier %s message (%d bytes)]", rendered[i].role, origBytes)
			}
			rendered[i].toolCalls = ""
		}
	}

	// Pass 4a: Drop oldest stubbed middle non-system messages if there are hundreds of turns.
	for i := 0; i < protectStart && totalLen() > budget; i++ {
		if rendered[i].role == "system" || rendered[i].role == "developer" {
			continue
		}
		recordOmitted(rendered[i])
		rendered[i].dropped = true
	}

	// Pass 4b: Cap oversized system/developer prompts to 35% of budget.
	if totalLen() > budget {
		sysCap := budget * 35 / 100
		if sysCap < 4000 {
			sysCap = 4000
		}
		for i := 0; i < len(rendered) && totalLen() > budget; i++ {
			if rendered[i].role != "system" && rendered[i].role != "developer" {
				continue
			}
			if len(rendered[i].content) > sysCap {
				recordOmitted(rendered[i])
				head := sysCap * 65 / 100
				tail := sysCap * 25 / 100
				marker := omissionHint(rendered[i].index, len(rendered[i].content)-head-tail, hasBridge)
				rendered[i].content = shrinkHeadTail(rendered[i].content, head, tail, marker)
			}
		}
	}

	// Pass 4c: If even the protected recent turns exceed budget, trim older protected turns first,
	// preserving the final message as long as possible.
	for i := protectStart; i < len(rendered) && totalLen() > budget; i++ {
		excess := totalLen() - budget
		if len(rendered[i].toolCalls) > 1000 && excess > 0 {
			recordOmitted(rendered[i])
			keep := len(rendered[i].toolCalls) - excess - 200
			if keep < 400 {
				keep = 400
			}
			head := keep * 60 / 100
			tail := keep - head
			marker := omissionHint(rendered[i].index, len(rendered[i].toolCalls)-keep, hasBridge)
			rendered[i].toolCalls = shrinkHeadTail(rendered[i].toolCalls, head, tail, marker)
		}
		if totalLen() <= budget {
			break
		}
		excess = totalLen() - budget
		if len(rendered[i].content) > 1000 && excess > 0 {
			recordOmitted(rendered[i])
			keep := len(rendered[i].content) - excess - 200
			if keep < 400 {
				keep = 400
			}
			head := keep * 60 / 100
			tail := keep - head
			marker := omissionHint(rendered[i].index, len(rendered[i].content)-keep, hasBridge)
			rendered[i].content = shrinkHeadTail(rendered[i].content, head, tail, marker)
		}
	}

	banner := ""
	if len(omitted) > 0 {
		if bridge != nil {
			bridge.setOmittedContext(omitted)
			banner = fmt.Sprintf("[NOTE: %d earlier message(s) were compacted from %d bytes so the latest user request is never truncated. Call `%s%s(message_index=N)` to read any omitted message in full.]\n\n",
				len(omitted), origLen, mcpToolPrefix, mcpInternalReadOmitted)
		} else {
			banner = fmt.Sprintf("[NOTE: %d earlier message(s) were compacted from %d bytes so the latest user request is never truncated.]\n\n",
				len(omitted), origLen)
		}
	}

	out := assemble(banner)
	// Final hard safety cap in case preamble + huge single message still slightly exceeds compactLimit.
	if len(out) > compactLimit {
		keepTail := compactLimit * 60 / 100
		keepHead := compactLimit - keepTail - 128
		if keepHead < 512 {
			keepHead = 512
			keepTail = compactLimit - keepHead - 128
		}
		if keepTail > 0 {
			out = utf8Head(out, keepHead) + "\n...[middle compacted to prevent tail truncation]...\n" + utf8Tail(out, keepTail)
		}
	}
	log.Printf("cliproxy-antigravity: compacted oversized acp prompt (%d -> %d bytes, omitted=%d messages, limit=%d)", origLen, len(out), len(omitted), compactLimit)
	return out, nil
}

func compactFollowUpText(text string, limit int) string {
	if limit <= 0 || len(text) <= limit {
		return text
	}
	const marker = "\n...[middle of follow-up message compacted to prevent tail truncation]...\n"
	if limit <= len(marker)+64 {
		return utf8Tail(text, limit)
	}
	keepTail := (limit - len(marker)) * 65 / 100
	keepHead := (limit - len(marker)) - keepTail
	return utf8Head(text, keepHead) + marker + utf8Tail(text, keepTail)
}
