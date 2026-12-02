package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
)

// Session reuse: Antigravity only hits its prompt cache inside one session, so a finished turn stays
// open under a fingerprint of the transcript the client will resend and the next turn continues it.

const (
	acpConvIdleTTL      = 30 * time.Minute
	acpConvSuspendedTTL = 15 * time.Minute
	acpConvMax          = 256
)

type acpConv struct {
	client    *acpClient
	sessionID string
	bridge    *acpMCPBridge
	turn      *acpTurn
	scope     string
	toolsHash string
	convKey   string
	callID    string
	lastUsed  time.Time
}

func (c *acpConv) close() {
	if c == nil {
		return
	}
	if c.turn != nil {
		c.turn.abort()
		c.turn = nil
	}
	if c.bridge != nil {
		c.bridge.close()
		c.bridge = nil
	}
	if c.client != nil && c.sessionID != "" {
		c.client.closeSession(c.sessionID)
	}
}

func (c *acpConv) isExpired(now time.Time) bool {
	if c == nil || c.client == nil || !c.client.alive() {
		return true
	}
	if c.turn != nil {
		if c.turn.pendingCall == nil || !c.turn.pendingCall.alive() {
			return true
		}
		return now.Sub(c.lastUsed) > acpConvSuspendedTTL
	}
	return now.Sub(c.lastUsed) > acpConvIdleTTL
}

var acpConvs = struct {
	sync.Mutex
	m        map[string]*acpConv
	byCallID map[string]*acpConv
}{
	m:        map[string]*acpConv{},
	byCallID: map[string]*acpConv{},
}

func unlinkConvLocked(c *acpConv) {
	if c == nil {
		return
	}
	if c.convKey != "" && acpConvs.m[c.convKey] == c {
		delete(acpConvs.m, c.convKey)
	}
	if c.callID != "" && acpConvs.byCallID[c.callID] == c {
		delete(acpConvs.byCallID, c.callID)
	}
}

// takeConv removes the conversation stored under key, so two requests never share a live turn.
func takeConv(key string) *acpConv {
	acpConvs.Lock()
	c := acpConvs.m[key]
	if c != nil {
		unlinkConvLocked(c)
	}
	acpConvs.Unlock()
	if c == nil {
		return nil
	}
	if !c.client.alive() {
		safeGo("closeConv", c.close)
		return nil
	}
	return c
}

// takeSuspendedConvByCallID recovers a suspended native MCP turn by its unique tool_call_id
// when a proxy translator altered assistant text formatting enough to miss the primary convKey,
// while still enforcing exact scope and tool-schema equality. If the matching callID exists
// under a different scope or updated tool list (e.g. after ToolSearch), it is retired at once
// so its suspended MCP request and ACP session do not linger.
func takeSuspendedConvByCallID(callID, scope, tHash string) *acpConv {
	if callID == "" {
		return nil
	}
	acpConvs.Lock()
	c := acpConvs.byCallID[callID]
	if c == nil {
		acpConvs.Unlock()
		return nil
	}
	unlinkConvLocked(c)
	acpConvs.Unlock()
	if c.scope != scope || c.toolsHash != tHash || c.isExpired(time.Now()) {
		if c.bridge != nil {
			c.bridge.close()
		}
		safeGo("closeConv", c.close)
		return nil
	}
	return c
}

func putConv(key string, c *acpConv) {
	now := time.Now()
	c.lastUsed = now
	c.convKey = key
	if c.turn != nil && c.turn.pendingCall != nil {
		c.callID = c.turn.pendingCall.call.ID
	} else {
		c.callID = ""
	}
	var evict []*acpConv
	acpConvs.Lock()
	if old := acpConvs.m[key]; old != nil && old != c {
		unlinkConvLocked(old)
		evict = append(evict, old)
	}
	acpConvs.m[key] = c
	if c.callID != "" {
		if old := acpConvs.byCallID[c.callID]; old != nil && old != c {
			unlinkConvLocked(old)
			evict = append(evict, old)
		}
		acpConvs.byCallID[c.callID] = c
	}
	for _, v := range acpConvs.m {
		if v != c && v.isExpired(now) {
			unlinkConvLocked(v)
			evict = append(evict, v)
		}
	}
	for len(acpConvs.m) > acpConvMax {
		var oldest *acpConv
		for _, v := range acpConvs.m {
			if oldest == nil || v.lastUsed.Before(oldest.lastUsed) {
				oldest = v
			}
		}
		if oldest == nil {
			break
		}
		unlinkConvLocked(oldest)
		evict = append(evict, oldest)
	}
	acpConvs.Unlock()
	for _, v := range evict {
		v := v
		safeGo("closeConv", v.close)
	}
}

// restoreConv puts an unused conversation back unless a newer entry already replaced key.
func restoreConv(key string, c *acpConv) {
	if c == nil || !c.client.alive() {
		if c != nil {
			safeGo("closeConv", c.close)
		}
		return
	}
	closeUnused := false
	acpConvs.Lock()
	if existing := acpConvs.m[key]; existing == nil {
		c.lastUsed = time.Now()
		c.convKey = key
		acpConvs.m[key] = c
		if c.callID != "" {
			acpConvs.byCallID[c.callID] = c
		}
	} else if existing != c {
		closeUnused = true
	}
	acpConvs.Unlock()
	if closeUnused {
		safeGo("closeConv", c.close)
	}
}

func dropAllConvs() {
	acpConvs.Lock()
	all := make([]*acpConv, 0, len(acpConvs.m))
	for _, v := range acpConvs.m {
		all = append(all, v)
	}
	acpConvs.m = map[string]*acpConv{}
	acpConvs.byCallID = map[string]*acpConv{}
	acpConvs.Unlock()
	for _, v := range all {
		v := v
		safeGo("closeConv", v.close)
	}
}

// acpPlan carries the prompts for a request: when a stored session matches the history, only
// follow is built up front so historical attachment URLs are only fetched on a cache miss/replay.
type acpPlan struct {
	full            []acpPromptBlock
	hasFull         bool
	follow          []acpPromptBlock
	reuse           *acpConv
	resumeSuspended bool
	mcpReply        mcpToolReply
	useNativeMCP    bool
	scope           string
	toolsHash       string
	tools           []json.RawMessage
	messages        []chatMessage
	chatReq         chatCompletionRequest
	opts            agyOptions
	cfg             pluginConfig
	debug           string
	mediaRefs       []string
}

func (p *acpPlan) ensureFull() ([]acpPromptBlock, error) {
	if p.hasFull {
		return p.full, nil
	}
	full, paths, err := buildACPBlocks(p.chatReq, p.opts, p.cfg)
	if err != nil {
		return nil, err
	}
	p.full = full
	p.hasFull = true
	p.mediaRefs = append(p.mediaRefs, paths...)
	return p.full, nil
}

func (p *acpPlan) buildFullForBridge(bridge *acpMCPBridge) ([]acpPromptBlock, error) {
	if bridge == nil && p.hasFull {
		return p.full, nil
	}
	full, paths, err := buildACPBlocksWithBridge(p.chatReq, p.opts, p.cfg, bridge)
	if err != nil {
		return nil, err
	}
	p.mediaRefs = append(p.mediaRefs, paths...)
	if bridge == nil {
		p.full = full
		p.hasFull = true
	}
	return full, nil
}

func (p *acpPlan) releaseMedia() {
	if len(p.mediaRefs) > 0 {
		releaseMediaRefs(p.mediaRefs)
		p.mediaRefs = nil
	}
}

func convScope(cfg pluginConfig, opts agyOptions) string {
	return cfg.AccountHome + "\x00" + cfg.Workdir + "\x00" + opts.NativeModel + "\x00" + opts.ReasoningEffort
}

func convToolsHash(tools []json.RawMessage, toolChoice any) string {
	h := sha256.New()
	for _, t := range tools {
		h.Write([]byte(canonJSON(t)))
		h.Write([]byte{0})
	}
	if isToolChoiceNone(toolChoice) {
		h.Write([]byte("choice:none"))
	} else {
		h.Write([]byte("choice:active"))
	}
	return hex.EncodeToString(h.Sum(nil))
}

func firstTrailingToolCallID(messages []chatMessage) string {
	for _, m := range messages {
		if canonRole(m.Role) == "tool" && strings.TrimSpace(m.ToolCallID) != "" {
			return strings.TrimSpace(m.ToolCallID)
		}
	}
	return ""
}

func hasTrailingToolMessage(messages []chatMessage) bool {
	for _, m := range messages {
		if canonRole(m.Role) == "tool" {
			return true
		}
	}
	return false
}

func planACP(req rpcExecutorRequest, opts agyOptions, cfg pluginConfig) (*acpPlan, error) {
	chatReq, err := decodeChatRequest(req.Payload)
	if err != nil {
		return nil, err
	}
	useNative := shouldUseNativeMCP(cfg, chatReq)
	plan := &acpPlan{
		useNativeMCP: useNative,
		scope:        convScope(cfg, opts),
		toolsHash:    convToolsHash(chatReq.Tools, chatReq.ToolChoice),
		tools:        chatReq.Tools,
		messages:     chatReq.Messages,
		chatReq:      chatReq,
		opts:         opts,
		cfg:          cfg,
		debug:        cfg.ConvDebugFile,
	}
	last := lastAssistantIndex(chatReq.Messages)
	if last < 0 || last == len(chatReq.Messages)-1 {
		convDebug(plan.debug, map[string]any{"event": "lookup", "skip": "no assistant turn", "n": len(chatReq.Messages), "src": req.SourceFormat})
		if !useNative {
			if _, err := plan.ensureFull(); err != nil {
				return nil, err
			}
		}
		return plan, nil
	}
	followMsgs := chatReq.Messages[last+1:]
	key := convKey(plan.scope, plan.tools, chatReq.Messages[:last+1])
	conv := takeConv(key)
	matchedByCallID := false
	if conv == nil && useNative {
		if callID := firstTrailingToolCallID(followMsgs); callID != "" {
			conv = takeSuspendedConvByCallID(callID, plan.scope, plan.toolsHash)
			matchedByCallID = conv != nil
		}
	}
	convDebug(plan.debug, map[string]any{"event": "lookup", "key": key[:12], "hit": conv != nil, "by_call_id": matchedByCallID, "suspended": conv != nil && conv.turn != nil, "n": len(chatReq.Messages),
		"tools": len(chatReq.Tools), "scope": plan.scope, "src": req.SourceFormat, "msgs": describeMessages(chatReq.Messages[:last+1])})
	if conv != nil {
		// Case 1: Suspended native MCP tool call waiting for tool_result.
		if conv.turn != nil {
			if hasTrailingToolMessage(followMsgs) && conv.turn.pendingCall != nil && conv.turn.pendingCall.alive() && (conv.toolsHash == "" || conv.toolsHash == plan.toolsHash) {
				plan.reuse = conv
				plan.resumeSuspended = true
				plan.mcpReply = buildMCPToolReply(followMsgs, conv.turn.pendingCall.call.ID)
				return plan, nil
			}
			// Stale/expired suspended turn, tool schema changed (e.g. ToolSearch), or user sent
			// a fresh message instead of tool_result: close the old session and replay cleanly.
			safeGo("closeConv", conv.close)
			conv = nil
		}
	}
	if conv != nil {
		// Case 2: Idle open session from a previous end_turn.
		// Verify native MCP bridge state matches the current request's tool configuration.
		if (conv.bridge != nil) != useNative {
			safeGo("closeConv", conv.close)
			conv = nil
		}
	}
	if conv != nil {
		var attachments []acpPromptBlock
		text, err := buildFollowUpPromptFor(followMsgs, len(chatReq.Tools) > 0 && !isToolChoiceNone(chatReq.ToolChoice), conv.bridge != nil, cfg.Workdir, &attachments)
		if err == nil && cfg.MaxPromptBytes > 0 && len(text) > cfg.MaxPromptBytes {
			if cfg.MaxPromptAction == promptActionError {
				releaseMediaRefs(mediaPathsFromBlocks(attachments))
				log.Printf("cliproxy-antigravity: rejecting oversized acp follow-up prompt (%d bytes > max_prompt_bytes=%d, messages=%d, tools=%d, model=%s)", len(text), cfg.MaxPromptBytes, len(followMsgs), len(chatReq.Tools), opts.NativeModel)
				err = promptTooLargeErrorWithContext(len(text), cfg.MaxPromptBytes, len(followMsgs), len(chatReq.Tools))
			} else {
				origLen := len(text)
				text = compactFollowUpText(text, cfg.MaxPromptBytes)
				log.Printf("cliproxy-antigravity: compacted oversized acp follow-up prompt (%d -> %d bytes, limit=%d)", origLen, len(text), cfg.MaxPromptBytes)
			}
		}
		if err == nil {
			plan.reuse = conv
			plan.follow = append([]acpPromptBlock{{"type": "text", "text": text}}, attachments...)
			plan.mediaRefs = append(plan.mediaRefs, mediaPathsFromBlocks(attachments)...)
			return plan, nil
		}
		restoreConv(key, conv)
		return nil, err
	}
	if !useNative {
		if _, err := plan.ensureFull(); err != nil {
			return nil, err
		}
	}
	return plan, nil
}

// retainConv keeps a finished turn's session for the request that will carry this reply as history.
func (p *acpPlan) retainConv(conv *acpConv, reply string, toolCalls []openAIToolCall, isToolCall bool) {
	p.retainConvWithProse(conv, reply, "", toolCalls, isToolCall)
}

func (p *acpPlan) retainConvWithProse(conv *acpConv, reply, emittedProse string, toolCalls []openAIToolCall, isToolCall bool) {
	if conv == nil {
		return
	}
	if !isToolCall && strings.TrimSpace(reply) == "" {
		safeGo("closeConv", conv.close)
		return
	}
	conv.scope = p.scope
	conv.toolsHash = p.toolsHash
	assistant := chatMessage{Role: "assistant"}
	if isToolCall {
		if strings.TrimSpace(emittedProse) != "" {
			assistant.Content, _ = json.Marshal(emittedProse)
		} else {
			assistant.Content = json.RawMessage("null")
		}
		assistant.ToolCalls, _ = json.Marshal(toolCalls)
	} else {
		assistant.Content, _ = json.Marshal(reply)
	}
	history := append(append([]chatMessage(nil), p.messages...), assistant)
	key := convKey(p.scope, p.tools, history)
	convDebug(p.debug, map[string]any{"event": "store", "key": key[:12], "suspended": conv.turn != nil, "n": len(history), "tools": len(p.tools),
		"scope": p.scope, "msgs": describeMessages(history)})
	putConv(key, conv)
}

func lastAssistantIndex(messages []chatMessage) int {
	for i := len(messages) - 1; i >= 0; i-- {
		if strings.EqualFold(strings.TrimSpace(messages[i].Role), "assistant") {
			return i
		}
	}
	return -1
}

func startsWithSlash(text string) bool {
	return strings.HasPrefix(strings.TrimLeftFunc(text, unicode.IsSpace), "/")
}

func buildFollowUpPrompt(messages []chatMessage, hasTools bool, workdir string, attachments *[]acpPromptBlock) (string, error) {
	return buildFollowUpPromptFor(messages, hasTools, false, workdir, attachments)
}

func buildFollowUpPromptFor(messages []chatMessage, hasTools, useNativeMCP bool, workdir string, attachments *[]acpPromptBlock) (string, error) {
	if !hasTools && len(messages) == 1 && canonRole(messages[0].Role) == "user" {
		content, err := messageContent(messages[0].Content, workdir, attachments)
		if err != nil {
			return "", err
		}
		// Never pass a bare "/" message to agy acp, which has no --disable-slash-commands flag.
		if !startsWithSlash(content) {
			return content, nil
		}
	}
	var b strings.Builder
	for i, msg := range messages {
		content, err := messageContent(msg.Content, workdir, attachments)
		if err != nil {
			return "", fmt.Errorf("message %d: %w", i+1, err)
		}
		b.WriteString("--- message role=" + canonRole(msg.Role))
		if msg.Name != "" {
			b.WriteString(" name=" + msg.Name)
		}
		if msg.ToolCallID != "" {
			b.WriteString(" tool_call_id=" + msg.ToolCallID)
		}
		b.WriteString(" ---\n")
		if content != "" {
			b.WriteString(strings.TrimRight(content, "\n") + "\n")
		}
	}
	if hasTools {
		if useNativeMCP {
			b.WriteString("\n[Client-side tools remain available natively as `mcp_c_*` MCP tools. Always invoke them directly rather than built-in tools or ```tool_calls blocks.]\n")
		} else {
			b.WriteString("\n[The client-side tools listed earlier in this conversation are still available. To call one, reply ONLY with a ```tool_calls JSON block as instructed earlier.]\n")
		}
	}
	return b.String(), nil
}

// convKey fingerprints a transcript. It ignores what proxies rewrite on the way back (tool call IDs,
// whitespace, argument key order, text-vs-block content) so a client's echo matches what was sent.
func convKey(scope string, tools []json.RawMessage, messages []chatMessage) string {
	h := sha256.New()
	write := func(s string) {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	write(scope)
	for _, t := range tools {
		write(canonJSON(t))
	}
	write("\x1e")
	for _, m := range messages {
		write(canonRole(m.Role))
		write(canonText(m.Content))
		for _, call := range canonToolCalls(m.ToolCalls) {
			write(call)
		}
		write("\x1e")
	}
	return hex.EncodeToString(h.Sum(nil))
}

func canonRole(role string) string {
	switch r := strings.ToLower(strings.TrimSpace(role)); r {
	case "", "user":
		return "user"
	case "developer":
		return "system"
	default:
		return r
	}
}

func canonContent(raw json.RawMessage) string {
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var blocks []map[string]any
	if json.Unmarshal(raw, &blocks) != nil {
		return string(raw)
	}
	var parts []string
	for _, block := range blocks {
		if text, ok := block["text"].(string); ok {
			parts = append(parts, text)
			continue
		}
		encoded, _ := json.Marshal(block)
		sum := sha256.Sum256(encoded)
		parts = append(parts, "[block "+hex.EncodeToString(sum[:8])+"]")
	}
	return strings.Join(parts, "")
}

// canonText drops all whitespace: streamed replies come back split into parts at arbitrary points,
// sometimes mid-word, so only the non-space characters are stable.
func canonText(raw json.RawMessage) string {
	return strings.Join(strings.Fields(canonContent(raw)), "")
}

func canonToolCalls(raw json.RawMessage) []string {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	var calls []struct {
		Function struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &calls) != nil {
		return []string{canonJSON(raw)}
	}
	out := make([]string, 0, len(calls))
	for _, c := range calls {
		out = append(out, c.Function.Name+"("+canonJSON(json.RawMessage(normalizeArguments(c.Function.Arguments)))+")")
	}
	sort.Strings(out)
	return out
}

// canonJSON re-encodes JSON with sorted object keys; invalid JSON is returned trimmed.
func canonJSON(raw json.RawMessage) string {
	var v any
	if json.Unmarshal(raw, &v) != nil {
		return strings.TrimSpace(string(raw))
	}
	out, _ := json.Marshal(v)
	return string(out)
}

var convDebugMu sync.Mutex

// convDebug appends one JSON line when conv_debug_file is set; it holds message excerpts, so it is
// meant for short troubleshooting sessions only.
func convDebug(path string, event map[string]any) {
	if path == "" {
		return
	}
	event["time"] = time.Now().Format(time.RFC3339Nano)
	line, err := json.Marshal(event)
	if err != nil {
		return
	}
	convDebugMu.Lock()
	defer convDebugMu.Unlock()
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(line, '\n'))
}

func describeMessages(messages []chatMessage) []map[string]any {
	out := make([]map[string]any, 0, len(messages))
	for _, m := range messages {
		text := canonText(m.Content)
		calls := strings.Join(canonToolCalls(m.ToolCalls), ";")
		sum := sha256.Sum256([]byte(canonRole(m.Role) + "\x00" + text + "\x00" + calls))
		head, tail := text, ""
		if len(text) > 80 {
			head, tail = text[:80], text[len(text)-40:]
		}
		entry := map[string]any{"role": canonRole(m.Role), "sha": hex.EncodeToString(sum[:6]), "len": len(text), "head": head}
		if tail != "" {
			entry["tail"] = tail
		}
		if calls != "" {
			if len(calls) > 160 {
				calls = calls[:160]
			}
			entry["calls"] = calls
		}
		if len(m.Content) > 0 && m.Content[0] == '[' {
			entry["blocks"] = true
		}
		out = append(out, entry)
	}
	return out
}
