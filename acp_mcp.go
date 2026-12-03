package main

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	mcpBridgeServerName      = "c"
	mcpToolPrefix            = "mcp_" + mcpBridgeServerName + "_"
	mcpInternalReadOmitted   = "_read_omitted_context"
	mcpMaxToolNameLen        = 56
	mcpProtocolVersion       = "2025-03-26"
	mcpMaxBodyBytes          = 32 << 20 // 32 MiB max single MCP JSON-RPC payload
	mcpCallChannelCap        = 32
	mcpDefaultReadOmittedLim = 12000
	mcpMaxReadOmittedLim     = 40000
)

// mcpProgressKeepaliveInterval controls how often long-running suspended MCP tools/call
// requests emit Streamable HTTP SSE notifications/progress heartbeats to keep agy's MCP
// client alive while the user's machine runs slow commands. Overridden in unit tests.
var mcpProgressKeepaliveInterval = 15 * time.Second

type mcpToolDef struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"inputSchema"`
}

type mcpToolReply struct {
	Content []map[string]any `json:"content"`
	IsError bool             `json:"isError,omitempty"`
}

// mcpPendingCall represents one in-flight MCP tools/call HTTP request from `agy`
// that is suspended while the client (e.g. Claude Code) executes the tool locally.
type mcpPendingCall struct {
	call     openAIToolCall
	replyCh  chan mcpToolReply
	doneCh   chan struct{}
	doneOnce sync.Once
}

func (p *mcpPendingCall) markDone() {
	p.doneOnce.Do(func() { close(p.doneCh) })
}

func (p *mcpPendingCall) alive() bool {
	if p == nil {
		return false
	}
	select {
	case <-p.doneCh:
		return false
	default:
		return true
	}
}

// acpMCPBridge exposes a session's OpenAI/Anthropic client tools to `agy acp`
// as a native loopback Streamable-HTTP MCP server so the upstream model emits
// native structured function calls instead of fragile fenced JSON text.
type acpMCPBridge struct {
	token     string
	url       string
	mu        sync.RWMutex
	tools     []mcpToolDef
	mcpToOrig map[string]string
	origToMCP map[string]string
	omitted   map[int]string // 1-based message index -> full omitted text

	callCh    chan *mcpPendingCall
	seq       atomic.Int64
	closed    chan struct{}
	closeOnce sync.Once
}

func (b *acpMCPBridge) setOmittedContext(omitted map[int]string) {
	if b == nil || len(omitted) == 0 {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.omitted = omitted
	for _, t := range b.tools {
		if t.Name == mcpInternalReadOmitted {
			return
		}
	}
	b.tools = append(b.tools, mcpToolDef{
		Name:        mcpInternalReadOmitted,
		Description: "Read full content of an earlier conversation message that was compacted to stay within prompt size limits. Handled directly by the proxy.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"message_index": map[string]any{"type": "integer", "description": "1-based message index noted in the omission marker"},
				"offset":        map[string]any{"type": "integer", "description": "Character/byte offset to start reading from (default 0)"},
				"limit":         map[string]any{"type": "integer", "description": "Maximum bytes to return (default 12000, max 40000)"},
			},
			"required": []string{"message_index"},
		},
	})
}

func (b *acpMCPBridge) snapshotTools() []mcpToolDef {
	b.mu.RLock()
	out := make([]mcpToolDef, len(b.tools))
	copy(out, b.tools)
	b.mu.RUnlock()
	return out
}

func (b *acpMCPBridge) readOmittedContext(rawArgs json.RawMessage) (string, bool) {
	var args struct {
		MessageIndex int `json:"message_index"`
		Offset       int `json:"offset"`
		Limit        int `json:"limit"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil || args.MessageIndex <= 0 {
		return "invalid arguments: message_index (positive integer) is required", true
	}
	b.mu.RLock()
	full, ok := b.omitted[args.MessageIndex]
	b.mu.RUnlock()
	if !ok {
		return fmt.Sprintf("no omitted content stored for message %d", args.MessageIndex), true
	}
	offset := args.Offset
	if offset < 0 {
		offset = 0
	}
	if offset >= len(full) {
		return fmt.Sprintf("[EOF: message %d has %d total bytes]", args.MessageIndex, len(full)), false
	}
	// Align offset to UTF-8 rune boundary.
	for offset > 0 && offset < len(full) && (full[offset]&0xc0) == 0x80 {
		offset++
	}
	limit := args.Limit
	if limit <= 0 {
		limit = mcpDefaultReadOmittedLim
	}
	if limit > mcpMaxReadOmittedLim {
		limit = mcpMaxReadOmittedLim
	}
	end := offset + limit
	if end > len(full) {
		end = len(full)
	} else {
		for end > offset && end < len(full) && (full[end]&0xc0) == 0x80 {
			end--
		}
	}
	chunk := full[offset:end]
	if end < len(full) {
		chunk += fmt.Sprintf("\n[... %d more bytes remain in message %d; call again with offset=%d]", len(full)-end, args.MessageIndex, end)
	}
	return chunk, false
}

func (b *acpMCPBridge) serverEntry() map[string]any {
	return map[string]any{
		"name":    mcpBridgeServerName,
		"type":    "http",
		"url":     b.url,
		"headers": []any{},
	}
}

func (b *acpMCPBridge) close() {
	if b == nil {
		return
	}
	b.closeOnce.Do(func() {
		mcpServer.unregister(b.token)
		close(b.closed)
	})
}

func bridgeCallCh(b *acpMCPBridge) <-chan *mcpPendingCall {
	if b == nil {
		return nil
	}
	return b.callCh
}

type mcpHTTPServerState struct {
	mu      sync.Mutex
	ln      net.Listener
	srv     *http.Server
	port    int
	bridges map[string]*acpMCPBridge
}

var mcpServer = &mcpHTTPServerState{
	bridges: map[string]*acpMCPBridge{},
}

func (s *mcpHTTPServerState) ensureStarted() (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ln != nil {
		return s.port, nil
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("starting loopback MCP bridge server: %w", err)
	}
	tcpAddr, ok := ln.Addr().(*net.TCPAddr)
	if !ok {
		_ = ln.Close()
		return 0, errors.New("loopback MCP listener did not bind a TCP address")
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/mcp/", s.handleMCP)
	srv := &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 30 * time.Second,
		// WriteTimeout is intentionally 0 so suspended tools/call requests stay open
		// while the client executes long-running commands locally.
	}
	s.ln = ln
	s.srv = srv
	s.port = tcpAddr.Port
	safeGo("mcpBridgeHTTP", func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("cliproxy-antigravity: loopback MCP server stopped: %v", err)
		}
	})
	return s.port, nil
}

func (s *mcpHTTPServerState) register(token string, b *acpMCPBridge) {
	s.mu.Lock()
	s.bridges[token] = b
	s.mu.Unlock()
}

func (s *mcpHTTPServerState) unregister(token string) {
	s.mu.Lock()
	delete(s.bridges, token)
	s.mu.Unlock()
}

func (s *mcpHTTPServerState) lookup(token string) *acpMCPBridge {
	s.mu.Lock()
	b := s.bridges[token]
	s.mu.Unlock()
	return b
}

func shutdownMCPServer() {
	mcpServer.mu.Lock()
	srv := mcpServer.srv
	ln := mcpServer.ln
	bridges := mcpServer.bridges
	mcpServer.srv = nil
	mcpServer.ln = nil
	mcpServer.port = 0
	mcpServer.bridges = map[string]*acpMCPBridge{}
	mcpServer.mu.Unlock()

	for _, b := range bridges {
		b.closeOnce.Do(func() { close(b.closed) })
	}
	if srv != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = srv.Shutdown(ctx)
		cancel()
	} else if ln != nil {
		_ = ln.Close()
	}
}

func newMCPToken() string {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err == nil {
		return hex.EncodeToString(buf)
	}
	return fmt.Sprintf("%d", time.Now().UnixNano())
}

func newACPMCPBridge(tools []json.RawMessage) (*acpMCPBridge, error) {
	defs, mcpToOrig, origToMCP := mcpToolsFromOpenAI(tools)
	if len(defs) == 0 {
		return nil, nil
	}
	port, err := mcpServer.ensureStarted()
	if err != nil {
		return nil, err
	}
	token := newMCPToken()
	b := &acpMCPBridge{
		token:     token,
		url:       fmt.Sprintf("http://127.0.0.1:%d/mcp/%s", port, token),
		tools:     defs,
		mcpToOrig: mcpToOrig,
		origToMCP: origToMCP,
		callCh:    make(chan *mcpPendingCall, mcpCallChannelCap),
		closed:    make(chan struct{}),
	}
	mcpServer.register(token, b)
	return b, nil
}

type mcpRPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

func (s *mcpHTTPServerState) handleMCP(w http.ResponseWriter, r *http.Request) {
	token := strings.TrimPrefix(r.URL.Path, "/mcp/")
	token = strings.TrimSpace(token)
	b := s.lookup(token)
	if b == nil {
		http.Error(w, "unknown MCP session", http.StatusNotFound)
		return
	}
	if r.Method == http.MethodDelete {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	raw, err := io.ReadAll(io.LimitReader(r.Body, mcpMaxBodyBytes+1))
	if err != nil {
		http.Error(w, "failed to read request body", http.StatusBadRequest)
		return
	}
	if len(raw) > mcpMaxBodyBytes {
		http.Error(w, "request body too large", http.StatusRequestEntityTooLarge)
		return
	}

	var req mcpRPCRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      nil,
			"error":   map[string]any{"code": -32700, "message": "parse error"},
		})
		return
	}

	// JSON-RPC notifications (no ID or notifications/*) get 202 Accepted.
	if strings.HasPrefix(req.Method, "notifications/") || len(req.ID) == 0 || string(req.ID) == "null" {
		w.WriteHeader(http.StatusAccepted)
		return
	}

	switch req.Method {
	case "initialize":
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result": map[string]any{
				"protocolVersion": mcpProtocolVersion,
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": mcpBridgeServerName, "version": pluginVersion},
			},
		})
	case "server/discover", "ping":
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result":  map[string]any{},
		})
	case "tools/list":
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result": map[string]any{
				"tools": b.snapshotTools(),
			},
		})
	case "tools/call":
		s.handleToolsCall(w, r, b, req)
	default:
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result":  map[string]any{},
		})
	}
}

func (s *mcpHTTPServerState) handleToolsCall(w http.ResponseWriter, r *http.Request, b *acpMCPBridge, req mcpRPCRequest) {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Meta      struct {
			ProgressToken json.RawMessage `json:"progressToken"`
		} `json:"_meta"`
	}
	if err := json.Unmarshal(req.Params, &params); err != nil || strings.TrimSpace(params.Name) == "" {
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"error":   map[string]any{"code": -32602, "message": "invalid tools/call params"},
		})
		return
	}

	// Internal proxy-only helper tool: answer immediately without suspending or notifying the client.
	if params.Name == mcpInternalReadOmitted {
		text, isErr := b.readOmittedContext(params.Arguments)
		res := map[string]any{
			"content": []map[string]any{{"type": "text", "text": text}},
		}
		if isErr {
			res["isError"] = true
		}
		writeMCPJSON(w, map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result":  res,
		})
		return
	}

	origName := params.Name
	if mapped, ok := b.mcpToOrig[params.Name]; ok {
		origName = mapped
	}
	argsJSON := normalizeArguments(params.Arguments)
	seq := b.seq.Add(1) - 1
	pending := &mcpPendingCall{
		call: openAIToolCall{
			Index: 0,
			ID:    fmt.Sprintf("call_%s_%d", newCallID(), seq),
			Type:  "function",
			Function: openAIFunctionCallDesc{
				Name:      origName,
				Arguments: argsJSON,
			},
		},
		replyCh: make(chan mcpToolReply, 1),
		doneCh:  make(chan struct{}),
	}
	defer pending.markDone()

	select {
	case b.callCh <- pending:
	case <-b.closed:
		writeMCPJSON(w, mcpCancelError(req.ID, "MCP bridge session closed"))
		return
	case <-r.Context().Done():
		return
	}

	flusher, canFlush := w.(http.Flusher)
	hasProgressToken := len(params.Meta.ProgressToken) > 0 && string(params.Meta.ProgressToken) != "null"
	canSSE := canFlush && hasProgressToken && strings.Contains(strings.ToLower(r.Header.Get("Accept")), "text/event-stream") && mcpProgressKeepaliveInterval > 0

	var ticker *time.Ticker
	var tickCh <-chan time.Time
	if canSSE {
		ticker = time.NewTicker(mcpProgressKeepaliveInterval)
		defer ticker.Stop()
		tickCh = ticker.C
	}

	sseStarted := false
	progressStep := 0
	writeSSEEvent := func(payload any) bool {
		raw, err := json.Marshal(payload)
		if err != nil {
			return false
		}
		if !sseStarted {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			sseStarted = true
		}
		if _, err := fmt.Fprintf(w, "event: message\ndata: %s\n\n", raw); err != nil {
			return false
		}
		flusher.Flush()
		return true
	}

	for {
		select {
		case reply := <-pending.replyCh:
			content := reply.Content
			if len(content) == 0 {
				content = []map[string]any{{"type": "text", "text": ""}}
			}
			res := map[string]any{"content": content}
			if reply.IsError {
				res["isError"] = true
			}
			payload := map[string]any{
				"jsonrpc": "2.0",
				"id":      req.ID,
				"result":  res,
			}
			if sseStarted {
				writeSSEEvent(payload)
			} else {
				writeMCPJSON(w, payload)
			}
			return
		case <-tickCh:
			progressStep++
			note := map[string]any{
				"jsonrpc": "2.0",
				"method":  "notifications/progress",
				"params": map[string]any{
					"progressToken": params.Meta.ProgressToken,
					"progress":      progressStep,
					"message":       fmt.Sprintf("client tool %s still running", origName),
				},
			}
			if !writeSSEEvent(note) {
				return
			}
		case <-b.closed:
			payload := mcpCancelError(req.ID, "MCP bridge session closed")
			if sseStarted {
				writeSSEEvent(payload)
			} else {
				writeMCPJSON(w, payload)
			}
			return
		case <-r.Context().Done():
			return
		}
	}
}

func mcpCancelError(id json.RawMessage, msg string) map[string]any {
	return map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"error":   map[string]any{"code": -32000, "message": msg},
	}
}

func writeMCPJSON(w http.ResponseWriter, payload any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		http.Error(w, "marshal error", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(raw)
}

func isToolChoiceNone(toolChoice any) bool {
	if s, ok := toolChoice.(string); ok {
		return strings.EqualFold(strings.TrimSpace(s), "none")
	}
	if m, ok := toolChoice.(map[string]any); ok {
		if t, ok := m["type"].(string); ok && strings.EqualFold(strings.TrimSpace(t), "none") {
			return true
		}
	}
	return false
}

func forcedToolChoiceName(toolChoice any) (name string, required bool) {
	switch tc := toolChoice.(type) {
	case string:
		if strings.EqualFold(strings.TrimSpace(tc), "required") || strings.EqualFold(strings.TrimSpace(tc), "any") {
			return "", true
		}
	case map[string]any:
		if t, _ := tc["type"].(string); strings.EqualFold(strings.TrimSpace(t), "any") || strings.EqualFold(strings.TrimSpace(t), "required") {
			return "", true
		}
		if fn, ok := tc["function"].(map[string]any); ok {
			if n, _ := fn["name"].(string); strings.TrimSpace(n) != "" {
				return strings.TrimSpace(n), true
			}
		}
		if n, _ := tc["name"].(string); strings.TrimSpace(n) != "" {
			return strings.TrimSpace(n), true
		}
	}
	return "", false
}

func shouldUseNativeMCP(cfg pluginConfig, chatReq chatCompletionRequest) bool {
	return cfg.NativeMCPTools && len(chatReq.Tools) > 0 && !isToolChoiceNone(chatReq.ToolChoice)
}

// sanitizeMCPToolName makes an OpenAI/Anthropic tool name safe for Antigravity's
// `mcp_c_<name>` namespace while respecting Gemini's 64-character identifier cap.
func sanitizeMCPToolName(orig string, used map[string]bool) string {
	var b strings.Builder
	for i := 0; i < len(orig); i++ {
		c := orig[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	candidate := b.String()
	if candidate == "" {
		candidate = "tool"
	}
	if len(candidate) > mcpMaxToolNameLen {
		sum := sha256.Sum256([]byte(orig))
		suffix := hex.EncodeToString(sum[:3]) // 6 hex chars
		prefixLen := mcpMaxToolNameLen - 1 - len(suffix)
		candidate = candidate[:prefixLen] + "_" + suffix
	}
	if !used[candidate] {
		used[candidate] = true
		return candidate
	}
	for n := 2; ; n++ {
		suffix := fmt.Sprintf("_%d", n)
		base := candidate
		if len(base)+len(suffix) > mcpMaxToolNameLen {
			base = base[:mcpMaxToolNameLen-len(suffix)]
		}
		next := base + suffix
		if !used[next] {
			used[next] = true
			return next
		}
	}
}

func sanitizeMCPInputSchema(raw json.RawMessage) map[string]any {
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{},
	}
	if len(raw) == 0 || string(raw) == "null" {
		return schema
	}
	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil || parsed == nil {
		return schema
	}
	delete(parsed, "$schema")
	delete(parsed, "strict")
	if _, ok := parsed["type"]; !ok {
		parsed["type"] = "object"
	}
	if t, ok := parsed["type"].(string); ok && t == "object" {
		if _, hasProps := parsed["properties"]; !hasProps {
			parsed["properties"] = map[string]any{}
		}
	}
	return parsed
}

func mcpToolsFromOpenAI(tools []json.RawMessage) ([]mcpToolDef, map[string]string, map[string]string) {
	defs := make([]mcpToolDef, 0, len(tools))
	mcpToOrig := make(map[string]string, len(tools))
	origToMCP := make(map[string]string, len(tools))
	used := make(map[string]bool, len(tools))

	for _, raw := range tools {
		var spec struct {
			Type     string          `json:"type"`
			Name     string          `json:"name"`
			Desc     string          `json:"description"`
			Schema   json.RawMessage `json:"input_schema"`
			Function *struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Parameters  json.RawMessage `json:"parameters"`
			} `json:"function"`
		}
		if err := json.Unmarshal(raw, &spec); err != nil {
			continue
		}
		var origName, desc string
		var params json.RawMessage
		if spec.Function != nil && strings.TrimSpace(spec.Function.Name) != "" {
			origName = strings.TrimSpace(spec.Function.Name)
			desc = spec.Function.Description
			params = spec.Function.Parameters
		} else if strings.TrimSpace(spec.Name) != "" {
			origName = strings.TrimSpace(spec.Name)
			desc = spec.Desc
			params = spec.Schema
		} else {
			continue
		}
		if _, dup := origToMCP[origName]; dup {
			continue
		}
		mcpName := sanitizeMCPToolName(origName, used)
		mcpToOrig[mcpName] = origName
		origToMCP[origName] = mcpName
		defs = append(defs, mcpToolDef{
			Name:        mcpName,
			Description: desc,
			InputSchema: sanitizeMCPInputSchema(params),
		})
	}
	return defs, mcpToOrig, origToMCP
}

const bridgeReadPolicyMCP = "Do not use any built-in Antigravity filesystem, shell, network, or editor tools (such as read_file, write_file, edit_file, run_command, search_web, etc.): they run inside an isolated proxy container with no access to the user's machine and will be denied. For every client action, invoke the corresponding `mcp_c_*` MCP tool directly.\n\n"

// writeMCPToolInstruction tells the model how client tools map onto the native
// `mcp_c_*` MCP tools registered on this ACP session, avoiding both redundant
// schema dumps and fragile text-emulated ```tool_calls JSON blocks.
func writeMCPToolInstruction(b *strings.Builder, bridge *acpMCPBridge, toolChoice any) {
	if bridge == nil || len(bridge.tools) == 0 {
		return
	}
	b.WriteString("[SYSTEM INSTRUCTION: NATIVE CLIENT TOOLS VIA MCP]\n")
	b.WriteString("All client tools are natively registered on the `c` MCP server as `mcp_c_<tool>`:\n")
	pairs := make([]string, 0, len(bridge.tools))
	for _, t := range bridge.tools {
		orig := bridge.mcpToOrig[t.Name]
		if orig == t.Name {
			pairs = append(pairs, mcpToolPrefix+t.Name)
		} else {
			pairs = append(pairs, fmt.Sprintf("%s -> %s%s", orig, mcpToolPrefix, t.Name))
		}
	}
	b.WriteString(strings.Join(pairs, ", "))
	b.WriteString("\n")
	b.WriteString("- ALWAYS call these `mcp_c_*` MCP tools directly when a client tool is needed.\n")
	b.WriteString("- NEVER call built-in Antigravity tools (read_file, write_file, edit_file, run_command, search_web, etc.).\n")
	b.WriteString("- NEVER output ```tool_calls JSON code blocks; use native MCP tool calls instead.\n")
	if forcedName, req := forcedToolChoiceName(toolChoice); req {
		if forcedName != "" {
			mcpName := bridge.origToMCP[forcedName]
			if mcpName == "" {
				mcpName = forcedName
			}
			fmt.Fprintf(b, "- REQUIRED FOR THIS TURN: You MUST call the `%s%s` tool.\n", mcpToolPrefix, mcpName)
		} else {
			b.WriteString("- REQUIRED FOR THIS TURN: You MUST call at least one `mcp_c_*` tool.\n")
		}
	}
	b.WriteByte('\n')
}

// buildMCPToolReply converts OpenAI follow-up tool result messages (and any trailing
// user notes/reminders) into native MCP tools/call content blocks, preserving images.
func buildMCPToolReply(messages []chatMessage, targetCallID string) mcpToolReply {
	var content []map[string]any
	appendMsg := func(msg chatMessage, prefix string) {
		blocks := mcpContentBlocksFromRaw(msg.Content, prefix)
		content = append(content, blocks...)
	}

	matchedTarget := false
	if targetCallID != "" {
		for _, msg := range messages {
			if canonRole(msg.Role) == "tool" && msg.ToolCallID == targetCallID {
				appendMsg(msg, "")
				matchedTarget = true
			}
		}
	}
	for _, msg := range messages {
		role := canonRole(msg.Role)
		if role == "tool" {
			if matchedTarget && msg.ToolCallID == targetCallID {
				continue
			}
			prefix := ""
			if matchedTarget && msg.ToolCallID != "" {
				prefix = fmt.Sprintf("[tool_result tool_call_id=%s]\n", msg.ToolCallID)
			}
			appendMsg(msg, prefix)
		} else {
			appendMsg(msg, fmt.Sprintf("[%s message]\n", role))
		}
	}
	if len(content) == 0 {
		content = []map[string]any{{"type": "text", "text": ""}}
	}
	return mcpToolReply{Content: content}
}

func mcpContentBlocksFromRaw(raw json.RawMessage, prefix string) []map[string]any {
	if len(raw) == 0 || string(raw) == "null" {
		if prefix != "" {
			return []map[string]any{{"type": "text", "text": strings.TrimSpace(prefix)}}
		}
		return nil
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return []map[string]any{{"type": "text", "text": prefix + s}}
	}
	var arr []map[string]any
	if json.Unmarshal(raw, &arr) != nil {
		return []map[string]any{{"type": "text", "text": prefix + string(raw)}}
	}
	var out []map[string]any
	if prefix != "" {
		out = append(out, map[string]any{"type": "text", "text": strings.TrimSpace(prefix)})
	}
	for _, block := range arr {
		kind, _ := block["type"].(string)
		switch kind {
		case "text", "input_text", "output_text", "":
			if text, ok := block["text"].(string); ok {
				out = append(out, map[string]any{"type": "text", "text": text})
			}
		case "image_url", "input_image", "image":
			imgURL := ""
			if imgMap, ok := block["image_url"].(map[string]any); ok {
				imgURL, _ = imgMap["url"].(string)
			} else if srcMap, ok := block["source"].(map[string]any); ok {
				if b64Data, ok := srcMap["data"].(string); ok {
					mediaType, _ := srcMap["media_type"].(string)
					if mediaType == "" {
						mediaType = "image/png"
					}
					imgURL = fmt.Sprintf("data:%s;base64,%s", mediaType, b64Data)
				}
			} else if strURL, ok := block["url"].(string); ok {
				imgURL = strURL
			}
			if imgURL != "" {
				if imgBlock, err := acpImageBlock(imgURL); err == nil {
					out = append(out, map[string]any{
						"type":     "image",
						"data":     imgBlock["data"],
						"mimeType": imgBlock["mimeType"],
					})
					continue
				}
			}
			out = append(out, map[string]any{"type": "text", "text": "[Attached image]"})
		default:
			if text, ok := block["text"].(string); ok && text != "" {
				out = append(out, map[string]any{"type": "text", "text": text})
			} else if encoded, err := json.Marshal(block); err == nil {
				out = append(out, map[string]any{"type": "text", "text": string(encoded)})
			}
		}
	}
	return out
}

// isACPNewSessionMCPError detects if an older agy build rejected mcpServers in session/new.
func isACPNewSessionMCPError(err error) bool {
	if err == nil {
		return false
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "mcp") || strings.Contains(lower, "invalid params") || strings.Contains(lower, "-32602")
}
