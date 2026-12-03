package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Resident `agy acp` mode: one long-lived agy process per account home serves requests
// through ACP sessions so sign-in, config fetches, and process startup are paid once.

const (
	acpInitTimeout      = 30 * time.Second
	acpSessionTimeout   = 60 * time.Second
	acpCloseTimeout     = 5 * time.Second
	acpWriteTimeout     = 10 * time.Second
	acpModelCacheTTL    = 10 * time.Minute
	acpStderrTailBytes  = 4096
	acpCancelGrace      = 3 * time.Second
	acpPermissionCancel = "cancelled"
)

type acpRPCError struct {
	Code    int             `json:"code"`
	Message string          `json:"message"`
	Data    json.RawMessage `json:"data,omitempty"`
}

func (e *acpRPCError) Error() string { return fmt.Sprintf("agy acp error %d: %s", e.Code, e.Message) }

type acpMessage struct {
	ID     json.RawMessage `json:"id,omitempty"`
	Method string          `json:"method,omitempty"`
	Params json.RawMessage `json:"params,omitempty"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  *acpRPCError    `json:"error,omitempty"`
}

type acpReply struct {
	result json.RawMessage
	err    error
}

type acpUpdate struct {
	Kind    string
	Text    string
	Content json.RawMessage
	Used    int
	Size    int
}

type acpWriteReq struct {
	data []byte
	done chan error
}

// acpSink queues one session's updates without blocking the shared reader.
type acpSink struct {
	mu     sync.Mutex
	items  []acpUpdate
	notify chan struct{}
}

func newACPSink() *acpSink { return &acpSink{notify: make(chan struct{}, 1)} }

func (s *acpSink) push(u acpUpdate) {
	s.mu.Lock()
	s.items = append(s.items, u)
	s.mu.Unlock()
	select {
	case s.notify <- struct{}{}:
	default:
	}
}

func (s *acpSink) drain() []acpUpdate {
	s.mu.Lock()
	items := s.items
	s.items = nil
	s.mu.Unlock()
	return items
}

type acpModelOption struct {
	ID   string
	Name string
}

type acpModelSet struct {
	Bases    []acpModelOption // configOptions "model" values, e.g. gemini-4-hydrogen
	Variants []acpModelOption // models.availableModels, e.g. gemini-4-hydrogen-high
	Fetched  time.Time
}

func (m acpModelSet) has(id string) bool {
	for _, o := range m.Bases {
		if o.ID == id {
			return true
		}
	}
	for _, o := range m.Variants {
		if o.ID == id {
			return true
		}
	}
	return false
}

type acpClient struct {
	key     string
	home    string
	busy    atomic.Int64
	cmd     *exec.Cmd
	in      io.WriteCloser
	writeCh chan acpWriteReq
	next    atomic.Int64

	mu          sync.Mutex
	pending     map[int64]chan acpReply
	sessions    map[string]*acpSink
	mcpSessions map[string]bool
	models      acpModelSet

	skipPermissions bool
	dead            chan struct{}
	deadOnce        sync.Once
	deadErr         error
	stderr          *tailBuffer
}

type tailBuffer struct {
	mu  sync.Mutex
	buf []byte
	max int
}

func (t *tailBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > t.max {
		t.buf = t.buf[len(t.buf)-t.max:]
	}
	t.mu.Unlock()
	return len(p), nil
}

func (t *tailBuffer) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return string(t.buf)
}

type acpStart struct {
	home   string
	done   chan struct{}
	client *acpClient
	err    error
}

var acpPool = struct {
	sync.Mutex
	generation uint64
	retired    bool
	clients    map[string]*acpClient
	starting   map[string]*acpStart
	temps      map[*acpClient]struct{}
}{clients: map[string]*acpClient{}, starting: map[string]*acpStart{}, temps: map[*acpClient]struct{}{}}

func untrackTempACP(c *acpClient) {
	if c == nil {
		return
	}
	acpPool.Lock()
	delete(acpPool.temps, c)
	acpPool.Unlock()
}

var acpQuiesceState = struct {
	sync.Mutex
	draining bool
	inFlight int64
}{}

func beginACPWork() error {
	acpQuiesceState.Lock()
	defer acpQuiesceState.Unlock()
	if acpQuiesceState.draining {
		return pRetryableError("plugin_quiescing", "cliproxy-antigravity plugin is shutting down", http.StatusServiceUnavailable)
	}
	acpQuiesceState.inFlight++
	return nil
}

func endACPWork() {
	acpQuiesceState.Lock()
	if acpQuiesceState.inFlight > 0 {
		acpQuiesceState.inFlight--
	}
	acpQuiesceState.Unlock()
}

func resetACPQuiesceForTest() {
	acpQuiesceState.Lock()
	acpQuiesceState.draining = false
	acpQuiesceState.inFlight = 0
	acpQuiesceState.Unlock()
	acpPool.Lock()
	acpPool.retired = false
	acpPool.temps = map[*acpClient]struct{}{}
	acpPool.Unlock()
}

func acpArgs(cfg pluginConfig) []string {
	args := []string{"acp"}
	if cfg.DangerouslySkipPermissions {
		args = append(args, "--dangerously-skip-permissions")
	}
	if cfg.Sandbox {
		args = append(args, "--sandbox")
	}
	return args
}

func acpPoolKey(cfg pluginConfig) string {
	return strings.Join(append([]string{resolveBinaryPath(cfg.BinaryPath), cfg.AccountHome, cfg.Workdir}, acpArgs(cfg)...), "\x00")
}

// resolveSessionWorkdir ensures ACP session/new always receives an absolute cwd.
func resolveSessionWorkdir(workdir string) string {
	if trimmed := strings.TrimSpace(workdir); trimmed != "" {
		if abs, err := filepath.Abs(trimmed); err == nil {
			return abs
		}
		return trimmed
	}
	if wd, err := os.Getwd(); err == nil && wd != "" {
		return wd
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return home
	}
	return string(filepath.Separator)
}

// acquireACP returns the live resident client for cfg's account, starting one when needed.
func acquireACP(cfg pluginConfig) (*acpClient, error) {
	key := acpPoolKey(cfg)
	acpPool.Lock()
	if acpPool.retired {
		acpPool.Unlock()
		return nil, pRetryableError("plugin_quiescing", "cliproxy-antigravity plugin is shutting down", http.StatusServiceUnavailable)
	}
	if c := acpPool.clients[key]; c != nil && c.alive() {
		acpPool.Unlock()
		return c, nil
	}
	if pending := acpPool.starting[key]; pending != nil {
		acpPool.Unlock()
		<-pending.done
		return pending.client, pending.err
	}
	gen := acpPool.generation
	pending := &acpStart{home: cfg.AccountHome, done: make(chan struct{})}
	acpPool.starting[key] = pending
	acpPool.Unlock()

	client, err := startACP(cfg, key, false)

	acpPool.Lock()
	delete(acpPool.temps, client)
	stillValid := !acpPool.retired && acpPool.generation == gen && acpPool.starting[key] == pending
	if acpPool.starting[key] == pending {
		delete(acpPool.starting, key)
	}
	if err == nil && !stillValid {
		err = pRetryableError("agy_acp_invalidated", "agy acp pool was invalidated during startup", http.StatusServiceUnavailable)
		if client != nil {
			go client.shutdown(err)
			client = nil
		}
	}
	if err == nil && stillValid {
		acpPool.clients[key] = client
	}
	pending.client, pending.err = client, err
	acpPool.Unlock()
	close(pending.done)
	return pending.client, pending.err
}

// retireACPExcept closes the residents of homes outside keep once their turns finish.
func retireACPExcept(keep map[string]bool) {
	var retired []*acpClient
	acpPool.Lock()
	for key, pending := range acpPool.starting {
		if !keep[pending.home] {
			delete(acpPool.starting, key)
		}
	}
	for key, c := range acpPool.clients {
		if !keep[c.home] {
			delete(acpPool.clients, key)
			retired = append(retired, c)
		}
	}
	acpPool.Unlock()
	for _, c := range retired {
		c := c
		safeGo("retireACP", func() {
			for c.busy.Load() > 0 {
				time.Sleep(time.Second)
			}
			c.shutdown(errors.New("agy acp account disabled"))
		})
	}
}

// livePooledACP returns the running resident for cfg's account, or nil when there is none.
func livePooledACP(cfg pluginConfig) *acpClient {
	acpPool.Lock()
	defer acpPool.Unlock()
	if acpPool.retired {
		return nil
	}
	if c := acpPool.clients[acpPoolKey(cfg)]; c != nil && c.alive() {
		return c
	}
	return nil
}

// detachACPGeneration increments the pool generation and returns residents from the
// previous generation so config reloads never kill residents created for the new config.
func detachACPGeneration() []*acpClient {
	acpPool.Lock()
	acpPool.generation++
	clients := acpPool.clients
	acpPool.clients = map[string]*acpClient{}
	acpPool.starting = map[string]*acpStart{}
	acpPool.Unlock()
	dropAllConvs()
	out := make([]*acpClient, 0, len(clients))
	for _, c := range clients {
		out = append(out, c)
	}
	return out
}

func closeDetachedACP(clients []*acpClient) {
	for _, c := range clients {
		c.shutdown(errors.New("agy acp pool closed"))
	}
}

func closeAllACP() {
	closeDetachedACP(detachACPGeneration())
}

func retireAllACP() {
	acpQuiesceState.Lock()
	acpQuiesceState.draining = true
	acpQuiesceState.Unlock()

	acpPool.Lock()
	acpPool.retired = true
	acpPool.generation++
	clients := acpPool.clients
	temps := acpPool.temps
	acpPool.clients = map[string]*acpClient{}
	acpPool.starting = map[string]*acpStart{}
	acpPool.temps = map[*acpClient]struct{}{}
	acpPool.Unlock()
	dropAllConvs()
	for _, c := range clients {
		c.shutdown(errors.New("agy acp pool retired"))
	}
	for c := range temps {
		c.shutdown(errors.New("agy acp pool retired"))
	}
	shutdownMCPServer()
}

func startACP(cfg pluginConfig, key string, temporary bool) (*acpClient, error) {
	if err := validateBinaryPath(cfg.BinaryPath); err != nil {
		return nil, pError("invalid_binary", err.Error(), http.StatusBadRequest)
	}
	binPath := resolveBinaryPath(cfg.BinaryPath)
	cmd := exec.Command(binPath, acpArgs(cfg)...)
	if cfg.Workdir != "" {
		cmd.Dir = cfg.Workdir
	}
	applyAccountEnv(cmd, cfg)
	configureSysProcAttr(cmd)
	// The resident process outlives any request context; Cancel is only valid with CommandContext,
	// and shutdown kills the process group itself.
	cmd.Cancel = nil
	stderr := &tailBuffer{max: acpStderrTailBytes}
	cmd.Stderr = stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, classifyAgyError(err, "")
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, classifyAgyError(err, "")
	}
	if err := cmd.Start(); err != nil {
		return nil, classifyAgyError(err, stderr.String())
	}
	c := &acpClient{
		key:             key,
		home:            cfg.AccountHome,
		cmd:             cmd,
		in:              in,
		writeCh:         make(chan acpWriteReq, 16),
		pending:         map[int64]chan acpReply{},
		sessions:        map[string]*acpSink{},
		mcpSessions:     map[string]bool{},
		skipPermissions: cfg.DangerouslySkipPermissions,
		dead:            make(chan struct{}),
		stderr:          stderr,
	}
	go c.writeLoop()
	go c.readLoop(out)

	acpPool.Lock()
	if acpPool.retired {
		acpPool.Unlock()
		err := pRetryableError("plugin_quiescing", "cliproxy-antigravity plugin is shutting down", http.StatusServiceUnavailable)
		c.shutdown(err)
		return nil, err
	}
	// Track both temporary discovery processes and in-flight pool startups so shutdown stops them immediately.
	acpPool.temps[c] = struct{}{}
	acpPool.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), acpInitTimeout)
	defer cancel()
	_, err = c.call(ctx, "initialize", map[string]any{
		"protocolVersion":    1,
		"clientCapabilities": map[string]any{},
		"clientInfo":         map[string]any{"name": pluginID, "version": pluginVersion},
	})
	if err != nil {
		untrackTempACP(c)
		c.shutdown(err)
		return nil, c.wrapErr(err)
	}
	_ = temporary
	return c, nil
}

func (c *acpClient) alive() bool {
	select {
	case <-c.dead:
		return false
	default:
		return true
	}
}

func (c *acpClient) shutdown(reason error) {
	c.markDead(reason)
	_ = c.in.Close()
	killProcessTree(c.cmd)
}

func (c *acpClient) markDead(reason error) {
	c.deadOnce.Do(func() {
		if reason == nil {
			reason = errors.New("agy acp exited")
		}
		c.deadErr = reason
		close(c.dead)
		c.mu.Lock()
		for id, ch := range c.pending {
			ch <- acpReply{err: reason}
			delete(c.pending, id)
		}
		for _, sink := range c.sessions {
			sink.push(acpUpdate{Kind: "__dead"})
		}
		c.mu.Unlock()
	})
}

func (c *acpClient) writeLoop() {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("cliproxy-antigravity: acp writer panic: %v", r)
		}
	}()
	for {
		select {
		case <-c.dead:
			return
		case req := <-c.writeCh:
			_, err := c.in.Write(req.data)
			req.done <- err
		}
	}
}

func (c *acpClient) readLoop(out io.Reader) {
	defer func() {
		if r := recover(); r != nil {
			log.Printf("cliproxy-antigravity: acp reader panic: %v", r)
		}
		c.markDead(errors.New("agy acp exited"))
		// agy spawns a language-server child in its process group; reap the whole group.
		killProcessTree(c.cmd)
		_ = c.cmd.Wait()
	}()
	scan := bufio.NewScanner(out)
	scan.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for scan.Scan() {
		line := bytes.TrimSpace(scan.Bytes())
		if len(line) == 0 {
			continue
		}
		var msg acpMessage
		if json.Unmarshal(line, &msg) != nil {
			continue
		}
		c.dispatch(msg)
	}
	if err := scan.Err(); err != nil {
		c.markDead(fmt.Errorf("reading agy acp output: %w", err))
	}
}

func (c *acpClient) dispatch(msg acpMessage) {
	hasID := len(msg.ID) > 0 && string(msg.ID) != "null"
	switch {
	case msg.Method != "" && hasID:
		c.answerAgentRequest(msg)
	case msg.Method == "session/update":
		var p struct {
			SessionID string `json:"sessionId"`
			Update    struct {
				Kind    string          `json:"sessionUpdate"`
				Content json.RawMessage `json:"content"`
				Used    int             `json:"used"`
				Size    int             `json:"size"`
			} `json:"update"`
		}
		if json.Unmarshal(msg.Params, &p) != nil {
			return
		}
		c.mu.Lock()
		sink := c.sessions[p.SessionID]
		c.mu.Unlock()
		if sink == nil {
			return
		}
		u := acpUpdate{Kind: p.Update.Kind, Content: p.Update.Content, Used: p.Update.Used, Size: p.Update.Size}
		var block struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(p.Update.Content, &block) == nil && block.Type == "text" {
			u.Text = block.Text
		}
		sink.push(u)
	case msg.Method == "" && hasID:
		var id int64
		if json.Unmarshal(msg.ID, &id) != nil {
			return
		}
		c.mu.Lock()
		ch := c.pending[id]
		delete(c.pending, id)
		c.mu.Unlock()
		if ch == nil {
			return
		}
		if msg.Error != nil {
			ch <- acpReply{err: msg.Error}
			return
		}
		ch <- acpReply{result: msg.Result}
	}
}

// answerAgentRequest refuses every agent->client request except permission prompts for
// this plugin's own loopback MCP bridge tools (or all tools when dangerously_skip_permissions
// is explicitly enabled). Built-in agy tools stay denied so agy cannot touch the host.
func (c *acpClient) answerAgentRequest(msg acpMessage) {
	if msg.Method == "session/request_permission" {
		outcome := map[string]any{"outcome": acpPermissionCancel}
		if c.skipPermissions || c.isMCPBridgePermission(msg.Params) {
			if id := firstAllowOption(msg.Params); id != "" {
				outcome = map[string]any{"outcome": "selected", "optionId": id}
			}
		}
		_ = c.writeWithTimeout(context.Background(), map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{"outcome": outcome}}, acpCancelGrace)
		return
	}
	_ = c.writeWithTimeout(context.Background(), map[string]any{"jsonrpc": "2.0", "id": msg.ID, "error": map[string]any{"code": -32601, "message": "not supported by cliproxy-antigravity"}}, acpCancelGrace)
}

func (c *acpClient) markMCPSession(sessionID string) {
	if sessionID == "" {
		return
	}
	c.mu.Lock()
	if c.mcpSessions == nil {
		c.mcpSessions = map[string]bool{}
	}
	c.mcpSessions[sessionID] = true
	c.mu.Unlock()
}

func (c *acpClient) hasMCPSession(sessionID string) bool {
	c.mu.Lock()
	ok := c.mcpSessions[sessionID]
	c.mu.Unlock()
	return ok
}

func (c *acpClient) isMCPBridgePermission(params json.RawMessage) bool {
	var p struct {
		SessionID string `json:"sessionId"`
		ToolCall  struct {
			Name string `json:"name"`
		} `json:"toolCall"`
	}
	if json.Unmarshal(params, &p) != nil {
		return false
	}
	if !strings.HasPrefix(p.ToolCall.Name, mcpToolPrefix) {
		return false
	}
	return c.hasMCPSession(p.SessionID)
}

func firstAllowOption(params json.RawMessage) string {
	var p struct {
		Options []struct {
			OptionID string `json:"optionId"`
			Kind     string `json:"kind"`
		} `json:"options"`
	}
	if json.Unmarshal(params, &p) != nil {
		return ""
	}
	for _, o := range p.Options {
		if strings.HasPrefix(o.Kind, "allow") {
			return o.OptionID
		}
	}
	return ""
}

func (c *acpClient) write(v any) error {
	return c.writeWithTimeout(context.Background(), v, acpWriteTimeout)
}

func (c *acpClient) writeWithTimeout(ctx context.Context, v any, timeout time.Duration) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	if c.writeCh == nil {
		// Direct writer fallback for unit tests constructing lightweight acpClient stubs.
		if _, err = c.in.Write(raw); err != nil {
			c.shutdown(fmt.Errorf("writing to agy acp: %w", err))
			return err
		}
		return nil
	}
	req := acpWriteReq{data: raw, done: make(chan error, 1)}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case c.writeCh <- req:
	case <-c.dead:
		return c.deadErr
	case <-ctx.Done():
		// Not queued yet, so the resident connection framing is still intact.
		return ctx.Err()
	case <-timer.C:
		err := errors.New("writing to agy acp timed out")
		c.shutdown(err)
		return err
	}

	select {
	case err := <-req.done:
		if err != nil {
			c.shutdown(fmt.Errorf("writing to agy acp: %w", err))
		}
		return err
	case <-c.dead:
		return c.deadErr
	case <-ctx.Done():
		// A partially written JSON-RPC line corrupts framing, so retire the resident.
		c.shutdown(ctx.Err())
		return ctx.Err()
	case <-timer.C:
		err := errors.New("writing to agy acp timed out")
		c.shutdown(err)
		return err
	}
}

func (c *acpClient) notify(method string, params any) {
	_ = c.writeWithTimeout(context.Background(), map[string]any{"jsonrpc": "2.0", "method": method, "params": params}, acpCancelGrace)
}

func (c *acpClient) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := c.next.Add(1)
	ch := make(chan acpReply, 1)
	c.mu.Lock()
	if !c.alive() {
		c.mu.Unlock()
		return nil, c.deadErr
	}
	c.pending[id] = ch
	c.mu.Unlock()
	if err := c.writeWithTimeout(ctx, map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params}, acpWriteTimeout); err != nil {
		c.forget(id)
		return nil, err
	}
	select {
	case r := <-ch:
		return r.result, r.err
	case <-ctx.Done():
		c.forget(id)
		return nil, ctx.Err()
	}
}

func (c *acpClient) forget(id int64) {
	c.mu.Lock()
	delete(c.pending, id)
	c.mu.Unlock()
}

func (c *acpClient) register(sessionID string) *acpSink {
	sink := newACPSink()
	c.mu.Lock()
	c.sessions[sessionID] = sink
	c.mu.Unlock()
	return sink
}

func (c *acpClient) unregister(sessionID string) {
	c.mu.Lock()
	delete(c.sessions, sessionID)
	c.mu.Unlock()
}

func (c *acpClient) wrapErr(err error) error {
	if err == nil {
		return nil
	}
	var pe *pluginError
	if errors.As(err, &pe) {
		return err
	}
	var rpcErr *acpRPCError
	if errors.As(err, &rpcErr) {
		return classifyAgyError(errors.New(rpcErr.Message), "")
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return classifyAgyError(err, "")
	}
	return classifyAgyError(err, c.stderr.String())
}

func isACPModelRejection(err *acpRPCError) bool {
	if err == nil {
		return false
	}
	if err.Code == -32602 {
		return true
	}
	lower := strings.ToLower(err.Message)
	return strings.Contains(lower, "model") && (strings.Contains(lower, "not found") ||
		strings.Contains(lower, "unknown") ||
		strings.Contains(lower, "not available") ||
		strings.Contains(lower, "unavailable") ||
		strings.Contains(lower, "unsupported") ||
		strings.Contains(lower, "invalid"))
}

type acpSessionInfo struct {
	SessionID     string `json:"sessionId"`
	ConfigOptions []struct {
		ID       string `json:"id"`
		Category string `json:"category"`
		Options  []struct {
			Value string `json:"value"`
			Name  string `json:"name"`
		} `json:"options"`
	} `json:"configOptions"`
	Models struct {
		AvailableModels []struct {
			ModelID string `json:"modelId"`
			Name    string `json:"name"`
		} `json:"availableModels"`
	} `json:"models"`
}

func (s acpSessionInfo) modelSet() acpModelSet {
	set := acpModelSet{Fetched: time.Now()}
	for _, o := range s.ConfigOptions {
		if o.Category != "model" && o.ID != "model" {
			continue
		}
		for _, v := range o.Options {
			if v.Value != "" {
				set.Bases = append(set.Bases, acpModelOption{ID: v.Value, Name: v.Name})
			}
		}
	}
	for _, m := range s.Models.AvailableModels {
		if m.ModelID != "" {
			set.Variants = append(set.Variants, acpModelOption{ID: m.ModelID, Name: m.Name})
		}
	}
	return set
}

func (c *acpClient) newSession(ctx context.Context, cwd string) (acpSessionInfo, error) {
	return c.newSessionWithMCP(ctx, cwd, nil)
}

func (c *acpClient) newSessionWithMCP(ctx context.Context, cwd string, mcpServers []any) (acpSessionInfo, error) {
	var info acpSessionInfo
	sctx, cancel := context.WithTimeout(ctx, acpSessionTimeout)
	defer cancel()
	if mcpServers == nil {
		mcpServers = []any{}
	}
	raw, err := c.call(sctx, "session/new", map[string]any{"cwd": cwd, "mcpServers": mcpServers})
	if err != nil {
		return info, err
	}
	if err := json.Unmarshal(raw, &info); err != nil || info.SessionID == "" {
		return info, pError("invalid_upstream_response", "agy acp returned no session ID", http.StatusBadGateway)
	}
	if len(mcpServers) > 0 {
		c.markMCPSession(info.SessionID)
	}
	if set := info.modelSet(); len(set.Bases)+len(set.Variants) > 0 {
		c.mu.Lock()
		c.models = set
		c.mu.Unlock()
	}
	return info, nil
}

func (c *acpClient) closeSession(sessionID string) {
	c.unregister(sessionID)
	c.mu.Lock()
	delete(c.mcpSessions, sessionID)
	c.mu.Unlock()
	if !c.alive() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), acpCloseTimeout)
	defer cancel()
	_, _ = c.call(ctx, "session/close", map[string]any{"sessionId": sessionID})
}

// listModels returns the account's ACP model set, opening a throwaway session when the cache is stale.
func (c *acpClient) listModels(ctx context.Context, cwd string) (acpModelSet, error) {
	c.mu.Lock()
	cached := c.models
	c.mu.Unlock()
	if len(cached.Bases)+len(cached.Variants) > 0 && time.Since(cached.Fetched) < acpModelCacheTTL {
		return cached, nil
	}
	info, err := c.newSession(ctx, cwd)
	if err != nil {
		return acpModelSet{}, err
	}
	c.closeSession(info.SessionID)
	return info.modelSet(), nil
}

// acpModelChoice maps the plugin's model and effort to an ACP model ID, preferring the effort
// variant (e.g. gemini-4-hydrogen-xhigh) and falling back to the bare model.
func acpModelChoice(opts agyOptions, models acpModelSet) string {
	native := strings.TrimSpace(opts.NativeModel)
	if native == "" {
		return ""
	}
	effort := strings.TrimSpace(opts.ReasoningEffort)
	if effort != "" && extractEffortSuffix(native) == "" {
		candidates := []string{native + "-" + effort}
		switch effort {
		case "max":
			candidates = append(candidates, native+"-xhigh", native+"-x-high", native+"-extra-high", native+"-high")
		case "xhigh":
			candidates = append(candidates, native+"-x-high", native+"-extra-high", native+"-high")
		case "medium":
			candidates = append(candidates, native+"-med")
		}
		for _, candidate := range candidates {
			if models.has(candidate) {
				return candidate
			}
		}
	}
	return native
}

type acpPromptBlock = map[string]any

func acpUsageToAgy(raw json.RawMessage) agyUsage {
	var u struct {
		InputTokens      int `json:"inputTokens"`
		OutputTokens     int `json:"outputTokens"`
		CachedReadTokens int `json:"cachedReadTokens"`
		ThoughtTokens    int `json:"thoughtTokens"`
		TotalTokens      int `json:"totalTokens"`
	}
	_ = json.Unmarshal(raw, &u)
	// ACP inputTokens excludes cache reads; OpenAI prompt_tokens counts them (cached_tokens is a subset).
	input := u.InputTokens + u.CachedReadTokens
	return agyUsage{
		InputTokens:     input,
		OutputTokens:    u.OutputTokens,
		ThinkingTokens:  u.ThoughtTokens,
		CacheReadTokens: u.CachedReadTokens,
		TotalTokens:     input + u.OutputTokens,
	}
}

var errACPClientGone = errors.New("client stream closed")

func drainACP(limit time.Duration) {
	acpQuiesceState.Lock()
	acpQuiesceState.draining = true
	acpQuiesceState.Unlock()

	safeGo("drainACP", func() {
		deadline := time.Now().Add(limit)
		for time.Now().Before(deadline) {
			acpQuiesceState.Lock()
			inFlight := acpQuiesceState.inFlight
			acpQuiesceState.Unlock()
			if inFlight <= 0 {
				break
			}
			time.Sleep(time.Second)
		}
		retireAllACP()
	})
}

// acpTurn tracks an in-flight `session/prompt` RPC so native MCP tool calls can
// suspend mid-turn, return tool_calls to the client, and resume seamlessly when the
// client sends back tool_result without losing Antigravity's native prompt cache.
type acpTurn struct {
	client         *acpClient
	sessionID      string
	sink           *acpSink
	bridge         *acpMCPBridge
	done           chan acpPromptOutcome
	cancel         context.CancelFunc
	pendingCall    *mcpPendingCall
	lastUsedTokens int
	toolSteps      int
	aborted        atomic.Bool
}

func startACPTurn(c *acpClient, sessionID string, bridge *acpMCPBridge, blocks []acpPromptBlock, timeout time.Duration) *acpTurn {
	sink := c.register(sessionID)
	turnCtx, turnCancel := context.WithTimeout(context.Background(), timeout)
	done := make(chan acpPromptOutcome, 1)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				done <- acpPromptOutcome{err: fmt.Errorf("acp prompt panic: %v", r)}
			}
		}()
		raw, err := c.call(turnCtx, "session/prompt", map[string]any{"sessionId": sessionID, "prompt": blocks})
		done <- acpPromptOutcome{raw: raw, err: err}
	}()
	return &acpTurn{
		client:    c,
		sessionID: sessionID,
		sink:      sink,
		bridge:    bridge,
		done:      done,
		cancel:    turnCancel,
	}
}

func (t *acpTurn) abort() {
	if t == nil {
		return
	}
	if !t.aborted.Swap(true) {
		if t.cancel != nil {
			t.cancel()
		}
		if t.bridge != nil {
			t.bridge.close()
		}
		if t.client != nil && t.sessionID != "" {
			t.client.notify("session/cancel", map[string]any{"sessionId": t.sessionID})
			t.client.unregister(t.sessionID)
		}
	}
}

func (t *acpTurn) drive(reqCtx context.Context, onDelta, onThought func(string) error) (agyResult, bool, error, bool) {
	var text strings.Builder
	var thought strings.Builder
	handle := func(items []acpUpdate) error {
		for _, u := range items {
			switch u.Kind {
			case "usage_update":
				if u.Used > 0 {
					t.lastUsedTokens = u.Used
				}
			case "agent_thought_chunk":
				if u.Text == "" {
					continue
				}
				thought.WriteString(u.Text)
				if onThought != nil {
					if err := onThought(u.Text); err != nil {
						return err
					}
				}
			case "agent_message_chunk":
				if u.Text == "" {
					continue
				}
				text.WriteString(u.Text)
				if err := onDelta(u.Text); err != nil {
					return err
				}
			}
		}
		return nil
	}

	callCh := bridgeCallCh(t.bridge)
	for {
		select {
		case <-t.sink.notify:
			if err := handle(t.sink.drain()); err != nil {
				t.abort()
				waitPrompt(t.done)
				return agyResult{}, false, errACPClientGone, false
			}
		case pending, ok := <-callCh:
			if !ok {
				callCh = nil
				continue
			}
			if err := handle(t.sink.drain()); err != nil {
				t.abort()
				waitPrompt(t.done)
				return agyResult{}, false, errACPClientGone, false
			}
			t.pendingCall = pending
			t.toolSteps++
			outEst := estimateTokens(text.String() + pending.call.Function.Arguments)
			thinkEst := estimateTokens(thought.String())
			usage := agyUsage{
				InputTokens:    t.lastUsedTokens,
				OutputTokens:   outEst + thinkEst,
				ThinkingTokens: thinkEst,
				TotalTokens:    t.lastUsedTokens + outEst + thinkEst,
			}
			return agyResult{
				ConversationID:  t.sessionID,
				Status:          "SUCCESS",
				Response:        text.String(),
				Thinking:        thought.String(),
				Usage:           usage,
				NativeToolCalls: []openAIToolCall{pending.call},
			}, true, nil, false
		case out := <-t.done:
			if err := handle(t.sink.drain()); err != nil {
				t.client.unregister(t.sessionID)
				if t.cancel != nil {
					t.cancel()
				}
				return agyResult{}, false, errACPClientGone, false
			}
			t.client.unregister(t.sessionID)
			if t.cancel != nil {
				t.cancel()
			}
			if out.err != nil {
				if reqCtx.Err() != nil {
					return agyResult{}, false, classifyAgyError(context.DeadlineExceeded, ""), false
				}
				return agyResult{}, false, t.client.wrapErr(out.err), !t.client.alive()
			}
			var res struct {
				StopReason string          `json:"stopReason"`
				Usage      json.RawMessage `json:"usage"`
			}
			_ = json.Unmarshal(out.raw, &res)
			if res.StopReason == "cancelled" {
				return agyResult{}, false, pRetryableError("agy_cancelled", "Antigravity turn was cancelled", http.StatusBadGateway), false
			}
			if res.StopReason == "refusal" {
				return agyResult{}, false, pError("agy_refusal", "Antigravity refused the request", http.StatusBadRequest), false
			}
			usage := acpUsageToAgy(res.Usage)
			// agy's session/prompt result.usage sums tokens across every internal tool-loop
			// step in that turn (e.g. 96 steps x 100k = 9.6M). Clients like Claude Code /
			// T3 Code interpret prompt_tokens of the latest response as the current context
			// window occupancy, so prefer usage_update.used whenever multi-step accumulation
			// occurred (or when final inputTokens is missing).
			if t.lastUsedTokens > 0 && (t.toolSteps > 0 || usage.InputTokens == 0 || usage.InputTokens > t.lastUsedTokens*2) {
				rawInput := usage.InputTokens
				usage.InputTokens = t.lastUsedTokens
				if rawInput > 0 && usage.CacheReadTokens > 0 {
					scaledCache := int(int64(usage.CacheReadTokens) * int64(t.lastUsedTokens) / int64(rawInput))
					if scaledCache > usage.InputTokens {
						scaledCache = usage.InputTokens
					}
					usage.CacheReadTokens = scaledCache
				} else if usage.CacheReadTokens > usage.InputTokens {
					usage.CacheReadTokens = usage.InputTokens
				}
				if t.toolSteps > 0 {
					outEst := estimateTokens(text.String())
					thinkEst := estimateTokens(thought.String())
					usage.OutputTokens = outEst + thinkEst
					usage.ThinkingTokens = thinkEst
				}
				usage.TotalTokens = usage.InputTokens + usage.OutputTokens
			}
			return agyResult{
				ConversationID: t.sessionID,
				Status:         "SUCCESS",
				Response:       text.String(),
				Thinking:       thought.String(),
				Usage:          usage,
			}, false, nil, false
		case <-reqCtx.Done():
			t.abort()
			waitPrompt(t.done)
			return agyResult{}, false, classifyAgyError(context.DeadlineExceeded, ""), false
		}
	}
}

func (t *acpTurn) resume(reqCtx context.Context, reply mcpToolReply, onDelta, onThought func(string) error) (agyResult, bool, error, bool) {
	if t == nil {
		return agyResult{}, false, errors.New("no suspended ACP turn to resume"), true
	}
	pending := t.pendingCall
	t.pendingCall = nil
	if pending == nil || !pending.alive() || !t.client.alive() {
		t.abort()
		return agyResult{}, false, errors.New("suspended MCP tool call expired"), true
	}
	pending.replyCh <- reply
	return t.drive(reqCtx, onDelta, onThought)
}

// runACP executes one prompt on the resident agy for cfg's account. onDelta and onThought,
// when set, receive assistant text and reasoning chunks as they stream; returning an error
// cancels the ACP turn.
func runACP(parentCtx context.Context, cfg pluginConfig, opts agyOptions, plan *acpPlan, onDelta, onThought func(string) error, onPromptStart func(), canRetry func() bool) (agyResult, *acpConv, error) {
	if parentCtx == nil {
		parentCtx = context.Background()
	}
	ctx, cancel := context.WithTimeout(parentCtx, commandTimeout(cfg))
	defer cancel()

	emitted := false
	wrappedDelta := func(text string) error {
		emitted = true
		if onDelta == nil {
			return nil
		}
		return onDelta(text)
	}
	var wrappedThought func(string) error
	if onThought != nil {
		wrappedThought = func(text string) error {
			emitted = true
			return onThought(text)
		}
	}

	runFresh := func(allowMCP bool) (agyResult, *acpConv, error, bool) {
		var bridge *acpMCPBridge
		if allowMCP && plan.useNativeMCP {
			var bErr error
			bridge, bErr = newACPMCPBridge(plan.tools)
			if bErr != nil {
				log.Printf("cliproxy-antigravity: loopback MCP bridge unavailable, falling back to text tool mode: %v", bErr)
				bridge = nil
			}
		}
		blocks, bErr := plan.buildFullForBridge(bridge)
		if bErr != nil {
			if bridge != nil {
				bridge.close()
			}
			return agyResult{}, nil, bErr, false
		}
		result, conv, err, retryable := runACPOnce(ctx, cfg, opts, blocks, bridge, wrappedDelta, wrappedThought, onPromptStart, nil)
		if err != nil && bridge != nil && !emitted && (canRetry == nil || canRetry()) && ctx.Err() == nil && isACPNewSessionMCPError(err) {
			log.Printf("cliproxy-antigravity: agy acp rejected mcpServers, falling back to text tool mode: %v", err)
			fallbackBlocks, fbErr := plan.buildFullForBridge(nil)
			if fbErr != nil {
				return agyResult{}, nil, fbErr, false
			}
			return runACPOnce(ctx, cfg, opts, fallbackBlocks, nil, wrappedDelta, wrappedThought, onPromptStart, nil)
		}
		return result, conv, err, retryable
	}

	var (
		result    agyResult
		conv      *acpConv
		err       error
		retryable bool
	)
	switch {
	case plan.reuse != nil && plan.resumeSuspended:
		result, conv, err, retryable = resumeACPOnce(ctx, plan.reuse, plan.mcpReply, wrappedDelta, wrappedThought, onPromptStart)
	case plan.reuse != nil:
		result, conv, err, retryable = runACPOnce(ctx, cfg, opts, plan.follow, nil, wrappedDelta, wrappedThought, onPromptStart, plan.reuse)
	default:
		result, conv, err, retryable = runFresh(true)
	}

	// A reused/suspended session that is gone (agy restarted, session evicted, MCP call timed out)
	// is replayed in full, as is a fresh session whose resident died; both only before any chunk
	// reached the client.
	if err != nil && !emitted && (canRetry == nil || canRetry()) && ctx.Err() == nil && (retryable || (plan.reuse != nil && (plan.resumeSuspended || sessionGone(err)))) {
		result, conv, err, _ = runFresh(true)
	}
	return result, conv, err
}

func sessionGone(err error) bool {
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "session") && (strings.Contains(msg, "not found") || strings.Contains(msg, "unknown") || strings.Contains(msg, "no such"))
}

func resumeACPOnce(ctx context.Context, reuse *acpConv, reply mcpToolReply, onDelta, onThought func(string) error, onPromptStart func()) (agyResult, *acpConv, error, bool) {
	c := reuse.client
	c.busy.Add(1)
	defer c.busy.Add(-1)
	if !c.alive() || reuse.turn == nil {
		reuse.close()
		return agyResult{}, nil, errors.New("resident agy of the suspended session exited"), true
	}
	if onPromptStart != nil {
		onPromptStart()
	}
	result, suspended, err, retryable := reuse.turn.resume(ctx, reply, onDelta, onThought)
	if err != nil {
		reuse.close()
		return result, nil, err, retryable
	}
	if suspended {
		return result, reuse, nil, false
	}
	reuse.turn = nil
	return result, reuse, nil, false
}

// runACPOnce runs one turn on reuse's session, or a fresh one. A successful turn leaves the session
// open for the caller to retain; retryable=true only when the resident died under the request.
func runACPOnce(ctx context.Context, cfg pluginConfig, opts agyOptions, blocks []acpPromptBlock, bridge *acpMCPBridge, onDelta, onThought func(string) error, onPromptStart func(), reuse *acpConv) (agyResult, *acpConv, error, bool) {
	var c *acpClient
	var sessionID string
	var activeBridge *acpMCPBridge
	if reuse != nil {
		c, sessionID, activeBridge = reuse.client, reuse.sessionID, reuse.bridge
		c.busy.Add(1)
		defer c.busy.Add(-1)
		if !c.alive() {
			reuse.close()
			return agyResult{}, nil, errors.New("resident agy of the reused session exited"), true
		}
	} else {
		activeBridge = bridge
		var err error
		if c, err = acquireACP(cfg); err != nil {
			if activeBridge != nil {
				activeBridge.close()
			}
			return agyResult{}, nil, err, false
		}
		c.busy.Add(1)
		defer c.busy.Add(-1)
		var mcpServers []any
		if activeBridge != nil {
			mcpServers = []any{activeBridge.serverEntry()}
		}
		info, err := c.newSessionWithMCP(ctx, resolveSessionWorkdir(cfg.Workdir), mcpServers)
		if err != nil {
			if activeBridge != nil {
				activeBridge.close()
			}
			return agyResult{}, nil, c.wrapErr(err), !c.alive()
		}
		sessionID = info.SessionID
		if model := acpModelChoice(opts, info.modelSet()); model != "" {
			if _, err := c.call(ctx, "session/set_model", map[string]any{"sessionId": sessionID, "modelId": model}); err != nil {
				if activeBridge != nil {
					activeBridge.close()
				}
				c.closeSession(sessionID)
				var rpcErr *acpRPCError
				if errors.As(err, &rpcErr) && isACPModelRejection(rpcErr) {
					return agyResult{}, nil, pError(errorCodeModelNotFound, "Antigravity model not available: "+model+" ("+rpcErr.Message+")", http.StatusNotFound), false
				}
				return agyResult{}, nil, c.wrapErr(err), !c.alive()
			}
		}
	}

	if onPromptStart != nil {
		onPromptStart()
	}
	turn := startACPTurn(c, sessionID, activeBridge, blocks, commandTimeout(cfg))
	result, suspended, err, retryable := turn.drive(ctx, onDelta, onThought)
	if err != nil {
		turn.abort()
		if activeBridge != nil {
			activeBridge.close()
		}
		c.closeSession(sessionID)
		return result, nil, err, retryable
	}
	conv := &acpConv{client: c, sessionID: sessionID, bridge: activeBridge}
	if suspended {
		conv.turn = turn
	}
	return result, conv, nil, false
}

type acpPromptOutcome struct {
	raw json.RawMessage
	err error
}

// waitPrompt lets a cancelled turn settle so the session can be closed cleanly.
func waitPrompt(done <-chan acpPromptOutcome) {
	select {
	case <-done:
	case <-time.After(acpCancelGrace):
	}
}
