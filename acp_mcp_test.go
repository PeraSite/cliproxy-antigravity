package main

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestMCPToolSchemaConversionAndLongNames(t *testing.T) {
	longName := "mcp__very_long_server_identifier__extremely_long_tool_name_that_exceeds_sixty_four_characters"
	tools := []json.RawMessage{
		json.RawMessage(`{"type":"function","function":{"name":"Write","description":"Write file","parameters":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","strict":true,"properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"]}}}`),
		json.RawMessage(`{"type":"function","function":{"name":"NoParams","description":"No params"}}`),
		json.RawMessage(`{"type":"function","function":{"name":"` + longName + `","description":"Long tool","parameters":{"type":"object"}}}`),
		json.RawMessage(`{"name":"AnthropicStyle","description":"Flat schema","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}`),
	}
	defs, mcpToOrig, origToMCP := mcpToolsFromOpenAI(tools)
	if len(defs) != 4 {
		t.Fatalf("got %d tools, want 4", len(defs))
	}
	if defs[0].Name != "Write" {
		t.Fatalf("defs[0].Name = %q, want Write", defs[0].Name)
	}
	if _, hasSchema := defs[0].InputSchema["$schema"]; hasSchema {
		t.Fatalf("$schema should be stripped: %+v", defs[0].InputSchema)
	}
	if _, hasStrict := defs[0].InputSchema["strict"]; hasStrict {
		t.Fatalf("strict should be stripped: %+v", defs[0].InputSchema)
	}
	if defs[1].InputSchema["type"] != "object" {
		t.Fatalf("missing parameters should default to object schema: %+v", defs[1].InputSchema)
	}
	if len(mcpToolPrefix+defs[2].Name) > 64 {
		t.Fatalf("prefixed long tool name %q exceeds 64 chars (%d)", mcpToolPrefix+defs[2].Name, len(mcpToolPrefix+defs[2].Name))
	}
	if mcpToOrig[defs[2].Name] != longName {
		t.Fatalf("reverse mapping lost: got %q, want %q", mcpToOrig[defs[2].Name], longName)
	}
	if origToMCP[longName] != defs[2].Name {
		t.Fatalf("forward mapping lost: got %q, want %q", origToMCP[longName], defs[2].Name)
	}
	if defs[3].Name != "AnthropicStyle" || mcpToOrig["AnthropicStyle"] != "AnthropicStyle" {
		t.Fatalf("flat Anthropic-style schema not parsed: %+v", defs[3])
	}
}

func TestRepairToolCallJSONFallback(t *testing.T) {
	// 1. Unescaped Korean quotes inside a large Write payload (exact failure mode from real Claude Code runs).
	unescapedQuoteResp := "```tool_calls\n[\n  {\n    \"name\": \"Write\",\n    \"arguments\": {\n      \"content\": \"s = new('''케이크 가게 카톡방 들어가 보면 이런 공지가 꼭 떠 있어요. \"필독, 공지 안 읽으면 답장 안 해요.\"\\n그거 보고 무릎을 쳤죠.''')\\n\",\n      \"file_path\": \"/tmp/build_pptx_v2.py\"\n    }\n  }\n]\n```"
	calls, ok := extractToolCalls(unescapedQuoteResp, true)
	if !ok || len(calls) != 1 {
		t.Fatalf("expected unescaped-quote Write call to be recovered, got ok=%v len=%d", ok, len(calls))
	}
	if calls[0].Function.Name != "Write" {
		t.Fatalf("got tool %q, want Write", calls[0].Function.Name)
	}
	var args map[string]string
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatalf("normalized arguments not valid JSON: %v (%s)", err, calls[0].Function.Arguments)
	}
	if !strings.Contains(args["content"], `"필독, 공지 안 읽으면 답장 안 해요."`) {
		t.Fatalf("content mismatch: %q", args["content"])
	}
	if args["file_path"] != "/tmp/build_pptx_v2.py" {
		t.Fatalf("file_path mismatch: %q", args["file_path"])
	}

	// 2. Non-standard \' and \x27 escapes in Bash / Python one-liners.
	badEscapes := "```tool_calls\n[{\"name\":\"Bash\",\"arguments\":{\"command\":\"python3 -c 'print(c.get(\\x27name\\x27))' && echo '\\''public'\\''\"}}]\n```"
	calls, ok = extractToolCalls(badEscapes, true)
	if !ok || len(calls) != 1 || calls[0].Function.Name != "Bash" {
		t.Fatalf("expected \\x27 and \\' escapes to be repaired, got ok=%v calls=%+v", ok, calls)
	}

	// 3. streamingToolFenceCut holds back partial and full ```tool_calls fences after prose.
	if end, hit := streamingToolFenceCut("Working on it...\n```tool", 0); hit || end != len("Working on it...\n") {
		t.Fatalf("partial fence cut = (%d, %v), want (%d, false)", end, hit, len("Working on it...\n"))
	}
	if end, hit := streamingToolFenceCut("Working on it...\n```tool_calls\n[", 0); !hit || end != len("Working on it...\n") {
		t.Fatalf("full fence cut = (%d, %v), want (%d, true)", end, hit, len("Working on it...\n"))
	}
}

// TestFakeMCPAgyHelper acts as a fake `agy acp` process that speaks real HTTP MCP
// to the loopback bridge registered in `session/new`.
func TestFakeMCPAgyHelper(t *testing.T) {
	if os.Getenv("GO_WANT_FAKE_MCP_AGY") != "1" {
		return
	}
	args := os.Args
	// Strip up to "--"
	for i, a := range args {
		if a == "--" {
			args = args[i+1:]
			break
		}
	}
	if len(args) == 0 || args[0] != "acp" {
		if len(args) > 0 && args[0] == "models" {
			fmt.Print("gemini-4-neon\tGemini 4 Neon\n")
			os.Exit(0)
		}
		os.Exit(1)
	}

	scenario := os.Getenv("FAKE_MCP_SCENARIO")
	logFile := os.Getenv("FAKE_MCP_LOG")
	logLine := func(s string) {
		if logFile == "" {
			return
		}
		f, err := os.OpenFile(logFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err == nil {
			_, _ = f.WriteString(s + "\n")
			_ = f.Close()
		}
	}

	stdin := bufio.NewScanner(os.Stdin)
	stdin.Buffer(make([]byte, 64*1024), 4*1024*1024)
	writeOut := func(v any) {
		raw, _ := json.Marshal(v)
		_, _ = os.Stdout.Write(append(raw, '\n'))
	}
	postMCP := func(url string, payload any) (map[string]any, error) {
		raw, _ := json.Marshal(payload)
		resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()
		body, _ := io.ReadAll(resp.Body)
		if len(body) == 0 {
			return nil, nil
		}
		var out map[string]any
		_ = json.Unmarshal(body, &out)
		return out, nil
	}

	mcpURLBySession := map[string]string{}
	sessionSeq := 0
	promptSeq := 0
	permSeq := 0

	requestPermission := func(sid, toolName string) string {
		permSeq++
		pid := fmt.Sprintf("perm-%d", permSeq)
		writeOut(map[string]any{
			"jsonrpc": "2.0",
			"id":      pid,
			"method":  "session/request_permission",
			"params": map[string]any{
				"sessionId": sid,
				"toolCall": map[string]any{
					"name":       toolName,
					"toolCallId": "tc-" + pid,
				},
				"options": []map[string]any{
					{"optionId": "allow-once", "kind": "allow_once", "name": "Allow"},
					{"optionId": "reject-once", "kind": "reject_once", "name": "Reject"},
				},
			},
		})
		for stdin.Scan() {
			var resp struct {
				ID     json.RawMessage `json:"id"`
				Result struct {
					Outcome struct {
						Outcome  string `json:"outcome"`
						OptionID string `json:"optionId"`
					} `json:"outcome"`
				} `json:"result"`
			}
			if json.Unmarshal(stdin.Bytes(), &resp) == nil && strings.Trim(string(resp.ID), `"`) == pid {
				return resp.Result.Outcome.Outcome
			}
		}
		return "eof"
	}

	for stdin.Scan() {
		var msg struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if json.Unmarshal(stdin.Bytes(), &msg) != nil {
			continue
		}
		switch msg.Method {
		case "initialize":
			writeOut(map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{"protocolVersion": 1}})
		case "session/new":
			sessionSeq++
			sid := fmt.Sprintf("mcp-sess-%d", sessionSeq)
			var p struct {
				MCPServers []struct {
					Name string `json:"name"`
					Type string `json:"type"`
					URL  string `json:"url"`
				} `json:"mcpServers"`
			}
			_ = json.Unmarshal(msg.Params, &p)
			logLine(fmt.Sprintf("session/new:%s:mcp=%d", sid, len(p.MCPServers)))
			if len(p.MCPServers) > 0 {
				url := p.MCPServers[0].URL
				mcpURLBySession[sid] = url
				_, _ = postMCP(url, map[string]any{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": map[string]any{}})
				_, _ = postMCP(url, map[string]any{"jsonrpc": "2.0", "method": "notifications/initialized", "params": map[string]any{}})
				listResp, _ := postMCP(url, map[string]any{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": map[string]any{}})
				if res, ok := listResp["result"].(map[string]any); ok {
					if tools, ok := res["tools"].([]any); ok {
						names := make([]string, 0, len(tools))
						for _, rawT := range tools {
							if tm, ok := rawT.(map[string]any); ok {
								if n, ok := tm["name"].(string); ok {
									names = append(names, n)
								}
							}
						}
						logLine("tools/list:" + strings.Join(names, ","))
					}
				}
			}
			writeOut(map[string]any{
				"jsonrpc": "2.0",
				"id":      msg.ID,
				"result": map[string]any{
					"sessionId": sid,
					"configOptions": []map[string]any{{
						"id":       "model",
						"category": "model",
						"options":  []map[string]any{{"value": "gemini-4-neon", "name": "Gemini 4 Neon"}},
					}},
				},
			})
		case "session/set_model", "session/close":
			writeOut(map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{}})
		case "session/prompt":
			promptSeq++
			var p struct {
				SessionID string `json:"sessionId"`
			}
			_ = json.Unmarshal(msg.Params, &p)
			logLine("session/prompt:" + p.SessionID)
			mcpURL := mcpURLBySession[p.SessionID]

			switch scenario {
			case "multi_turn":
				// 1. Verify built-in tool permission is DENIED while mcp_c_Write is ALLOWED.
				builtinOutcome := requestPermission(p.SessionID, "run_command")
				logLine("perm:run_command:" + builtinOutcome)
				mcpOutcome := requestPermission(p.SessionID, "mcp_c_Write")
				logLine("perm:mcp_c_Write:" + mcpOutcome)

				// 2. Emit thought chunk, usage_update, and leading prose before the native tool call.
				writeOut(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": p.SessionID,
						"update": map[string]any{
							"sessionUpdate": "agent_thought_chunk",
							"content":       map[string]any{"type": "text", "text": "Planning Write tool call."},
						},
					},
				})
				writeOut(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": p.SessionID,
						"update": map[string]any{
							"sessionUpdate": "usage_update",
							"used":          12345,
							"size":          1048576,
						},
					},
				})
				writeOut(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": p.SessionID,
						"update": map[string]any{
							"sessionUpdate": "agent_message_chunk",
							"content":       map[string]any{"type": "text", "text": "Writing script now."},
						},
					},
				})

				// 3. Call Write natively via MCP with quotes, backslashes, Korean text.
				r1, err := postMCP(mcpURL, map[string]any{
					"jsonrpc": "2.0",
					"id":      10,
					"method":  "tools/call",
					"params": map[string]any{
						"name": "Write",
						"arguments": map[string]any{
							"file_path": "/tmp/slides.py",
							"content":   "msg = \"필독, 공지 안 읽으면 답장 안 해요.\"\ncmd = 'echo \\x27hi\\x27'\n",
						},
					},
				})
				if err != nil {
					logLine("call1_err:" + err.Error())
				} else {
					rawR1, _ := json.Marshal(r1["result"])
					logLine("call1_result:" + string(rawR1))
				}

				// 4. Immediately issue a 2nd native MCP tool call (Bash) in the SAME session/prompt!
				r2, err := postMCP(mcpURL, map[string]any{
					"jsonrpc": "2.0",
					"id":      11,
					"method":  "tools/call",
					"params": map[string]any{
						"name":      "Bash",
						"arguments": map[string]any{"command": "python3 /tmp/slides.py"},
					},
				})
				if err != nil {
					logLine("call2_err:" + err.Error())
				} else {
					rawR2, _ := json.Marshal(r2["result"])
					logLine("call2_result:" + string(rawR2))
				}

				// 5. Emit final answer and complete the single session/prompt turn.
				writeOut(map[string]any{
					"jsonrpc": "2.0",
					"method":  "session/update",
					"params": map[string]any{
						"sessionId": p.SessionID,
						"update": map[string]any{
							"sessionUpdate": "agent_message_chunk",
							"content":       map[string]any{"type": "text", "text": "All done!"},
						},
					},
				})
				writeOut(map[string]any{
					"jsonrpc": "2.0",
					"id":      msg.ID,
					"result": map[string]any{
						"stopReason": "end_turn",
						// Simulate agy's cumulative multi-step sum (e.g. 9.6M tokens across 96 steps)
						// while usage_update reported the real 12,345-token context size.
						"usage": map[string]any{"inputTokens": 4800000, "outputTokens": 95000, "cachedReadTokens": 4800000},
					},
				})

			case "tool_search_growth":
				if promptSeq == 1 {
					// First session calls ToolSearch and suspends; client will expand tools[] on next turn.
					_, _ = postMCP(mcpURL, map[string]any{
						"jsonrpc": "2.0",
						"id":      20,
						"method":  "tools/call",
						"params":  map[string]any{"name": "ToolSearch", "arguments": map[string]any{"query": "ExtraTool"}},
					})
					writeOut(map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{"stopReason": "cancelled"}})
				} else {
					// Second session (with ExtraTool registered!) answers cleanly.
					writeOut(map[string]any{
						"jsonrpc": "2.0",
						"method":  "session/update",
						"params": map[string]any{
							"sessionId": p.SessionID,
							"update": map[string]any{
								"sessionUpdate": "agent_message_chunk",
								"content":       map[string]any{"type": "text", "text": "replayed with ExtraTool"},
							},
						},
					})
					writeOut(map[string]any{"jsonrpc": "2.0", "id": msg.ID, "result": map[string]any{"stopReason": "end_turn"}})
				}
			}
		}
	}
	os.Exit(0)
}

func setupFakeMCPAgy(t *testing.T, scenario string) (pluginConfig, string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell wrapper uses /bin/sh")
	}
	dir := t.TempDir()
	logFile := filepath.Join(dir, "mcp.log")
	bin := filepath.Join(dir, "agy")
	wrapper := fmt.Sprintf("#!/bin/sh\nexport GO_WANT_FAKE_MCP_AGY=1\nexport FAKE_MCP_SCENARIO=%q\nexport FAKE_MCP_LOG=%q\nexec %q -test.run=^TestFakeMCPAgyHelper$ -- \"$@\"\n",
		scenario, logFile, os.Args[0])
	if err := os.WriteFile(bin, []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := defaultConfig()
	cfg.BinaryPath = bin
	cfg.Mode = modeACP
	cfg.NativeMCPTools = true
	cfg.Workdir = dir
	resetACPQuiesceForTest()
	setConfig(cfg)
	t.Cleanup(func() {
		closeAllACP()
		resetACPQuiesceForTest()
		setConfig(defaultConfig())
	})
	return cfg, logFile
}

func TestACPNativeMCPMultiTurnSuspendedAndResumed(t *testing.T) {
	useTempModelCache(t)
	_, logFile := setupFakeMCPAgy(t, "multi_turn")
	acctHome := t.TempDir()
	signInAccount(t, acctHome, "mcp@example.com")
	authMeta := map[string]any{"type": providerID, "home": acctHome}

	toolsJSON := `[
		{"type":"function","function":{"name":"Write","description":"Write file","parameters":{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}},"required":["file_path","content"]}}},
		{"type":"function","function":{"name":"Bash","description":"Run command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
	]`

	// Request 1: user asks to write slides.py -> model streams prose + native Write tool call (suspends turn).
	req1 := rpcExecutorRequest{
		Model:        "agy/gemini-4-neon",
		AuthMetadata: authMeta,
		Payload:      []byte(`{"model":"agy/gemini-4-neon","tools":` + toolsJSON + `,"messages":[{"role":"user","content":"write slides.py and run it"}]}`),
	}
	resp1, err := executeNonStream(req1)
	if err != nil {
		t.Fatalf("req1 failed: %v", err)
	}
	var body1 struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content          string           `json:"content"`
				ReasoningContent string           `json:"reasoning_content"`
				ToolCalls        []openAIToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(resp1.Payload, &body1); err != nil {
		t.Fatalf("decode resp1: %v (%s)", err, resp1.Payload)
	}
	if len(body1.Choices) != 1 || body1.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("unexpected finish_reason in resp1: %s", resp1.Payload)
	}
	if body1.Choices[0].Message.ReasoningContent != "Planning Write tool call." {
		t.Fatalf("expected reasoning_content from agent_thought_chunk, got %q", body1.Choices[0].Message.ReasoningContent)
	}
	if body1.Usage.PromptTokens != 12345 {
		t.Fatalf("expected live usage_update prompt_tokens=12345 on suspended tool turn, got %d", body1.Usage.PromptTokens)
	}
	if body1.Choices[0].Message.Content != "Writing script now." {
		t.Fatalf("expected leading prose to be preserved, got %q", body1.Choices[0].Message.Content)
	}
	if len(body1.Choices[0].Message.ToolCalls) != 1 || body1.Choices[0].Message.ToolCalls[0].Function.Name != "Write" {
		t.Fatalf("unexpected tool_calls in resp1: %+v", body1.Choices[0].Message.ToolCalls)
	}
	call1 := body1.Choices[0].Message.ToolCalls[0]
	var writeArgs map[string]string
	if err := json.Unmarshal([]byte(call1.Function.Arguments), &writeArgs); err != nil {
		t.Fatalf("Write arguments invalid JSON: %v", err)
	}
	if !strings.Contains(writeArgs["content"], `"필독, 공지 안 읽으면 답장 안 해요."`) {
		t.Fatalf("Write content did not preserve raw quotes: %q", writeArgs["content"])
	}

	// Request 2: client returns Write tool_result (with text + image!) AND deliberately omits prose
	// from assistant message to exercise secondary call_id suspended-turn lookup as well.
	pngB64 := base64.StdEncoding.EncodeToString([]byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a})
	req2Payload, _ := json.Marshal(map[string]any{
		"model": "agy/gemini-4-neon",
		"tools": json.RawMessage(toolsJSON),
		"messages": []any{
			map[string]any{"role": "user", "content": "write slides.py and run it"},
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call1}},
			map[string]any{
				"role":         "tool",
				"tool_call_id": call1.ID,
				"content": []any{
					map[string]any{"type": "text", "text": "Wrote /tmp/slides.py"},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + pngB64}},
				},
			},
		},
	})
	resp2, err := executeNonStream(rpcExecutorRequest{
		Model:        "agy/gemini-4-neon",
		AuthMetadata: authMeta,
		Payload:      req2Payload,
	})
	if err != nil {
		t.Fatalf("req2 failed: %v", err)
	}
	var body2 struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				ToolCalls []openAIToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(resp2.Payload, &body2); err != nil {
		t.Fatalf("decode resp2: %v", err)
	}
	if len(body2.Choices) != 1 || body2.Choices[0].FinishReason != "tool_calls" || len(body2.Choices[0].Message.ToolCalls) != 1 || body2.Choices[0].Message.ToolCalls[0].Function.Name != "Bash" {
		t.Fatalf("expected 2nd native tool call Bash from resumed turn, got: %s", resp2.Payload)
	}
	call2 := body2.Choices[0].Message.ToolCalls[0]

	// Request 3: client returns Bash tool_result -> suspended turn finishes with end_turn ("All done!").
	req3Payload, _ := json.Marshal(map[string]any{
		"model": "agy/gemini-4-neon",
		"tools": json.RawMessage(toolsJSON),
		"messages": []any{
			map[string]any{"role": "user", "content": "write slides.py and run it"},
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call1}},
			map[string]any{"role": "tool", "tool_call_id": call1.ID, "content": "Wrote /tmp/slides.py"},
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call2}},
			map[string]any{"role": "tool", "tool_call_id": call2.ID, "content": "exit 0: OK"},
		},
	})
	resp3, err := executeNonStream(rpcExecutorRequest{
		Model:        "agy/gemini-4-neon",
		AuthMetadata: authMeta,
		Payload:      req3Payload,
	})
	if err != nil {
		t.Fatalf("req3 failed: %v", err)
	}
	var body3 struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(resp3.Payload, &body3); err != nil {
		t.Fatalf("decode resp3: %v", err)
	}
	if body3.Choices[0].FinishReason != "stop" || body3.Choices[0].Message.Content != "All done!" {
		t.Fatalf("unexpected final response: %s", resp3.Payload)
	}
	if body3.Usage.PromptTokens != 12345 {
		t.Fatalf("expected end_turn prompt_tokens clamped to live usage_update=12345 (not cumulative 9.6M), got %d", body3.Usage.PromptTokens)
	}
	if body3.Usage.PromptTokensDetails.CachedTokens > body3.Usage.PromptTokens {
		t.Fatalf("cached_tokens (%d) must not exceed prompt_tokens (%d)", body3.Usage.PromptTokensDetails.CachedTokens, body3.Usage.PromptTokens)
	}
	if body3.Usage.CompletionTokens >= 1000 {
		t.Fatalf("expected final-step completion_tokens (not cumulative 95000), got %d", body3.Usage.CompletionTokens)
	}

	// Inspect helper log to verify:
	// - Built-in run_command was DENIED (cancelled)
	// - MCP mcp_c_Write was ALLOWED (selected)
	// - Only ONE session/prompt ran across all 3 client turns!
	// - Image block in tool_result reached MCP tools/call response!
	logRaw, err := os.ReadFile(logFile)
	if err != nil {
		t.Fatal(err)
	}
	logText := string(logRaw)
	if !strings.Contains(logText, "perm:run_command:cancelled") {
		t.Fatalf("built-in tool permission must be denied, log:\n%s", logText)
	}
	if !strings.Contains(logText, "perm:mcp_c_Write:selected") {
		t.Fatalf("mcp_c_Write permission must be allowed, log:\n%s", logText)
	}
	if count := strings.Count(logText, "session/prompt:"); count != 1 {
		t.Fatalf("expected exactly 1 session/prompt across suspended/resumed tool loop, got %d:\n%s", count, logText)
	}
	if !strings.Contains(logText, `"type":"image"`) || !strings.Contains(logText, pngB64) {
		t.Fatalf("expected tool_result image to be forwarded natively to MCP, log:\n%s", logText)
	}
}

func TestACPNativeMCPToolListChangeForcesFreshSession(t *testing.T) {
	useTempModelCache(t)
	_, logFile := setupFakeMCPAgy(t, "tool_search_growth")
	acctHome := t.TempDir()
	signInAccount(t, acctHome, "growth@example.com")
	authMeta := map[string]any{"type": providerID, "home": acctHome}

	tools1 := `[{"type":"function","function":{"name":"ToolSearch","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]`
	tools2 := `[
		{"type":"function","function":{"name":"ToolSearch","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}},
		{"type":"function","function":{"name":"ExtraTool","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}
	]`

	resp1, err := executeNonStream(rpcExecutorRequest{
		Model:        "agy/gemini-4-neon",
		AuthMetadata: authMeta,
		Payload:      []byte(`{"model":"agy/gemini-4-neon","tools":` + tools1 + `,"messages":[{"role":"user","content":"find ExtraTool"}]}`),
	})
	if err != nil {
		t.Fatalf("req1 failed: %v", err)
	}
	var body1 struct {
		Choices []struct {
			Message struct {
				ToolCalls []openAIToolCall `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	_ = json.Unmarshal(resp1.Payload, &body1)
	if len(body1.Choices) == 0 || len(body1.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("expected ToolSearch call, got: %s", resp1.Payload)
	}
	call1 := body1.Choices[0].Message.ToolCalls[0]

	// Request 2 expands tools[] to include ExtraTool -> must NOT reuse stale session!
	req2Payload, _ := json.Marshal(map[string]any{
		"model": "agy/gemini-4-neon",
		"tools": json.RawMessage(tools2),
		"messages": []any{
			map[string]any{"role": "user", "content": "find ExtraTool"},
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call1}},
			map[string]any{"role": "tool", "tool_call_id": call1.ID, "content": "Loaded ExtraTool"},
		},
	})
	resp2, err := executeNonStream(rpcExecutorRequest{
		Model:        "agy/gemini-4-neon",
		AuthMetadata: authMeta,
		Payload:      req2Payload,
	})
	if err != nil {
		t.Fatalf("req2 failed: %v", err)
	}
	if !strings.Contains(string(resp2.Payload), "replayed with ExtraTool") {
		t.Fatalf("expected fresh session replay with ExtraTool, got: %s", resp2.Payload)
	}
	// Give async closeConv a brief moment to settle.
	time.Sleep(50 * time.Millisecond)
	logRaw, _ := os.ReadFile(logFile)
	if !strings.Contains(string(logRaw), "tools/list:ToolSearch,ExtraTool") {
		t.Fatalf("expected new session to advertise ExtraTool in tools/list, log:\n%s", string(logRaw))
	}
}

func TestACPBudgetCompactsMillionByteReplayPreservingTailAndOmittedLookup(t *testing.T) {
	// Simulate a 1.1 MB Korean Claude Code conversation replay (like huge HTML mockups in earlier turns)
	// followed by a short latest user instruction that agy would otherwise silently chop off at ~190KB.
	hugeHTML := strings.Repeat("<div>에스킷 설정 시안 HTML 미리보기 블록입니다.</div>\n", 8000)      // ~512 KB
	hugeToolResult := strings.Repeat("const settingRow = '계정 및 학교 연동 설정';\n", 12000) // ~550 KB

	mustJSON := func(v any) json.RawMessage {
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}

	req := chatCompletionRequest{
		Model: "agy/gemini-4-neon",
		Tools: []json.RawMessage{
			json.RawMessage(`{"type":"function","function":{"name":"Write","parameters":{"type":"object","properties":{"content":{"type":"string"}}}}}`),
		},
		Messages: []chatMessage{
			{Role: "system", Content: mustJSON("You are a helpful coding assistant.")},
			{Role: "user", Content: mustJSON("우리 앱 설정 지금 IA 괜찮나?")},
			{Role: "assistant", Content: mustJSON("코드를 읽어볼게요."), ToolCalls: mustJSON([]map[string]any{{"id": "c1", "type": "function", "function": map[string]any{"name": "Read", "arguments": `{"file_path":"/a.tsx"}`}}})},
			{Role: "tool", ToolCallID: "c1", Content: mustJSON(hugeToolResult)},
			{Role: "assistant", Content: mustJSON("HTML 시안 3개 만들었습니다."), ToolCalls: mustJSON([]map[string]any{{"id": "c2", "type": "function", "function": map[string]any{"name": "Write", "arguments": string(mustJSON(map[string]string{"content": hugeHTML}))}}})},
			{Role: "tool", ToolCallID: "c2", Content: mustJSON("Wrote preview.html")},
			{Role: "user", Content: mustJSON("B 느낌이 좋긴한데 요금제 및 사용량 안에 친구 초대/부스트가 섞여 있어서 이상해.")},
			{Role: "assistant", Content: mustJSON("맞아요. 4개를 역할별로 쪼개는 3가지 방향이 있습니다.")},
			{Role: "user", Content: mustJSON("ㅇㅇ 뭐 그렇게 갈아엎은 시안 2개 더 줘봐 (LATEST_TAIL_MARKER_9981)")},
		},
	}

	bridge, err := newACPMCPBridge(req.Tools)
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.close()

	prompt, err := buildBudgetedACPPrompt(req, "", "", defaultMaxPromptBytes, nil, bridge)
	if err != nil {
		t.Fatalf("buildBudgetedACPPrompt failed: %v", err)
	}
	if len(prompt) > defaultMaxPromptBytes {
		t.Fatalf("compacted prompt %d bytes exceeds limit %d", len(prompt), defaultMaxPromptBytes)
	}
	if !strings.Contains(prompt, "You are a helpful coding assistant.") {
		t.Fatal("system prompt was lost during compaction")
	}
	if !strings.Contains(prompt, "LATEST_TAIL_MARKER_9981") {
		t.Fatal("latest user request at the tail was lost during compaction")
	}
	if !strings.Contains(prompt, "4개를 역할별로 쪼개는 3가지 방향") {
		t.Fatal("recent turn context was lost during compaction")
	}
	if !strings.Contains(prompt, mcpToolPrefix+mcpInternalReadOmitted) {
		t.Fatal("expected internal omitted-context MCP tool hint in compacted prompt")
	}

	// Verify the internal _read_omitted_context tool was added to bridge.tools and serves the full omitted message.
	foundInternal := false
	for _, td := range bridge.snapshotTools() {
		if td.Name == mcpInternalReadOmitted {
			foundInternal = true
			break
		}
	}
	if !foundInternal {
		t.Fatalf("expected %s to be registered on MCP bridge", mcpInternalReadOmitted)
	}
	chunk, isErr := bridge.readOmittedContext(json.RawMessage(`{"message_index":4,"offset":0,"limit":500}`))
	if isErr || !strings.Contains(chunk, "계정 및 학교 연동 설정") {
		t.Fatalf("readOmittedContext failed: isErr=%v chunk=%q", isErr, chunk)
	}
}

func TestMCPProgressSSEKeepalive(t *testing.T) {
	origInterval := mcpProgressKeepaliveInterval
	mcpProgressKeepaliveInterval = 25 * time.Millisecond
	t.Cleanup(func() { mcpProgressKeepaliveInterval = origInterval })

	tools := []json.RawMessage{
		json.RawMessage(`{"type":"function","function":{"name":"Bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}`),
	}
	bridge, err := newACPMCPBridge(tools)
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.close()

	// Send a slow tools/call with Accept: text/event-stream and progressToken.
	payload := `{"jsonrpc":"2.0","id":77,"method":"tools/call","params":{"_meta":{"progressToken":"tok-99"},"name":"Bash","arguments":{"command":"sleep 1"}}}`
	req, err := http.NewRequest(http.MethodPost, bridge.url, strings.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")

	respCh := make(chan *http.Response, 1)
	errCh := make(chan error, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			errCh <- err
			return
		}
		respCh <- resp
	}()

	var pending *mcpPendingCall
	select {
	case pending = <-bridge.callCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for MCP tools/call")
	}

	// Wait long enough for at least 2 progress heartbeats before replying.
	time.Sleep(85 * time.Millisecond)
	pending.replyCh <- mcpToolReply{Content: []map[string]any{{"type": "text", "text": "LONG_BUILD_OK"}}}

	var resp *http.Response
	select {
	case err := <-errCh:
		t.Fatalf("HTTP request failed: %v", err)
	case resp = <-respCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for SSE response")
	}
	defer resp.Body.Close()

	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("expected text/event-stream Content-Type, got %q", ct)
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	text := string(body)
	if count := strings.Count(text, `"method":"notifications/progress"`); count < 2 {
		t.Fatalf("expected >= 2 notifications/progress heartbeats, got %d:\n%s", count, text)
	}
	if !strings.Contains(text, `"progressToken":"tok-99"`) {
		t.Fatalf("progressToken missing from SSE stream:\n%s", text)
	}
	if !strings.Contains(text, `"LONG_BUILD_OK"`) {
		t.Fatalf("final tool result missing from SSE stream:\n%s", text)
	}
}

func TestEnrichQuotaErrorAttachesClaudeResetFormatAndRetryAfter(t *testing.T) {
	invalidateLimits()
	t.Cleanup(invalidateLimits)

	zero := 0.0
	resetAt := time.Now().UTC().Add(3*time.Hour + 15*time.Minute).Truncate(time.Second)
	calls := 0
	origFetch := fetchLimitsFunc
	fetchLimitsFunc = func(pluginConfig) (agyLimits, error) {
		calls++
		return agyLimits{
			Groups: []agyLimitGroup{{
				Name:        "Gemini models",
				Description: "Models within this group: Gemini 4 Neon",
				Buckets: []agyLimitBucket{{
					ID:                "5h",
					Window:            "5-hour",
					RemainingFraction: &zero,
					ResetTime:         resetAt.Format(time.RFC3339),
				}},
			}},
		}, nil
	}
	t.Cleanup(func() { fetchLimitsFunc = origFetch })

	cfg := defaultConfig()
	// Cold cache: enrichQuotaError must trigger a live refresh instead of returning bare 429.
	bare := pRetryableError("agy_rate_limit", "RESOURCE_EXHAUSTED", http.StatusTooManyRequests)
	got := asPluginError(enrichQuotaError(cfg, "gemini-4-neon", bare))
	if calls == 0 {
		t.Fatalf("expected enrichQuotaError to fetch limits on cold cache")
	}
	if got.HTTPStatus != http.StatusTooManyRequests || got.RetryAfterSeconds < 11000 {
		t.Fatalf("expected enriched 429 with ~3h15m retry-after, got %+v", got)
	}
	if !strings.Contains(got.Message, "You've hit your limit · resets ") || !strings.Contains(got.Message, "(UTC)") {
		t.Fatalf("expected Claude-compatible reset format in message, got %q", got.Message)
	}
	// T3 Code ClaudeAdapterV2.ts regex: /\(reset after (?:(\d+)h ?)?(?:(\d+)m ?)?(?:(\d+)s)?\)/
	if !strings.Contains(got.Message, "(reset after 3h1") || !strings.HasSuffix(got.Message, "s)") {
		t.Fatalf("expected T3 Code (reset after XhYmZs) suffix in message, got %q", got.Message)
	}
}

func TestACPModelChoiceEffortFallbacksAndClaude5Effort(t *testing.T) {
	models := acpModelSet{
		Variants: []acpModelOption{
			{ID: "gemini-4-neon-low"},
			{ID: "gemini-4-neon-medium"},
			{ID: "gemini-4-neon-high"},
			{ID: "gemini-4-neon-xhigh"},
			{ID: "gemini-4-carbon-low"},
			{ID: "gemini-4-carbon-high"},
			{ID: "claude-opus-5-5-low"},
			{ID: "claude-opus-5-5-high"},
			{ID: "claude-sonnet-5-5-low"},
		},
	}
	if got := acpModelChoice(agyOptions{NativeModel: "gemini-4-neon", ReasoningEffort: "max"}, models); got != "gemini-4-neon-xhigh" {
		t.Fatalf("expected max -> xhigh fallback, got %q", got)
	}
	if got := acpModelChoice(agyOptions{NativeModel: "gemini-4-carbon", ReasoningEffort: "xhigh"}, models); got != "gemini-4-carbon-high" {
		t.Fatalf("expected xhigh -> high fallback, got %q", got)
	}
	if !supportsEffort("agy/claude-opus-5-5") || !supportsEffort("agy/claude-sonnet-5-5") {
		t.Fatalf("expected Claude 5.x models to support reasoning effort")
	}
	if supportsEffort("agy/claude-sonnet-4-6") {
		t.Fatalf("expected Claude 4.x models to keep supportsEffort=false")
	}
	if got := acpModelChoice(agyOptions{NativeModel: "claude-opus-5-5", ReasoningEffort: "high"}, models); got != "claude-opus-5-5-high" {
		t.Fatalf("expected claude-opus-5-5-high, got %q", got)
	}
}
