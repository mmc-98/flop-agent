import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DEFAULT_MAX_COMPLETION_TOKENS,
  DEFAULT_MAX_CONTEXT_TOKENS,
  DEFAULT_SAFE_PROMPT_TOKENS,
  calibrateTokenEstimateScale,
  estimateMessagesTokens,
  estimateTextTokens,
  guardMessages,
  type ChatMessage,
} from "../src/context-guard.js";

describe("context-guard", () => {
  it("keeps all messages intact when within safePromptTokens and maxContextTokens", () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "You are a helpful assistant." },
      { role: "user", content: "Hello there." },
      { role: "assistant", content: "Hi! How can I help?" },
      { role: "user", content: "Summarize multi-turn channels." },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: DEFAULT_SAFE_PROMPT_TOKENS,
      maxContextTokens: DEFAULT_MAX_CONTEXT_TOKENS,
      maxTokens: 512,
    });

    assert.equal(res.droppedMessages, 0);
    assert.equal(res.truncatedLatestUser, false);
    assert.equal(res.messages.length, 4);
    assert.equal(res.effectiveMaxTokens, 512);
    assert.ok(res.estimatedPromptTokens <= DEFAULT_SAFE_PROMPT_TOKENS);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= DEFAULT_MAX_CONTEXT_TOKENS);
  });

  it("drops oldest (user, assistant) pairs while always preserving system and latest user", () => {
    const chunk = "alpha beta gamma delta ".repeat(35);
    const messages: ChatMessage[] = [
      { role: "system", content: "Strict system policy." },
      { role: "user", content: `turn-1 ${chunk}` },
      { role: "assistant", content: `reply-1 ${chunk}` },
      { role: "user", content: `turn-2 ${chunk}` },
      { role: "assistant", content: `reply-2 ${chunk}` },
      { role: "user", content: `turn-3 ${chunk}` },
      { role: "assistant", content: `reply-3 ${chunk}` },
      { role: "user", content: "final question" },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: 700,
      maxContextTokens: 1024,
      maxTokens: 256,
    });

    assert.ok(res.droppedMessages >= 4, `expected >=4 dropped messages, got ${res.droppedMessages}`);
    assert.equal(res.droppedMessages % 2, 0, "should drop complete (user, assistant) pairs");
    assert.equal(res.messages[0]?.role, "system");
    assert.equal(res.messages[0]?.content, "Strict system policy.");
    assert.equal(res.messages.at(-1)?.role, "user");
    assert.equal(res.messages.at(-1)?.content, "final question");
    assert.equal(res.messages[1]?.role, "user");
    assert.ok(res.estimatedPromptTokens <= 700);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= 1024);
  });

  it("shrinks effectiveMaxTokens before truncating latest user when prompt fits safePromptTokens", () => {
    const messages: ChatMessage[] = [
      { role: "system", content: "System." },
      { role: "user", content: "word ".repeat(300) },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: 700,
      maxContextTokens: 800,
      maxTokens: 600,
    });

    assert.equal(res.truncatedLatestUser, false);
    assert.ok(res.estimatedPromptTokens <= 700);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= 800);
    assert.ok(res.effectiveMaxTokens < 600 && res.effectiveMaxTokens >= 1);
  });

  it("truncates oversized latest user message cleanly including CJK and emoji without splitting surrogates", () => {
    const hugeUser = "🚀测试内容".repeat(400);
    const messages: ChatMessage[] = [
      { role: "system", content: "Keep concise." },
      { role: "user", content: hugeUser },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: 200,
      maxContextTokens: 256,
      maxTokens: 64,
    });

    assert.equal(res.truncatedLatestUser, true);
    assert.equal(res.messages.length, 2);
    assert.equal(res.messages[0]?.role, "system");
    assert.equal(res.messages[1]?.role, "user");
    assert.ok(res.estimatedPromptTokens <= 200);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= 256);
    assert.equal(estimateMessagesTokens(res.messages), res.estimatedPromptTokens);

    const content = res.messages[1]!.content as string;
    assert.ok(content.endsWith("...[truncated]"));
    for (let i = 0; i < content.length; i++) {
      const code = content.charCodeAt(i);
      if (code >= 0xd800 && code <= 0xdbff) {
        const next = content.charCodeAt(i + 1);
        assert.ok(next >= 0xdc00 && next <= 0xdfff, "unpaired high surrogate detected");
      }
    }
  });

  it("prioritizes truncating huge tool outputs in tail while preserving latest user and hard invariants", () => {
    const hugeToolResult = "log_entry_payload ".repeat(500);
    const messages: ChatMessage[] = [
      { role: "system", content: "You analyze tool output." },
      { role: "user", content: "Inspect the log summary please." },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "read_logs", arguments: "{}" } }],
      },
      { role: "tool", name: "read_logs", tool_call_id: "call_1", content: hugeToolResult },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: 220,
      maxContextTokens: 300,
      maxTokens: 64,
    });

    assert.equal(res.truncatedLatestUser, false, "should preserve latest user when tool output can absorb truncation");
    assert.ok(res.estimatedPromptTokens <= 220, `prompt ${res.estimatedPromptTokens} exceeded 220`);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= 300);
    assert.equal(estimateMessagesTokens(res.messages), res.estimatedPromptTokens);
    const userMsg = res.messages.find((m) => m.role === "user");
    assert.equal(userMsg?.content, "Inspect the log summary please.");
  });

  it("enforces hard invariants even when single or multiple system messages exceed safePromptTokens", () => {
    const oversizedSystemA = "policy rule alpha ".repeat(400);
    const oversizedSystemB = "policy rule beta ".repeat(400);
    const messages: ChatMessage[] = [
      { role: "system", content: oversizedSystemA },
      { role: "developer", content: oversizedSystemB },
      { role: "user", content: "Short question?" },
    ];

    const res = guardMessages(messages, {
      safePromptTokens: 180,
      maxContextTokens: 240,
      maxTokens: 48,
    });

    assert.ok(res.estimatedPromptTokens <= 180, `prompt ${res.estimatedPromptTokens} exceeded safePromptTokens 180`);
    assert.ok(res.estimatedPromptTokens + res.effectiveMaxTokens <= 240);
    assert.equal(estimateMessagesTokens(res.messages), res.estimatedPromptTokens);
    assert.equal(res.messages.at(-1)?.role, "user");
  });

  it("preserves word/symbol/digit/CJK piecewise baselines and bounded tokenEstimateScale across mixed CJK and JSON+digit spikes", () => {
    assert.equal(DEFAULT_MAX_COMPLETION_TOKENS, 2048);
    assert.ok(estimateTextTokens("你好世界") >= 6);
    assert.ok(estimateTextTokens("hello world") >= 3);
    assert.throws(() => guardMessages([]), /messages must not be empty/);

    // Digit-heavy strings are estimated more conservatively than symbols, which are more conservative than prose.
    const prose = "The quick brown fox jumps over the lazy dog in a long multi turn session ".repeat(20);
    const digits = "9876543210".repeat(150);
    const jsonDigits = '{"id":192837465,"ts":1766473021,"vals":[1024,2048,4096,8192,16384]}'.repeat(40);
    assert.ok(estimateTextTokens(prose) / prose.length < estimateTextTokens(jsonDigits) / jsonDigits.length);
    assert.ok(estimateTextTokens(jsonDigits) / jsonDigits.length < estimateTextTokens(digits) / digits.length);

    // Mixed CJK + English calibration never collapses via subtraction and stays clamped in [0.88, 2.0].
    const mixedMsgs: ChatMessage[] = [
      { role: "system", content: "你是严谨的工程助手 / Be concise." },
      { role: "user", content: "请分析这段系统日志和性能指标：".repeat(30) + prose.slice(0, 400) },
    ];
    const uncalMixed = estimateMessagesTokens(mixedMsgs);
    const mixedScale = calibrateTokenEstimateScale({
      messages: mixedMsgs,
      reportedPromptTokens: Math.floor(uncalMixed * 0.7),
    });
    assert.ok(mixedScale !== undefined && mixedScale >= 0.88 && mixedScale <= 2.0);
    assert.equal(mixedScale, 0.88, "relaxation must be capped at 0.88 (max 12% below piecewise baseline)");

    // Even after max prose relaxation (0.88), a sudden huge JSON + digit tool payload stays safely bounded.
    const toolMsgs: ChatMessage[] = [
      { role: "system", content: "Analyze telemetry." },
      { role: "user", content: "Check anomalies." },
      { role: "tool", name: "metrics", content: jsonDigits },
    ];
    const estJsonAtMinScale = estimateMessagesTokens(toolMsgs, mixedScale);
    // Digit+JSON payloads average ~2.0-2.5 chars/token in real BPE (~1060-1320 tokens for 2640 chars);
    // 0.88-scaled piecewise baseline stays safely conservative above that.
    assert.ok(estJsonAtMinScale >= Math.floor(jsonDigits.length / 2.2), `estimate ${estJsonAtMinScale} too low for JSON+digit spike`);

    // Dense BPE spike immediately tightens scale upward (capped at 2.0).
    const tightened = calibrateTokenEstimateScale({
      messages: toolMsgs,
      reportedPromptTokens: Math.ceil(estimateMessagesTokens(toolMsgs) * 1.4),
      previousScale: mixedScale,
    });
    assert.ok(tightened !== undefined && tightened > 1.4 && tightened <= 2.0);

    // Hard invariants still hold with calibrated scale.
    const guarded = guardMessages(toolMsgs, {
      safePromptTokens: 200,
      maxContextTokens: 256,
      maxTokens: 64,
      tokenEstimateScale: tightened,
    });
    assert.ok(guarded.estimatedPromptTokens <= 200);
    assert.ok(guarded.estimatedPromptTokens + guarded.effectiveMaxTokens <= 256);
  });
});
