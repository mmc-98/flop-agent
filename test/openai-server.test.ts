import assert from "node:assert/strict";
import { request as httpRequest } from "node:http";
import { describe, it } from "node:test";
import { isLoopbackHost, parseBindAddress, startOpenAIServer } from "../src/openai-server.js";
import type {
  SessionChatRequest,
  SessionChatResponse,
  SessionCloseSummary,
  SessionManagerStats,
  SessionService,
} from "../src/session-manager.js";

class MockSessionService implements SessionService {
  readonly turnsBySession = new Map<string, number>();
  readonly receivedRequests: SessionChatRequest[] = [];
  totalTurns = 0;
  totalCooperativeCloses = 0;

  async chatCompletion(req: SessionChatRequest): Promise<SessionChatResponse> {
    this.receivedRequests.push(req);
    const nextTurn = (this.turnsBySession.get(req.sessionId) ?? 0) + 1;
    this.turnsBySession.set(req.sessionId, nextTurn);
    this.totalTurns += 1;

    const model = req.model && req.model !== "auto" ? req.model : "qwen/qwen2.5-14b-instruct";
    const reply = `echo[${req.sessionId}#${nextTurn}]: ${String(req.messages.at(-1)?.content ?? "")}`;
    if (req.onDelta) {
      req.onDelta("echo-part-1 ", model);
      req.onDelta("echo-part-2", model);
    }
    return {
      sessionId: req.sessionId,
      channelId: `0x${req.sessionId.padEnd(16, "0")}`,
      miner: "5ExMockMinerAddress",
      endpoint: "https://mock-miner.example.org",
      model,
      content: reply,
      finishReason: "stop",
      promptTokens: 42,
      completionTokens: 12,
      turnGn: 1000n,
      aggregateGn: BigInt(nextTurn * 1000),
      maxSettleableGn: 250000n,
      turnsCompleted: nextTurn,
      rolledOver: false,
      droppedMessages: 0,
    };
  }

  async closeSession(sessionId: string): Promise<SessionCloseSummary | null> {
    const turns = this.turnsBySession.get(sessionId);
    if (turns === undefined) return null;
    this.turnsBySession.delete(sessionId);
    this.totalCooperativeCloses += 1;
    return {
      sessionId,
      channelId: `0x${sessionId.padEnd(16, "0")}`,
      miner: "5ExMockMinerAddress",
      turnsCompleted: turns,
      aggregateGn: BigInt(turns * 1000),
      status: "settled",
      cooperative: true,
      txHash: "0xdeadbeef",
    };
  }

  async closeAll(): Promise<SessionCloseSummary[]> {
    const out: SessionCloseSummary[] = [];
    for (const id of [...this.turnsBySession.keys()]) {
      const s = await this.closeSession(id);
      if (s) out.push(s);
    }
    return out;
  }

  async listModels(): Promise<string[]> {
    return ["qwen/qwen2.5-14b-instruct"];
  }

  getStats(): SessionManagerStats {
    return {
      activeSessions: this.turnsBySession.size,
      pendingCloses: 1,
      totalTurns: this.totalTurns,
      totalRollovers: 0,
      totalCooperativeCloses: this.totalCooperativeCloses,
    };
  }
}

function rawHttpStatus(port: number, opts: { method: string; path: string; headers?: Record<string, string>; body?: string }): Promise<number> {
  return new Promise((resolve, reject) => {
    const req = httpRequest({ hostname: "127.0.0.1", port, method: opts.method, path: opts.path, headers: opts.headers }, (res) => {
      res.resume();
      res.on("end", () => resolve(res.statusCode ?? 0));
    });
    req.on("error", reject);
    if (opts.body) req.write(opts.body);
    req.end();
  });
}

describe("openai-server", () => {
  it("enforces loopback binding and strictly validates parseBindAddress inputs", async () => {
    assert.equal(isLoopbackHost("127.0.0.1"), true);
    assert.equal(isLoopbackHost("localhost"), true);
    assert.equal(isLoopbackHost("::1"), true);
    assert.equal(isLoopbackHost("[::1]"), true);
    assert.equal(isLoopbackHost("0.0.0.0"), false);
    assert.equal(isLoopbackHost("192.0.2.10"), false);

    assert.deepEqual(parseBindAddress("127.0.0.1:8787"), { host: "127.0.0.1", port: 8787 });
    assert.deepEqual(parseBindAddress("[::1]:9000"), { host: "::1", port: 9000 });

    for (const bad of ["8787", ":8787", "127.0.0.1:", "127.0.0.1:0", "127.0.0.1:70000", "127.0.0.1:8787abc"]) {
      assert.throws(() => parseBindAddress(bad), /Invalid/, `expected parseBindAddress("${bad}") to throw`);
    }

    const service = new MockSessionService();
    await assert.rejects(
      () => startOpenAIServer(service, { host: "0.0.0.0", port: 0 }),
      /Refusing to bind non-loopback host/,
    );
  });

  it("blocks DNS rebinding Host headers, cross-origin POSTs, non-JSON Content-Type, and enforces optional Bearer auth", async () => {
    const service = new MockSessionService();
    const started = await startOpenAIServer(service, { host: "127.0.0.1", port: 0, apiKey: "secret-test-token" });
    try {
      // DNS rebinding Host rejected with 403
      assert.equal(
        await rawHttpStatus(started.port, { method: "GET", path: "/healthz", headers: { Host: "evil.example.com" } }),
        403,
      );

      // Cross-origin POST rejected with 403
      assert.equal(
        await rawHttpStatus(started.port, {
          method: "POST",
          path: "/v1/chat/completions",
          headers: {
            Host: `127.0.0.1:${started.port}`,
            Origin: "https://evil.example.com",
            Authorization: "Bearer secret-test-token",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ model: "auto", messages: [{ role: "user", content: "hi" }] }),
        }),
        403,
      );

      // /healthz stays open without Bearer token, /v1/* requires Bearer token
      assert.equal((await fetch(`${started.url}/healthz`)).status, 200);
      assert.equal((await fetch(`${started.url}/v1/models`)).status, 401);
      assert.equal(
        (await fetch(`${started.url}/v1/models`, { headers: { Authorization: "Bearer secret-test-token" } })).status,
        200,
      );

      // Non-JSON Content-Type rejected with 415
      const wrongType = await fetch(`${started.url}/v1/chat/completions`, {
        method: "POST",
        headers: { Authorization: "Bearer secret-test-token", "Content-Type": "text/plain" },
        body: JSON.stringify({ model: "auto", messages: [{ role: "user", content: "hi" }] }),
      });
      assert.equal(wrongType.status, 415);
    } finally {
      await started.close();
    }
  });

  it("serves multi-turn /v1/chat/completions, consistent SSE chunks with assistant role, undefined content normalization, and close", async () => {
    const service = new MockSessionService();
    const started = await startOpenAIServer(service, { host: "127.0.0.1", port: 0, apiKey: "" });
    try {
      const turn1Res = await fetch(`${started.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Flop-Session-Id": "conv-alpha" },
        body: JSON.stringify({
          model: "auto",
          messages: [
            { role: "system", content: "Be brief." },
            { role: "assistant", tool_calls: [{ id: "tc_1", type: "function", function: { name: "ping", arguments: "{}" } }] },
            { role: "user", content: "First question" },
          ],
        }),
      });
      assert.equal(turn1Res.status, 200);
      assert.equal(turn1Res.headers.get("x-flop-session-id"), "conv-alpha");
      assert.equal(turn1Res.headers.get("x-flop-turns"), "1");
      assert.equal(turn1Res.headers.get("x-flop-aggregate-gn"), "1000");
      assert.equal(turn1Res.headers.get("x-flop-max-settleable-gn"), "250000");
      assert.equal(service.receivedRequests[0]?.messages[1]?.content, null, "undefined content should normalize to null");

      const health = (await (await fetch(`${started.url}/healthz`)).json()) as Record<string, unknown>;
      assert.equal(health.pendingCloses, 1);

      // Streaming SSE mode: verify first chunk has role: "assistant" and all chunks carry consistent model.
      const sseRes = await fetch(`${started.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "auto",
          user: "conv-alpha",
          stream: true,
          messages: [{ role: "user", content: "Stream this" }],
        }),
      });
      assert.equal(sseRes.status, 200);
      assert.match(sseRes.headers.get("content-type") ?? "", /text\/event-stream/);
      const sseText = await sseRes.text();
      const dataLines = sseText
        .split("\n\n")
        .map((line) => line.replace(/^data:\s*/, "").trim())
        .filter((line) => line.length > 0 && line !== "[DONE]");
      assert.equal(dataLines.length, 3);
      const chunks = dataLines.map((line) => JSON.parse(line) as { model: string; choices: Array<{ delta: { role?: string; content?: string }; finish_reason: string | null }> });
      assert.equal(chunks[0]?.choices[0]?.delta.role, "assistant");
      assert.equal(chunks[0]?.choices[0]?.delta.content, "echo-part-1 ");
      assert.equal(chunks[1]?.choices[0]?.delta.role, undefined);
      assert.equal(chunks[1]?.choices[0]?.delta.content, "echo-part-2");
      assert.equal(chunks[2]?.choices[0]?.finish_reason, "stop");
      assert.equal(new Set(chunks.map((c) => c.model)).size, 1, "all SSE chunks must share identical model");
      assert.equal(chunks[0]?.model, "qwen/qwen2.5-14b-instruct");

      // Explicit cooperative close
      const closeRes = await fetch(`${started.url}/v1/sessions/conv-alpha/close`, { method: "POST" });
      assert.equal(closeRes.status, 200);
      const closed = (await closeRes.json()) as { ok: boolean; session: { turnsCompleted: number; cooperative: boolean } };
      assert.equal(closed.ok, true);
      assert.equal(closed.session.turnsCompleted, 2);
      assert.equal(closed.session.cooperative, true);

      assert.equal((await fetch(`${started.url}/v1/sessions/conv-alpha/close`, { method: "POST" })).status, 404);
    } finally {
      await started.close();
    }
  });
});
