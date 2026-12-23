import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import {
  buildDefaultSessionPaths,
  buildQuestionSetPrompt,
  formatQuestionsText,
  parseQuestionsText,
  readTextSeedFile,
  resolveRunEffectiveTurns,
  runQuestionSession,
} from "../src/questions.js";
import {
  SessionRolloverLimitError,
  type SessionChatRequest,
  type SessionChatResponse,
  type SessionCloseAllOptions,
  type SessionCloseSummary,
  type SessionManagerStats,
  type SessionService,
} from "../src/session-manager.js";

class MockQuestionSessionService implements SessionService {
  readonly requests: SessionChatRequest[] = [];
  readonly closeAllCalls: Array<SessionCloseAllOptions | undefined> = [];
  canAcceptNextTurnImpl?: (sessionId: string, messages: SessionChatRequest["messages"], chars?: number) => Promise<boolean>;
  chatOverride?: (req: SessionChatRequest, turn: number) => Promise<SessionChatResponse>;
  closeAllOverride?: (opts?: SessionCloseAllOptions) => Promise<SessionCloseSummary[]>;
  private turnCount = 0;

  async chatCompletion(req: SessionChatRequest): Promise<SessionChatResponse> {
    this.requests.push({ ...req, messages: req.messages.map((m) => ({ ...m })) });
    this.turnCount += 1;
    if (this.chatOverride) return this.chatOverride(req, this.turnCount);
    const content = `Assistant reply #${this.turnCount} for: ${String(req.messages.at(-1)?.content ?? "").slice(0, 60)}`;
    req.onDelta?.(content, "qwen/qwen2.5-14b-instruct");
    return {
      sessionId: req.sessionId,
      channelId: "0x" + "11".repeat(32),
      miner: "5ExMockMiner",
      endpoint: "https://miner.example.org",
      model: "qwen/qwen2.5-14b-instruct",
      content,
      finishReason: "stop",
      promptTokens: 100 * this.turnCount,
      completionTokens: 80,
      turnGn: 10_000n,
      aggregateGn: BigInt(this.turnCount) * 10_000n,
      maxSettleableGn: 500_000n,
      turnsCompleted: this.turnCount,
      rolledOver: false,
      droppedMessages: 0,
    };
  }

  async canAcceptNextTurn(
    sessionId: string,
    currentMessages: SessionChatRequest["messages"],
    estimatedFollowUpChars?: number,
  ): Promise<boolean> {
    if (this.canAcceptNextTurnImpl) {
      return this.canAcceptNextTurnImpl(sessionId, currentMessages, estimatedFollowUpChars);
    }
    return true;
  }

  async closeSession(): Promise<SessionCloseSummary | null> {
    return null;
  }

  async closeAll(opts?: SessionCloseAllOptions): Promise<SessionCloseSummary[]> {
    this.closeAllCalls.push(opts);
    if (this.closeAllOverride) return this.closeAllOverride(opts);
    if (this.turnCount === 0) return [];
    return [
      {
        sessionId: this.requests[0]?.sessionId ?? "run",
        channelId: "0x" + "11".repeat(32),
        miner: "5ExMockMiner",
        turnsCompleted: this.turnCount,
        aggregateGn: BigInt(this.turnCount) * 10_000n,
        status: "settled",
        cooperative: true,
        txHash: "0xsettled001",
      },
    ];
  }

  async listModels(): Promise<string[]> {
    return ["qwen/qwen2.5-14b-instruct"];
  }

  getStats(): SessionManagerStats {
    return {
      activeSessions: 0,
      pendingCloses: 0,
      totalTurns: this.turnCount,
      totalRollovers: 0,
      totalCooperativeCloses: this.closeAllCalls.length,
    };
  }
}

describe("questions", () => {
  it("builds 4-phase turn-targeting prompt with no early-stop sentinel and rejects missing topic+file", () => {
    assert.throws(() => buildQuestionSetPrompt({ turns: 12 }), /--topic or --file/);
    assert.throws(() => buildQuestionSetPrompt({ topic: "Raft", turns: 0 }), /positive integer/);

    const prompt = buildQuestionSetPrompt({
      topic: "Raft vs Paxos consensus trade-offs",
      turns: 15,
      fileExcerpt: "Consensus notes excerpt.",
    });
    assert.match(prompt, /exactly 15 progressive technical user questions/i);
    assert.match(prompt, /Phase 1 \(Turns 1-4\)/);
    assert.match(prompt, /Phase 2 \(Turns 5-9\)/);
    assert.match(prompt, /Phase 3 \(Turns 10-14\)/);
    assert.match(prompt, /Phase 4 \(Turn 15\)/);
    assert.match(prompt, /Consensus notes excerpt\./);
    assert.match(prompt, /Turn 1: \.\.\./);
    assert.match(prompt, /Turn 15: \.\.\./);
    assert.equal(prompt.includes("[SESSION_COMPLETE]"), false, "must never include premature stop sentinel");
  });

  it("parses all 4 question formats, handles preamble/code-fences/BOM/CRLF/Turn 11, rejects binary/empty, and round-trips losslessly", () => {
    // Format A: JSON string[] wrapped in outer markdown fence
    const jsonFenced = "```json\n[\"Question alpha\", \"Question beta\"]\n```";
    assert.deepEqual(parseQuestionsText(jsonFenced), ["Question alpha", "Question beta"]);

    // Format A: JSON { question }[]
    assert.deepEqual(
      parseQuestionsText(JSON.stringify([{ question: "Obj Q1" }, { question: "Obj Q2" }])),
      ["Obj Q1", "Obj Q2"],
    );

    // Format B: `---` blocks with fenced code containing `---`, comments, and AI preamble before Turn 1
    const formatB = [
      "\uFEFFSure! Here are your questions:",
      "",
      "Turn 1: Inspect this config:",
      "```yaml",
      "---",
      "key: value",
      "---",
      "```",
      "",
      "---",
      "",
      "# comment between turns",
      "Question 2: Explain failure recovery.",
      "",
      "---",
      "",
      "第3轮：总结工程检查清单。",
    ].join("\r\n");
    const parsedB = parseQuestionsText(formatB);
    assert.equal(parsedB.length, 3);
    assert.ok(parsedB[0]!.includes("```yaml\n---\nkey: value\n---\n```"), "must not split on --- inside code fence");
    assert.equal(parsedB[1], "Explain failure recovery.");
    assert.equal(parsedB[2], "总结工程检查清单。");

    // Format C: Numbered copy-paste with preamble, multi-line bodies, and indented sub-lists
    const formatC = [
      "Certainly! Below is a 3-turn sequence:",
      "",
      "**1.** Core architecture overview",
      "Include memory layout details.",
      "",
      "**2.** Concurrency edge cases",
      "  1. Sub-bullet stays inside turn 2",
      "",
      "**3.** End-to-end checklist",
    ].join("\n");
    assert.deepEqual(parseQuestionsText(formatC), [
      "Core architecture overview\nInclude memory layout details.",
      "Concurrency edge cases\n  1. Sub-bullet stays inside turn 2",
      "End-to-end checklist",
    ]);

    // Format C: Chinese `1、` and `Q1:`
    assert.deepEqual(parseQuestionsText("导语：\n1、问题一\n2、问题二"), ["问题一", "问题二"]);
    assert.deepEqual(parseQuestionsText("Q1: First?\nQ2: Second?"), ["First?", "Second?"]);

    // Format C: Explicit label-style continuation numbers (Turn 11:, Turn 12:) without `---`
    assert.deepEqual(
      parseQuestionsText("Turn 11: First continuation\nmore detail\nTurn 12: Second continuation"),
      ["First continuation\nmore detail", "Second continuation"],
    );

    // Format D: Plain lines skipping comments and blanks
    assert.deepEqual(parseQuestionsText("# header\n\nLine one?\n# skip\nLine two?\n"), ["Line one?", "Line two?"]);

    // Reject binary & empty
    assert.throws(() => parseQuestionsText("hello\0world"), /binary/);
    assert.throws(() => parseQuestionsText("   \n# only comment\n  "), /No valid questions/);

    // Lossless round-trip via formatQuestionsText (multi-question with code fence + single multi-line question)
    const original = [
      "Walk through lock-free ring buffer memory ordering:\n```cpp\n// --- barrier ---\n---\natomic_thread_fence(memory_order_acq_rel);\n```",
      "1. **Starvation** vs throughput under contention?",
      "Produce an end-to-end verification checklist.",
    ];
    const formatted = formatQuestionsText(original, { topic: "Lock-free ring buffers" });
    assert.deepEqual(parseQuestionsText(formatted), original);

    const singleMultiline = ["Line 1 of single question\nLine 2 of single question"];
    assert.deepEqual(parseQuestionsText(formatQuestionsText(singleMultiline)), singleMultiline);
  });

  it("overrides FLOP_TARGET_TURNS=12 when --questions is provided without explicit --turns", () => {
    assert.equal(resolveRunEffectiveTurns({ envTargetTurns: "12", parsedQuestionsCount: 20 }), 20);
    assert.equal(resolveRunEffectiveTurns({ cliTurns: 8, envTargetTurns: "12", parsedQuestionsCount: 20 }), 8);
    assert.equal(resolveRunEffectiveTurns({ cliTurns: 25, envTargetTurns: "12", parsedQuestionsCount: 20 }), 20);
    assert.equal(resolveRunEffectiveTurns({ envTargetTurns: "12" }), 12);
    assert.equal(resolveRunEffectiveTurns({ cliTurns: 15, envTargetTurns: "12" }), 15);

    const paths = buildDefaultSessionPaths("Raft vs Paxos consensus!", new Date(2026, 4, 1, 9, 5, 3));
    assert.equal(paths.slug, "raft-vs-paxos-consensus");
    assert.equal(paths.questionsPath, "sessions/20260501-090503-raft-vs-paxos-consensus.questions.txt");
    assert.equal(paths.transcriptPath, "sessions/20260501-090503-raft-vs-paxos-consensus.md");
  });

  it("reads text seed files safely (rejects NUL binary, truncates >12,000 chars / >64 KiB)", async () => {
    const dir = await mkdtemp(join(tmpdir(), "flop-agent-seed-"));
    try {
      const binPath = join(dir, "bad.bin");
      await writeFile(binPath, Buffer.from([0x61, 0x00, 0x62]));
      await assert.rejects(() => readTextSeedFile(binPath), /binary/);

      const bigPath = join(dir, "big.txt");
      await writeFile(bigPath, "A".repeat(70_000), "utf8");
      const excerpt = await readTextSeedFile(bigPath);
      assert.ok(excerpt.endsWith("[...truncated]"));
      assert.ok(excerpt.length <= 12_020);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it("runs multi-turn question sessions with Turn-1 --file injection, default allowRollover=false, explicit allowRollover=true, and cooperative close on errors", async () => {
    const dir = await mkdtemp(join(tmpdir(), "flop-agent-run-"));
    try {
      // 1. Default allowRollover=false: Turn-1 injects Reference material, Turn-2 stays clean, stops cleanly on canAcceptNextTurn=false
      const inputFile = join(dir, "raft.questions.txt");
      const originalFileText = "Turn 1: Core election?\n---\nTurn 2: Log safety?\n---\nTurn 3: Snapshots?\n";
      await writeFile(inputFile, originalFileText, "utf8");

      const singleSvc = new MockQuestionSessionService();
      singleSvc.canAcceptNextTurnImpl = async (_sid, msgs) => msgs.length < 4; // Allow 2 turns, stop before turn 3
      const outSingle = join(dir, "single-report.md");

      const singleRes = await runQuestionSession(singleSvc, {
        questions: parseQuestionsText(originalFileText),
        topic: "Raft consensus",
        fileExcerpt: "Raft design notes.",
        outPath: outSingle,
        shutdownWaitMs: 5_000,
      });

      assert.equal(singleRes.turns.length, 2);
      assert.equal(singleRes.stoppedReason, "single_channel_limit");
      assert.equal(singleSvc.requests[0]?.allowRollover, false, "must default allowRollover to false");
      assert.equal(
        String(singleSvc.requests[0]?.messages[0]?.content),
        "Reference material:\n<<<REFERENCE\nRaft design notes.\nREFERENCE>>>\n\nCore election?",
      );
      assert.equal(String(singleSvc.requests[1]?.messages[2]?.content), "Log safety?");
      assert.equal(singleSvc.requests[1]?.messages.length, 3, "turn 2 must carry full prior conversation history");
      assert.equal(singleSvc.closeAllCalls.length, 1);
      assert.equal(singleSvc.closeAllCalls[0]?.maxWaitMs, 5_000);

      // Output report written with 0o600, contains settlement txHash, and input file is untouched
      assert.equal((await stat(outSingle)).mode & 0o777, 0o600);
      const reportMd = await readFile(outSingle, "utf8");
      assert.ok(reportMd.includes("Core election?"));
      assert.ok(reportMd.includes("0xsettled001"));
      assert.equal(await readFile(inputFile, "utf8"), originalFileText, "must never overwrite input questions file");

      // 2. Explicit allowRollover=true skips pre-turn single-channel cutoff and completes all turns
      const multiSvc = new MockQuestionSessionService();
      multiSvc.canAcceptNextTurnImpl = async () => false;
      const multiRes = await runQuestionSession(multiSvc, {
        questions: ["Multi Q1?", "Multi Q2?", "Multi Q3?"],
        allowRollover: true,
        outPath: join(dir, "multi-report.md"),
      });
      assert.equal(multiRes.turns.length, 3);
      assert.equal(multiRes.stoppedReason, "completed");
      assert.equal(multiSvc.requests[0]?.allowRollover, true);
      assert.equal(multiSvc.requests[2]?.messages.length, 5);

      // 3. Reactive SessionRolloverLimitError caught cleanly & settled summary merged from closeAll
      const reactSvc = new MockQuestionSessionService();
      reactSvc.chatOverride = async (req, turn) => {
        if (turn === 2) {
          throw new SessionRolloverLimitError("channel cap reached", {
            sessionId: req.sessionId,
            channelId: "0x" + "33".repeat(32),
            miner: "5ExMockMiner",
            turnsCompleted: 1,
            aggregateGn: 10_000n,
            status: "deferred_cooling",
            cooperative: true,
            remainingBlocks: 5,
          });
        }
        return {
          sessionId: req.sessionId,
          channelId: "0x" + "33".repeat(32),
          miner: "5ExMockMiner",
          endpoint: "https://miner.example.org",
          model: "qwen/qwen2.5-14b-instruct",
          content: "Answer 1",
          finishReason: "stop",
          promptTokens: 50,
          completionTokens: 20,
          turnGn: 10_000n,
          aggregateGn: 10_000n,
          turnsCompleted: 1,
          rolledOver: false,
          droppedMessages: 0,
        };
      };
      reactSvc.closeAllOverride = async () => [
        {
          sessionId: "s-react",
          channelId: "0x" + "33".repeat(32),
          miner: "5ExMockMiner",
          turnsCompleted: 1,
          aggregateGn: 10_000n,
          status: "settled",
          cooperative: true,
          txHash: "0xfinaltx33",
        },
      ];
      const reactRes = await runQuestionSession(reactSvc, {
        questions: ["Q1?", "Q2?"],
        outPath: join(dir, "react-report.md"),
      });
      assert.equal(reactRes.stoppedReason, "single_channel_limit");
      assert.equal(reactRes.turns.length, 1);
      assert.equal(reactRes.closeSummaries[0]?.status, "settled");
      assert.equal(reactRes.closeSummaries[0]?.txHash, "0xfinaltx33");

      // 4. Mid-run error STILL runs cooperative closeAll and saves partial transcript
      const errSvc = new MockQuestionSessionService();
      errSvc.chatOverride = async (req, turn) => {
        if (turn === 2) throw new Error("unexpected miner fault");
        return {
          sessionId: req.sessionId,
          channelId: "0x" + "44".repeat(32),
          miner: "5ExMockMiner",
          endpoint: "https://miner.example.org",
          model: "qwen/qwen2.5-14b-instruct",
          content: "Partial answer 1",
          finishReason: "stop",
          promptTokens: 40,
          completionTokens: 20,
          turnGn: 10_000n,
          aggregateGn: 10_000n,
          turnsCompleted: 1,
          rolledOver: false,
          droppedMessages: 0,
        };
      };
      const errOut = join(dir, "err-report.md");
      await assert.rejects(
        () => runQuestionSession(errSvc, { questions: ["Err Q1?", "Err Q2?"], outPath: errOut }),
        /unexpected miner fault/,
      );
      assert.equal(errSvc.closeAllCalls.length, 1, "must cooperatively close channel on mid-run error");
      assert.ok((await readFile(errOut, "utf8")).includes("Partial answer 1"));
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
