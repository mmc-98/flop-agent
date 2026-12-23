import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { randomAsU8a } from "@polkadot/util-crypto";
import { computeChannel } from "@flop-labs/sdk";
import {
  DeferredCloseQueue,
  FlopSessionManager,
  SessionRolloverLimitError,
  computeMaxSettleableGn,
  createAuthedMinerFetch,
  estimateNextTurnGn,
  evaluateCoolingStatus,
  isChannelNearExpiry,
  loadSignerFromConfig,
  modelSlugMatches,
  resolveEffectiveCap,
  sortCandidateOffers,
  wouldExceedMaxSettleableGn,
  type SessionCloseSummary,
} from "../src/session-manager.js";

describe("session-manager", () => {
  it("validates options, initializes clean stats with pendingCloses, and blocks chatCompletion after closeAll", async () => {
    assert.throws(
      () => new FlopSessionManager({ maxFeeMultiplierRaw: -1n }),
      /maxFeeMultiplierRaw must be a non-negative bigint/,
    );
    assert.throws(
      () => new FlopSessionManager({ maxActiveSessions: 0 }),
      /maxActiveSessions must be a positive safe integer/,
    );

    const manager = new FlopSessionManager({
      maxFeeMultiplierRaw: computeChannel.parseFeeMultiplierDecimal("0", "maxFeeMultiplier", { allowZero: true }),
      idleTimeoutMs: 60_000,
      shutdownWaitMs: 0,
      maxActiveSessions: 8,
    });
    assert.deepEqual(manager.getStats(), {
      activeSessions: 0,
      pendingCloses: 0,
      totalTurns: 0,
      totalRollovers: 0,
      totalCooperativeCloses: 0,
    });
    assert.equal(await manager.closeSession("nonexistent-session"), null);

    const closed = await manager.closeAll();
    assert.deepEqual(closed, []);

    await assert.rejects(
      () => manager.chatCompletion({ sessionId: "s1", messages: [{ role: "user", content: "hi" }] }),
      /shutting down/,
    );
  });

  it("loads an sr25519 signer via dev URI and refuses missing signer config cleanly", async () => {
    await assert.rejects(() => loadSignerFromConfig({}), /Wallet signer required/);
    const pair = await loadSignerFromConfig({ signerUri: "//Alice" });
    assert.equal(pair.type, "sr25519");
    assert.ok(pair.address.startsWith("5"));
  });

  it("refreshes x-flop-session-challenge on a single 401 HTTP request and re-signs only that request", async () => {
    await computeChannel.ready();
    const sessionKey = computeChannel.SessionKey.fromSeed(randomAsU8a(32));
    const channelId = randomAsU8a(32);
    const seenSignatures: string[] = [];
    const seenChallenges: string[] = [];
    let calls = 0;

    const mockFetch: typeof fetch = async (_input, init) => {
      calls += 1;
      const headers = new Headers(init?.headers);
      seenSignatures.push(headers.get("x-flop-signature") ?? "");
      seenChallenges.push(headers.get("x-flop-challenge") ?? "");
      if (calls === 1) {
        return new Response("stale challenge", {
          status: 401,
          headers: { "x-flop-session-challenge": "b".repeat(64) },
        });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const { requestHeaders, authFetch } = createAuthedMinerFetch({
      endpoint: "https://miner.example.org",
      channelId,
      sessionKey,
      baseHeaders: { "User-Agent": "flop-agent/0.1.0" },
      initialChallenge: "a".repeat(64),
      fetchImpl: mockFetch,
    });

    const body = JSON.stringify({ hello: "world" });
    const res = await authFetch("https://miner.example.org/session/ack", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...requestHeaders("POST", "/session/ack", body) },
      body,
    });

    assert.equal(res.status, 200);
    assert.equal(calls, 2);
    assert.equal(seenChallenges[0], "a".repeat(64));
    assert.equal(seenChallenges[1], "b".repeat(64));
    assert.ok(seenSignatures[0] && seenSignatures[1]);
    assert.notEqual(seenSignatures[0], seenSignatures[1], "second attempt must be re-signed with refreshed challenge");
  });

  it("deducts settlement margin in computeMaxSettleableGn and scales sudden 27k prompts via maxObservedGnPerToken", () => {
    // 600 blocks -> margin = 45 -> effective = 555 blocks
    assert.equal(computeMaxSettleableGn(400_000n, 350_000n, 600n), 350_000n * 555n);
    assert.equal(computeMaxSettleableGn(400_000n, null, 600n), 400_000n * 555n);
    assert.equal(computeMaxSettleableGn(null, null, 600n, 180_000_000n), (180_000_000n * 555n) / 600n);
    // Short channel <= 45 blocks -> margin = maxDuration / 10 (40 -> 4 -> 36 effective)
    assert.equal(computeMaxSettleableGn(100_000n, 100_000n, 40n), 100_000n * 36n);
    assert.equal(computeMaxSettleableGn(null, null, 600n), null);

    // Exact ModelArch path
    const exact = estimateNextTurnGn({
      modelArch: computeChannel.LLAMA3_8B,
      promptTokens: 4096,
      maxCompletionTokens: 512,
      maxObservedTurnGn: 0n,
    });
    assert.equal(exact, computeChannel.measuredGn(computeChannel.LLAMA3_8B, 4096n, 512n));

    // Short greeting (turn 1: 500 G_n at 30 G_n/token) followed by sudden 27k prompt + 2048 completion
    const suddenLongTurn = estimateNextTurnGn({
      modelArch: null,
      promptTokens: 27_000,
      maxCompletionTokens: 2048,
      maxObservedTurnGn: 500n,
      maxObservedGnPerToken: 30n,
    });
    const expectedRateScaled = (30n * 29_048n * 145n + 99n) / 100n;
    assert.equal(suddenLongTurn, expectedRateScaled);
    assert.ok(suddenLongTurn > 1_200_000n, "must scale up for 27k prompt instead of 1.15x of greeting");
    assert.equal(wouldExceedMaxSettleableGn(500n, suddenLongTurn, 1_000_000n, 1), true);
    assert.equal(wouldExceedMaxSettleableGn(500n, suddenLongTurn, 1_000_000n, 0), false);
  });

  it("never falls back to snapshotCap on expired calibration lease and marks authored-anchor overflow unrecoverable", () => {
    // RPC queried and miner calibration lease expired -> 0n (NOT snapshotCap)
    assert.equal(resolveEffectiveCap(400_000n, { queried: true, currentCap: null }), 0n);
    // RPC queried and active -> min(snap, cur)
    assert.equal(resolveEffectiveCap(400_000n, { queried: true, currentCap: 320_000n }), 320_000n);
    // RPC / storage unavailable -> fallback to snapshotCap
    assert.equal(resolveEffectiveCap(400_000n, { queried: false, currentCap: null }), 400_000n);

    // authoredOpenedAtBlock + requiredBlocks > endBlock is unrecoverable (even at endBlock - 5, allowed stays false!)
    const unrec = evaluateCoolingStatus({
      aggregateGn: 5_900_000n,
      cap: 10_000n, // requiredBlocks = 590
      currentBlock: 1595n, // endBlock - 5
      openedAtBlock: 1000n,
      authoredOpenedAtBlock: 1020n, // 1020 + 590 = 1610 > endBlock 1600
      maxDurationBlocks: 600n,
    });
    assert.equal(unrec.allowed, false);
    assert.equal(unrec.unrecoverable, true);
    assert.equal(unrec.expired, false);

    // Still cooling even at endBlock - 5 when requiredBlocks > elapsed: allowed MUST remain false
    const stillCoolingNearEnd = evaluateCoolingStatus({
      aggregateGn: 5_980_000n,
      cap: 10_000n, // requiredBlocks = 598
      currentBlock: 1595n, // elapsed = 595 < 598
      openedAtBlock: 1000n,
      authoredOpenedAtBlock: 1000n,
      maxDurationBlocks: 600n,
    });
    assert.equal(stillCoolingNearEnd.allowed, false);
    assert.equal(stillCoolingNearEnd.unrecoverable, false);
    assert.equal(stillCoolingNearEnd.remainingBlocks, 3n);
  });

  it("sweeps DeferredCloseQueue concurrently without head-of-line blocking or duplicate inFlight execution", async () => {
    assert.equal(isChannelNearExpiry(1600n, 1554n, 45n), false);
    assert.equal(isChannelNearExpiry(1600n, 1555n, 45n), true);

    const queue = new DeferredCloseQueue<{
      channelIdHex: string;
      sessionId: string;
      miner: string;
      turnsCompleted: number;
      aggregateGn: bigint;
      endBlock: bigint;
    }>();
    queue.enqueue({ channelIdHex: "0xslow", sessionId: "s-slow", miner: "5ExM", turnsCompleted: 2, aggregateGn: 200n, endBlock: 1600n }, 10n);
    queue.enqueue({ channelIdHex: "0xfast", sessionId: "s-fast", miner: "5ExM", turnsCompleted: 2, aggregateGn: 200n, endBlock: 1600n }, 0n);

    let releaseSlow!: () => void;
    const slowGate = new Promise<void>((resolve) => { releaseSlow = resolve; });
    let slowCalls = 0;
    let fastCalls = 0;

    // Kick off first sweep where 0xslow hangs while 0xfast completes immediately
    const sweep1 = queue.sweep(async (item) => {
      if (item.channelIdHex === "0xslow") {
        slowCalls += 1;
        await slowGate;
        return { done: true };
      }
      fastCalls += 1;
      return { done: true };
    });

    // Wait a tick so both handlers enter, then enqueue 0xfast2 and trigger a concurrent sweep2
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(fastCalls, 1);
    assert.equal(slowCalls, 1);

    queue.enqueue({ channelIdHex: "0xfast2", sessionId: "s-fast2", miner: "5ExM", turnsCompleted: 1, aggregateGn: 100n, endBlock: 1600n }, 0n);
    const done2 = await queue.sweep(async (item) => {
      assert.notEqual(item.channelIdHex, "0xslow", "inFlight slow channel must be skipped by concurrent sweep");
      return { done: true };
    });
    assert.equal(done2, 1);
    assert.equal(slowCalls, 1, "slow channel must not be invoked twice while inFlight");

    releaseSlow();
    const done1 = await sweep1;
    assert.equal(done1, 2);
    assert.equal(queue.size, 0);
  });

  it("matches full and short case-insensitive model slugs and prioritizes wider maxDuration offers", () => {
    assert.equal(modelSlugMatches("qwen/qwen2.5-14b-instruct", "qwen/qwen2.5-14b-instruct"), true);
    assert.equal(modelSlugMatches("qwen/qwen2.5-14b-instruct", "Qwen/Qwen2.5-14B-Instruct"), true);
    assert.equal(modelSlugMatches("qwen/qwen2.5-14b-instruct", "qwen2.5-14b-instruct"), true);
    assert.equal(modelSlugMatches("qwen/qwen2.5-14b-instruct", "Qwen2.5-14B-Instruct"), true);
    assert.equal(modelSlugMatches("qwen/qwen2.5-14b-instruct", "llama-3-8b"), false);

    const mk = (maxDuration: bigint, maxTurns: number, minEscrow: bigint): computeChannel.SignedSessionOffer => ({
      minerSignature: new Uint8Array(64),
      offer: {
        miner: "5ExMiner",
        modelHash: new Uint8Array(32),
        precision: 2,
        enclaveKey: new Uint8Array(32),
        minEscrow,
        maxTurns,
        maxDuration,
        reattestEvery: 1,
        capacityHint: 1,
        expiry: 9999n,
        nonce: 1n,
      },
    });
    const shortHighTurns = mk(600n, 1024, 5n);
    const wideTurns = mk(1800n, 64, 5n);
    const wideTooFewTurns = mk(3600n, 4, 5n);

    const sorted = sortCandidateOffers([shortHighTurns, wideTooFewTurns, wideTurns], 12);
    assert.equal(sorted[0]?.offer.maxDuration, 1800n);
    assert.equal(sorted[1]?.offer.maxDuration, 600n);
  });

  it("enforces canAcceptNextTurn and allowRollover=false (zero 2nd-channel open, turn-1 failover preserved)", async () => {
    const manager = new FlopSessionManager({ idleTimeoutMs: 60_000, shutdownWaitMs: 0 });
    const internal = manager as unknown as Record<string, any>;

    // Nonexistent session can always accept a turn.
    assert.equal(await manager.canAcceptNextTurn("fresh-session", []), true);

    const makeMockChannel = (overrides: Record<string, unknown> = {}) => ({
      sessionId: "s-single",
      channelId: new Uint8Array(32).fill(7),
      channelIdHex: "0x" + "07".repeat(32),
      miner: "5ExMinerA",
      endpoint: "https://miner-a.example.org",
      model: "qwen/qwen2.5-14b-instruct",
      session: {
        turnsVerified: () => (overrides.turnsCompleted as number | undefined) ?? 2,
        aggregateGn: () => (overrides.aggregateGn as bigint | undefined) ?? 900_000n,
      },
      baseHeaders: {},
      requestHeaders: () => ({}),
      authFetch: fetch,
      structuredChatOnly: false,
      escrowRaw: 1_000_000_000_000n,
      basePerTurn: 0n,
      pricePerGn: 1n,
      openedAtBlock: 1000n,
      authoredOpenedAtBlock: 1000n,
      maxDurationBlocks: 600n,
      snapshotCap: 10_000n,
      maxSettleableGn: 1_000_000n,
      modelArch: null,
      maxTurns: 10,
      safePromptTokens: 24576,
      maxContextTokens: 32768,
      turnsCompleted: 2,
      maxObservedTurnGn: 200_000n,
      maxObservedGnPerToken: 100n,
      lastActiveAtMs: Date.now(),
      ...overrides,
    });

    // Proactive limit: aggregateGn (900k) + estNextGn (>200k) > maxSettleableGn (1M)
    const chProactive = makeMockChannel();
    internal.sessions.set("s-single", chProactive);
    assert.equal(await manager.canAcceptNextTurn("s-single", [{ role: "user", content: "q1" }]), false);

    let openCalls = 0;
    let closeCalls = 0;
    internal.openChannelForSession = async () => {
      openCalls += 1;
      return makeMockChannel({ channelIdHex: "0xsecond", turnsCompleted: 0 });
    };
    internal.closeManaged = async (ch: { sessionId: string; channelIdHex: string; miner: string; turnsCompleted: number }): Promise<SessionCloseSummary> => {
      closeCalls += 1;
      return {
        sessionId: ch.sessionId,
        channelId: ch.channelIdHex,
        miner: ch.miner,
        turnsCompleted: ch.turnsCompleted,
        aggregateGn: 900_000n,
        status: "settled",
        cooperative: true,
        txHash: "0xproactiveclose",
      };
    };

    await assert.rejects(
      () =>
        manager.chatCompletion({
          sessionId: "s-single",
          messages: [{ role: "user", content: "next turn" }],
          allowRollover: false,
        }),
      (err: unknown) => {
        assert.ok(err instanceof SessionRolloverLimitError);
        assert.equal(err.closeSummary.status, "settled");
        assert.equal(err.closeSummary.txHash, "0xproactiveclose");
        return true;
      },
    );
    assert.equal(openCalls, 0, "must never open a 2nd channel when allowRollover=false");
    assert.equal(closeCalls, 1);
    assert.equal(manager.getStats().totalRollovers, 0);
    assert.equal(manager.getStats().activeSessions, 0);

    // Reactive 402 limit with turnsCompleted > 0 and allowRollover=false: close & throw, zero 2nd open.
    const chReactive = makeMockChannel({
      sessionId: "s-reactive",
      maxSettleableGn: 50_000_000n,
      turnsCompleted: 3,
      session: { turnsVerified: () => 3, aggregateGn: () => 500_000n },
    });
    internal.sessions.set("s-reactive", chReactive);
    internal.executeTurn = async () => {
      throw Object.assign(new Error("turn tariff exceeds escrow"), { status: 402, code: "CHANNEL_ROLLOVER_REQUIRED" });
    };

    await assert.rejects(
      () =>
        manager.chatCompletion({
          sessionId: "s-reactive",
          messages: [{ role: "user", content: "turn 4" }],
          allowRollover: false,
        }),
      (err: unknown) => {
        assert.ok(err instanceof SessionRolloverLimitError);
        assert.equal(err.closeSummary.turnsCompleted, 3);
        return true;
      },
    );
    assert.equal(openCalls, 0, "reactive rollover must not open a 2nd channel when allowRollover=false");
    assert.equal(manager.getStats().totalRollovers, 0);

    // Turn-1 pre-first-response 503 with turnsCompleted === 0 MUST still fail over even when allowRollover=false.
    const chTurn1 = makeMockChannel({
      sessionId: "s-turn1",
      turnsCompleted: 0,
      maxSettleableGn: 50_000_000n,
      session: { turnsVerified: () => 0, aggregateGn: () => 0n },
    });
    internal.sessions.set("s-turn1", chTurn1);
    let execCount = 0;
    internal.executeTurn = async (ch: { channelIdHex: string }) => {
      execCount += 1;
      if (execCount === 1) {
        throw Object.assign(new Error("HTTP 503 busy"), { status: 503 });
      }
      return {
        sessionId: "s-turn1",
        channelId: ch.channelIdHex,
        miner: "5ExMinerB",
        endpoint: "https://miner-b.example.org",
        model: "qwen/qwen2.5-14b-instruct",
        content: "recovered turn 1",
        finishReason: "stop",
        promptTokens: 20,
        completionTokens: 10,
        turnGn: 100n,
        aggregateGn: 100n,
        turnsCompleted: 1,
        rolledOver: true,
        droppedMessages: 0,
      };
    };

    const recovered = await manager.chatCompletion({
      sessionId: "s-turn1",
      messages: [{ role: "user", content: "first turn" }],
      allowRollover: false,
    });
    assert.equal(recovered.content, "recovered turn 1");
    assert.equal(openCalls, 1, "turn-1 pre-first-response failure must still fail over");

    await manager.closeAll({ maxWaitMs: 0 });
  });

  it("closeAll({ maxWaitMs, signal }) overwrites deferred_cooling with final settled status + txHash and respects abort", async () => {
    const manager = new FlopSessionManager({ idleTimeoutMs: 60_000, shutdownWaitMs: 0 });
    const internal = manager as unknown as Record<string, any>;

    const chHex = "0x" + "ab".repeat(32);
    const mockCh = {
      sessionId: "s-cool",
      channelId: new Uint8Array(32).fill(0xab),
      channelIdHex: chHex,
      miner: "5ExMinerCool",
      endpoint: "https://miner-cool.example.org",
      model: "qwen/qwen2.5-14b-instruct",
      session: {
        turnsVerified: () => 4,
        aggregateGn: () => 400_000n,
      },
      openedAtBlock: 1000n,
      authoredOpenedAtBlock: 1000n,
      maxDurationBlocks: 600n,
      snapshotCap: 10_000n,
      lastActiveAtMs: Date.now(),
    };
    internal.sessions.set("s-cool", mockCh);

    let inspectCalls = 0;
    internal.inspectCloseEligibility = async () => {
      inspectCalls += 1;
      if (inspectCalls <= 2) {
        return {
          alreadyClosed: false,
          currentBlock: 1010n,
          cooling: {
            allowed: false,
            expired: false,
            unrecoverable: false,
            requiredBlocks: 40n,
            elapsedBlocks: 10n,
            remainingBlocks: 30n,
            endBlock: 1600n,
          },
        };
      }
      return {
        alreadyClosed: false,
        currentBlock: 1045n,
        cooling: {
          allowed: true,
          expired: false,
          unrecoverable: false,
          requiredBlocks: 40n,
          elapsedBlocks: 45n,
          remainingBlocks: 0n,
          endBlock: 1600n,
        },
      };
    };

    internal.submitCooperativeCloseNow = async (): Promise<SessionCloseSummary> => ({
      sessionId: "s-cool",
      channelId: chHex,
      miner: "5ExMinerCool",
      turnsCompleted: 4,
      aggregateGn: 400_000n,
      status: "settled",
      cooperative: true,
      txHash: "0xsettledtx999",
    });

    // closeAll overrides shutdownWaitMs=0 with opts.maxWaitMs and writes back final settled summary!
    const summaries = await manager.closeAll({ maxWaitMs: 1_500 });
    assert.equal(summaries.length, 1);
    assert.equal(summaries[0]?.channelId, chHex);
    assert.equal(summaries[0]?.status, "settled");
    assert.equal(summaries[0]?.txHash, "0xsettledtx999");
    assert.equal(manager.getStats().pendingCloses, 0);

    // Separate manager: verify AbortSignal immediately aborts cooling wait without calling force_settle.
    const manager2 = new FlopSessionManager({ idleTimeoutMs: 60_000, shutdownWaitMs: 30_000 });
    const internal2 = manager2 as unknown as Record<string, any>;
    internal2.sessions.set("s-abort", { ...mockCh, sessionId: "s-abort", channelIdHex: "0x" + "cd".repeat(32) });
    internal2.inspectCloseEligibility = async () => ({
      alreadyClosed: false,
      currentBlock: 1010n,
      cooling: {
        allowed: false,
        expired: false,
        unrecoverable: false,
        requiredBlocks: 100n,
        elapsedBlocks: 10n,
        remainingBlocks: 90n,
        endBlock: 1600n,
      },
    });
    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error("2nd ctrl-c")), 80);
    const t0 = Date.now();
    const abortedSummaries = await manager2.closeAll({ maxWaitMs: 10_000, signal: ac.signal });
    const elapsedMs = Date.now() - t0;
    assert.ok(elapsedMs < 1_000, `closeAll should exit promptly on abort, took ${elapsedMs}ms`);
    assert.equal(abortedSummaries.length, 1);
    assert.equal(abortedSummaries[0]?.status, "deferred_cooling");
    assert.equal(abortedSummaries[0]?.cooperative, true);

    // Separate manager: channel settled by background timer BEFORE closeAll() must still be returned from settledPendingCloses!
    const manager3 = new FlopSessionManager({ idleTimeoutMs: 60_000, shutdownWaitMs: 0 });
    const internal3 = manager3 as unknown as Record<string, any>;
    const bgChHex = "0x" + "ef".repeat(32);
    internal3.settledPendingCloses.set(bgChHex, {
      sessionId: "s-bg-settled",
      channelId: bgChHex,
      miner: "5ExMinerBg",
      turnsCompleted: 6,
      aggregateGn: 600_000n,
      status: "settled",
      cooperative: true,
      txHash: "0xbgsettled888",
    });
    const bgSummaries = await manager3.closeAll({ maxWaitMs: 0 });
    assert.equal(bgSummaries.length, 1);
    assert.equal(bgSummaries[0]?.channelId, bgChHex);
    assert.equal(bgSummaries[0]?.status, "settled");
    assert.equal(bgSummaries[0]?.txHash, "0xbgsettled888");
  });
});
