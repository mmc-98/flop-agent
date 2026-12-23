import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { DEFAULT_MAX_CONTEXT_TOKENS, DEFAULT_SAFE_PROMPT_TOKENS } from "../src/context-guard.js";
import {
  DEFAULT_USER_AGENT,
  FailoverCandidateError,
  isPaymentRequiredError,
  isRetryableMinerError,
  parseMaxChannelGn,
  pickMiners,
  selectWithFailover,
} from "../src/discovery.js";

describe("discovery", () => {
  it("queries /api/pick with turns, budget, and User-Agent, preferring recommendedEscrowForTurnsFlop", async () => {
    let seenUrl = "";
    let seenUserAgent = "";

    const mockFetch: typeof fetch = async (input, init) => {
      seenUrl = String(input);
      const headers = new Headers(init?.headers);
      seenUserAgent = headers.get("user-agent") ?? "";
      return new Response(
        JSON.stringify({
          ok: true,
          network: "testnet",
          indexerUrl: "https://indexer.example.org",
          safePromptTokens: 24576,
          maxContextTokens: 32768,
          recommendedEscrowForTurnsFlop: 9.25,
          recommendedMultiTurnEscrowFlop: 7.5,
          recommendedEscrowFlop: 5,
          maxChannelGn: 250507800,
          feeMultiplier: 100,
          primary: {
            miner: "5ExPrimaryMinerAddress111111111111111111111111111",
            endpoint: "https://miner-one.example.org/",
            model: "qwen/qwen2.5-14b-instruct",
            freeSlots: 12,
            maxTurns: 1024,
            ready: true,
          },
          fallbacks: [
            {
              miner: "5ExPrimaryMinerAddress111111111111111111111111111",
              endpoint: "https://miner-one.example.org",
              model: "qwen/qwen2.5-14b-instruct",
            },
            {
              miner: "5ExBackupMinerAddress2222222222222222222222222222",
              endpoint: "https://miner-two.example.org",
              model: "qwen/qwen2.5-14b-instruct",
              freeSlots: 8,
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };

    const result = await pickMiners({
      poolUrl: "https://pool.example.org/api/pick",
      turns: 12,
      budgetFlop: 10,
      fetchImpl: mockFetch,
    });

    assert.equal(seenUrl, "https://pool.example.org/api/pick?turns=12&budget=10");
    assert.equal(seenUserAgent, DEFAULT_USER_AGENT);
    assert.equal(result.source, "pool");
    assert.equal(result.primary.endpoint, "https://miner-one.example.org");
    assert.equal(result.fallbacks.length, 1);
    assert.equal(result.fallbacks[0]?.endpoint, "https://miner-two.example.org");
    assert.equal(result.safePromptTokens, 24576);
    assert.equal(result.maxContextTokens, 32768);
    assert.equal(result.recommendedMultiTurnEscrowFlop, 9.25);
    assert.equal(result.maxChannelGn, "250507800");
    assert.equal(parseMaxChannelGn(result.maxChannelGn), 250507800n);
    assert.doesNotThrow(() => JSON.stringify(result));
    assert.equal(result.indexerUrl, "https://indexer.example.org");
  });

  it("falls back to recommendedMultiTurnEscrowFlop and default context limits when omitted", async () => {
    const mockFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          ok: true,
          recommendedMultiTurnEscrowFlop: 6.5,
          primary: {
            miner: "5ExPrimaryMinerAddress111111111111111111111111111",
            endpoint: "https://miner-one.example.org",
            model: "qwen/qwen2.5-14b-instruct",
          },
          fallbacks: [],
        }),
        { status: 200 },
      );

    const result = await pickMiners({
      poolUrl: "https://pool.example.org/api/pick",
      fetchImpl: mockFetch,
    });

    assert.equal(result.safePromptTokens, DEFAULT_SAFE_PROMPT_TOKENS);
    assert.equal(result.maxContextTokens, DEFAULT_MAX_CONTEXT_TOKENS);
    assert.equal(result.recommendedMultiTurnEscrowFlop, 6.5);
  });

  it("supports direct miner override and rejects insecure non-loopback HTTP endpoints", async () => {
    const direct = await pickMiners({
      direct: {
        miner: "5ExDirectMinerAddress3333333333333333333333333333",
        endpoint: "https://direct-miner.example.org/",
        model: "qwen/qwen2.5-14b-instruct",
        escrowFlop: 6,
      },
    });
    assert.equal(direct.source, "direct");
    assert.equal(direct.primary.endpoint, "https://direct-miner.example.org");
    assert.equal(direct.fallbacks.length, 0);
    assert.equal(direct.recommendedMultiTurnEscrowFlop, 6);

    await assert.rejects(
      () =>
        pickMiners({
          direct: {
            miner: "5ExDirectMinerAddress3333333333333333333333333333",
            endpoint: "http://remote-miner.example.org",
            model: "qwen/qwen2.5-14b-instruct",
          },
        }),
      /HTTPS or loopback HTTP/,
    );
  });

  it("fails over on 429, 503, and FailoverCandidateError, but never on nonRetryable errors", async () => {
    const pick = {
      source: "pool" as const,
      primary: {
        miner: "5ExMinerA",
        endpoint: "https://miner-a.example.org",
        model: "qwen/qwen2.5-14b-instruct",
      },
      fallbacks: [
        {
          miner: "5ExMinerB",
          endpoint: "https://miner-b.example.org",
          model: "qwen/qwen2.5-14b-instruct",
        },
        {
          miner: "5ExMinerC",
          endpoint: "https://miner-c.example.org",
          model: "qwen/qwen2.5-14b-instruct",
        },
      ],
      safePromptTokens: DEFAULT_SAFE_PROMPT_TOKENS,
      maxContextTokens: DEFAULT_MAX_CONTEXT_TOKENS,
      recommendedMultiTurnEscrowFlop: 5,
    };

    const tried: string[] = [];
    const failovers: string[] = [];
    const selected = await selectWithFailover(
      pick,
      async (candidate) => {
        tried.push(candidate.endpoint);
        if (candidate.endpoint.includes("miner-a")) {
          throw new FailoverCandidateError("pre-open probe: miner not ready");
        }
        if (candidate.endpoint.includes("miner-b")) {
          throw new Error("https://miner-b.example.org/session/turn → 503 service unavailable");
        }
        return "ok-from-c";
      },
      (from, _err, to) => failovers.push(`${from.endpoint}->${to.endpoint}`),
    );

    assert.equal(selected.value, "ok-from-c");
    assert.equal(selected.candidate.endpoint, "https://miner-c.example.org");
    assert.deepEqual(tried, [
      "https://miner-a.example.org",
      "https://miner-b.example.org",
      "https://miner-c.example.org",
    ]);
    assert.equal(failovers.length, 2);

    // Non-retryable post-open error must NEVER fail over even if message mentions 503.
    let attempts = 0;
    await assert.rejects(
      () =>
        selectWithFailover(pick, async () => {
          attempts += 1;
          throw Object.assign(new Error("post-open handshake → 503"), { nonRetryable: true });
        }),
      /post-open handshake/,
    );
    assert.equal(attempts, 1);
  });

  it("classifies 402 payment errors vs 429/503/failover retryable errors accurately", () => {
    assert.equal(isPaymentRequiredError(new Error("https://m.example/session/turn → 402 escrow exhausted")), true);
    assert.equal(isPaymentRequiredError(new Error("turn tariff exceeds escrow")), true);
    assert.equal(isPaymentRequiredError(new Error("https://m.example/session/turn → 503 busy")), false);

    assert.equal(isRetryableMinerError(new FailoverCandidateError("no offer")), true);
    assert.equal(isRetryableMinerError(new Error("https://m.example/session/turn → 429 busy")), true);
    assert.equal(isRetryableMinerError(new Error("https://m.example/session/turn → 503 busy")), true);
    assert.equal(isRetryableMinerError(Object.assign(new Error("HTTP 503"), { nonRetryable: true })), false);
    assert.equal(isRetryableMinerError(new Error("https://m.example/session/turn → 400 bad request")), false);
  });
});
