#!/usr/bin/env node
import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import { parseArgs } from "node:util";
import { computeChannel } from "@flop-labs/sdk";
import type { ChatMessage } from "./context-guard.js";
import { DEFAULT_POOL_PICK_URL, pickMiners, type DirectMinerConfig } from "./discovery.js";
import {
  buildDefaultSessionPaths,
  buildQuestionSetPrompt,
  parseQuestionsText,
  readTextSeedFile,
  resolveRunEffectiveTurns,
  runQuestionSession,
} from "./questions.js";
import { parseBindAddress, startOpenAIServer } from "./openai-server.js";
import { FlopSessionManager, type SessionCloseSummary } from "./session-manager.js";

function loadOptionalDotEnv(): void {
  if (!existsSync(".env")) return;
  for (const raw of readFileSync(".env", "utf8").split(/\r?\n/)) {
    const line = raw.trim();
    const eq = line.indexOf("=");
    if (!line || line.startsWith("#") || eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim().replace(/^(['"])(.*)\1$/, "$2");
    if (key && process.env[key] === undefined) process.env[key] = val;
  }
}

const posInt = (raw: string | undefined, name: string): number | undefined => {
  if (!raw) return undefined;
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n <= 0) throw new Error(`${name} must be a positive integer`);
  return n;
};

const posNum = (raw: string | undefined, name: string): number | undefined => {
  if (!raw) return undefined;
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) throw new Error(`${name} must be a positive number`);
  return n;
};

function directConfig(v: Record<string, string | boolean | undefined>): DirectMinerConfig | undefined {
  const [miner, endpoint, model] = [v.miner as string | undefined, v.endpoint as string | undefined, v.model as string | undefined];
  if (!miner && !endpoint && !model) return undefined;
  if (!miner || !endpoint || !model) throw new Error("Direct miner mode requires --miner, --endpoint, and --model");
  return { miner, endpoint, model, indexerUrl: (v["indexer-url"] as string | undefined) ?? process.env.FLOP_INDEXER_URL };
}

const fmtClose = (s: SessionCloseSummary) =>
  `session=${s.sessionId} channel=${s.channelId} turns=${s.turnsCompleted} aggregateGn=${s.aggregateGn} status=${s.status}${s.remainingBlocks !== undefined ? ` remainingBlocks=${s.remainingBlocks}` : ""}${s.txHash ? ` tx=${s.txHash}` : ""}`;

function buildManager(
  v: Record<string, string | boolean | undefined>,
  prefix: string,
  overrides?: { targetTurns?: number; shutdownWaitMs?: number },
): { manager: FlopSessionManager; idleSec: number } {
  const idleSec = posInt((v["idle-timeout"] as string | undefined) ?? process.env.FLOP_IDLE_TIMEOUT_SEC ?? "300", "idle-timeout")!;
  const shutdownWaitSec = posInt(process.env.FLOP_SHUTDOWN_WAIT_SEC, "FLOP_SHUTDOWN_WAIT_SEC");
  const shutdownWaitMs = overrides?.shutdownWaitMs ?? (shutdownWaitSec !== undefined ? shutdownWaitSec * 1000 : undefined);
  const targetTurns =
    overrides?.targetTurns ??
    posInt((v.turns as string | undefined) ?? process.env.FLOP_TARGET_TURNS ?? "12", "turns");
  const manager = new FlopSessionManager({
    rpcUrl: v.rpc as string | undefined,
    poolUrl: v["pool-url"] as string | undefined,
    direct: directConfig(v),
    targetTurns,
    budgetFlop: posNum(v.budget as string | undefined, "budget"),
    idleTimeoutMs: idleSec * 1000,
    ...(shutdownWaitMs !== undefined ? { shutdownWaitMs } : {}),
    maxFeeMultiplierRaw: computeChannel.parseFeeMultiplierDecimal(
      (v["max-fee-multiplier"] as string | undefined) ?? process.env.FLOP_MAX_FEE_MULTIPLIER ?? "0",
      "maxFeeMultiplier",
      { allowZero: true },
    ),
    onLog: (msg) => console.error(`[${prefix}] ${msg}`),
  });
  return { manager, idleSec };
}

async function runPick(v: Record<string, string | boolean | undefined>): Promise<void> {
  const turns = posInt((v.turns as string | undefined) ?? process.env.FLOP_TARGET_TURNS ?? "12", "turns");
  const res = await pickMiners({ poolUrl: v["pool-url"] as string | undefined, turns, budgetFlop: posNum(v.budget as string | undefined, "budget"), direct: directConfig(v) });
  if (v.json) return console.log(JSON.stringify(res, null, 2));
  console.log(`Source:           ${res.source}${res.network ? ` (${res.network})` : ""}`);
  console.log(`Primary Miner:    ${res.primary.name ? `${res.primary.name} ` : ""}${res.primary.miner}`);
  console.log(`Endpoint:         ${res.primary.endpoint}`);
  console.log(`Model:            ${res.primary.model}${res.primary.precision ? ` (${res.primary.precision})` : ""}`);
  if (res.primary.freeSlots !== undefined) console.log(`Capacity:         ${res.primary.freeSlots}/${res.primary.maxSlots ?? "?"} free slots`);
  console.log(`Context Guard:    safePromptTokens=${res.safePromptTokens}, maxContextTokens=${res.maxContextTokens}`);
  console.log(`Recommended Cost: ${res.recommendedMultiTurnEscrowFlop} FLOP (turns=${turns ?? "auto"})`);
  if (res.maxChannelGn) console.log(`Max Channel Gn:   ${res.maxChannelGn}`);
  if (res.indexerUrl) console.log(`Indexer URL:      ${res.indexerUrl}`);
  if (res.fallbacks.length > 0) {
    console.log(`Fallbacks (${res.fallbacks.length}):`);
    for (const fb of res.fallbacks) console.log(`  - ${fb.endpoint} (${fb.model}, freeSlots=${fb.freeSlots ?? "?"})`);
  }
}

async function runServe(v: Record<string, string | boolean | undefined>): Promise<void> {
  const { host, port } = parseBindAddress((v.bind as string | undefined) ?? process.env.FLOP_AGENT_BIND ?? "127.0.0.1:8787");
  const { manager, idleSec } = buildManager(v, "flop-agent");
  const started = await startOpenAIServer(manager, { host, port, allowPublicBind: v["allow-public-bind"] === true });
  console.log(`flop-agent listening on ${started.url} (OpenAI base: ${started.url}/v1, idle close: ${idleSec}s)`);

  let stopping = false;
  const shutdown = async (sig: string) => {
    if (stopping) return;
    stopping = true;
    console.error(`\n[flop-agent] ${sig}: settling active channels cooperatively...`);
    await started.close().catch(() => undefined);
    for (const s of await manager.closeAll()) console.error(`[flop-agent] ${fmtClose(s)}`);
    process.exit(0);
  };
  process.on("SIGINT", () => void shutdown("SIGINT"));
  process.on("SIGTERM", () => void shutdown("SIGTERM"));
}

async function runChat(v: Record<string, string | boolean | undefined>): Promise<void> {
  const { manager } = buildManager(v, "session");
  const sessionId = `cli-${Date.now()}`;
  const messages: ChatMessage[] = typeof v.system === "string" && v.system.trim() ? [{ role: "system", content: v.system.trim() }] : [];
  const rl = createInterface({ input, output });
  let closed = false;
  const settleAndExit = async () => {
    if (closed) return;
    closed = true;
    rl.close();
    const summaries = await manager.closeAll();
    if (summaries.length > 0) {
      console.log("\nSettlement summary:");
      for (const s of summaries) console.log(`  ${fmtClose(s)}`);
    }
    process.exit(0);
  };
  process.on("SIGINT", () => void settleAndExit());
  process.on("SIGTERM", () => void settleAndExit());

  console.log("Interactive FLOP multi-turn chat. Commands: /close, /stats, /exit");
  for (;;) {
    let line: string;
    try { line = await rl.question("\nyou> "); } catch { break; }
    const text = line.trim();
    if (!text) continue;
    if (text === "/exit" || text === "/quit") break;
    if (text === "/stats") { console.log(JSON.stringify(manager.getStats())); continue; }
    if (text === "/close") {
      const s = await manager.closeSession(sessionId);
      console.log(s ? `Settled: ${fmtClose(s)}` : "No open channel for this session.");
      messages.splice(messages[0]?.role === "system" ? 1 : 0);
      continue;
    }
    messages.push({ role: "user", content: text });
    process.stdout.write("assistant> ");
    let streamed = false;
    try {
      const res = await manager.chatCompletion({ sessionId, messages, onDelta: (d) => { streamed = true; process.stdout.write(d); } });
      if (!streamed) process.stdout.write(res.content);
      process.stdout.write(`\n[turn=${res.turnsCompleted} gn=${res.aggregateGn} channel=${res.channelId.slice(0, 14)}...${res.rolledOver ? " rollover" : ""}]\n`);
      messages.push({ role: "assistant", content: res.content });
    } catch (e) {
      messages.pop();
      console.error(`\nError: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  await settleAndExit();
}

async function runPrompt(v: Record<string, string | boolean | undefined>): Promise<void> {
  const topic = typeof v.topic === "string" && v.topic.trim() ? v.topic.trim() : undefined;
  const filePath = typeof v.file === "string" && v.file.trim() ? v.file.trim() : undefined;
  const cliTurns = posInt(v.turns as string | undefined, "turns");
  const fileExcerpt = filePath ? await readTextSeedFile(filePath) : undefined;

  if (!topic && !fileExcerpt) {
    throw new Error("prompt requires --topic \"<topic>\" or --file <path>");
  }

  const turns = resolveRunEffectiveTurns({ cliTurns, envTargetTurns: process.env.FLOP_TARGET_TURNS });
  console.log(buildQuestionSetPrompt({ topic, turns, fileExcerpt }));

  const { slug } = buildDefaultSessionPaths(topic ?? filePath ?? "session");
  console.error(
    `\n[prompt] Paste above into your AI chat (ChatGPT / Claude / Gemini / DeepSeek / Qwen), save the reply to ./sessions/${slug}.questions.txt, then run: flop-agent run --questions ./sessions/${slug}.questions.txt`,
  );
}

async function runQuestions(v: Record<string, string | boolean | undefined>): Promise<void> {
  const questionsPath = typeof v.questions === "string" && v.questions.trim() ? v.questions.trim() : undefined;
  if (!questionsPath) {
    throw new Error("run requires --questions <file>");
  }
  const topic = typeof v.topic === "string" && v.topic.trim() ? v.topic.trim() : undefined;
  const filePath = typeof v.file === "string" && v.file.trim() ? v.file.trim() : undefined;
  const cliTurns = posInt(v.turns as string | undefined, "turns");
  const systemPrompt = typeof v.system === "string" && v.system.trim() ? v.system.trim() : undefined;
  const allowRollover = v["allow-rollover"] === true && v["single-channel"] !== true && v["no-rollover"] !== true;

  const rawBuf = await readFile(questionsPath);
  if (rawBuf.includes(0)) {
    throw new Error(`Questions file "${questionsPath}" appears to be binary (contains NUL bytes)`);
  }
  const parsedQuestions = parseQuestionsText(rawBuf.toString("utf8"));
  const fileExcerpt = filePath ? await readTextSeedFile(filePath) : undefined;

  // CRITICAL: resolve effective turns BEFORE buildManager() so /api/pick?turns=N & escrow sizing match.
  const effectiveTurns = resolveRunEffectiveTurns({
    cliTurns,
    envTargetTurns: process.env.FLOP_TARGET_TURNS,
    parsedQuestionsCount: parsedQuestions.length,
  });
  console.error(
    `[run] loaded ${parsedQuestions.length} question(s) from ${questionsPath} (running ${effectiveTurns} turn(s))`,
  );

  const envShutdownWaitSec = posInt(process.env.FLOP_SHUTDOWN_WAIT_SEC, "FLOP_SHUTDOWN_WAIT_SEC");
  const runShutdownWaitMs = envShutdownWaitSec !== undefined ? envShutdownWaitSec * 1000 : 1_200_000;

  const { manager } = buildManager(v, "run", {
    targetTurns: effectiveTurns,
    shutdownWaitMs: runShutdownWaitMs,
  });

  const defaults = buildDefaultSessionPaths(topic ?? questionsPath);
  const outPath = (typeof v.out === "string" && v.out.trim()) || defaults.transcriptPath;

  const runAbort = new AbortController();
  const closeAbort = new AbortController();
  let sigCount = 0;
  let forceExitTimer: ReturnType<typeof setTimeout> | undefined;
  const onSignal = (sig: string) => {
    sigCount += 1;
    if (sigCount === 1) {
      console.error(
        `\n[run] ${sig}: stopping turns and settling channel cooperatively (press Ctrl+C again to exit without waiting for cooling)...`,
      );
      runAbort.abort(new Error(`Interrupted by ${sig}`));
    } else {
      console.error(`\n[run] ${sig} (2nd): aborting cooling wait and exiting without unilateral force_settle...`);
      closeAbort.abort(new Error(`Aborted cooling wait by ${sig}`));
      forceExitTimer ??= setTimeout(() => process.exit(130), 1_500);
      forceExitTimer.unref();
    }
  };
  process.on("SIGINT", onSignal);
  process.on("SIGTERM", onSignal);

  let streamedTurn = false;
  try {
    const result = await runQuestionSession(manager, {
      questions: parsedQuestions,
      topic,
      fileExcerpt,
      turns: effectiveTurns,
      systemPrompt,
      allowRollover,
      outPath,
      shutdownWaitMs: runShutdownWaitMs,
      signal: runAbort.signal,
      closeSignal: closeAbort.signal,
      onLog: (msg) => console.error(`[run] ${msg}`),
      onTurnStart: (idx, total, question) => {
        streamedTurn = false;
        console.log(`\n=== Turn ${idx}/${total} ===`);
        console.log(`user> ${question}`);
        process.stdout.write("assistant> ");
      },
      onDelta: (delta) => {
        streamedTurn = true;
        process.stdout.write(delta);
      },
      onTurnComplete: (rec) => {
        if (!streamedTurn) process.stdout.write(rec.answer);
        process.stdout.write(
          `\n[turn=${rec.turn} model=${rec.model} gn=${rec.aggregateGn} channel=${rec.channelId.slice(0, 14)}...${rec.rolledOver ? " rollover" : ""}]\n`,
        );
      },
    });

    console.log(`\nSession finished (${result.stoppedReason}): ${result.turns.length} turn(s) completed.`);
    if (result.closeSummaries.length > 0) {
      console.log("Settlement summary:");
      for (const s of result.closeSummaries) console.log(`  ${fmtClose(s)}`);
    }
    if (result.savedTranscriptPath) console.log(`Transcript saved: ${result.savedTranscriptPath}`);
  } finally {
    if (forceExitTimer) clearTimeout(forceExitTimer);
    process.off("SIGINT", onSignal);
    process.off("SIGTERM", onSignal);
  }
}

const USAGE = `flop-agent — OpenAI-compatible multi-turn FLOP Compute Channel agent proxy

Usage:
  flop-agent pick   [--pool-url URL] [--turns N] [--budget FLOP] [--json]
  flop-agent serve  [--bind 127.0.0.1:8787] [--pool-url URL] [--miner SS58 --endpoint URL --model SLUG]
  flop-agent chat   [--system PROMPT] [--turns N] [--budget FLOP]
  flop-agent prompt --turns <N> --topic "<topic>" [--file <path>]
  flop-agent run    --questions <file> [--file <ref>] [--turns N] [--budget FLOP] [--system PROMPT] [--allow-rollover] [--out <report.md>]

Options:
  --pool-url <url>           Pool pick URL (default: $FLOP_POOL_PICK_URL or ${DEFAULT_POOL_PICK_URL})
  --miner <ss58>             Direct miner SS58 (with --endpoint and --model)
  --endpoint <url>           Direct miner HTTPS/loopback URL
  --model <slug>             Direct model slug
  --indexer-url <url>        Optional session-offer indexer URL
  --rpc <ws-url>             FLOP RPC WebSocket URL (default: $FLOP_RPC_URL or testnet)
  --turns <n>                Target multi-turn count (default: $FLOP_TARGET_TURNS or 12; run defaults to file length)
  --budget <flop>            Channel escrow budget in FLOP
  --bind <host:port>         Loopback bind address for serve (default: 127.0.0.1:8787)
  --idle-timeout <sec>       Idle cooperative-close timeout in seconds (default: 300)
  --max-fee-multiplier <x>   Fee multiplier ceiling (0 disables; default: 0)
  --system <text>            Optional system prompt for chat/run
  --allow-public-bind        Explicitly permit non-loopback bind in serve mode
  --json                     JSON output for pick

Prompt & Multi-Turn Question Runner Options:
  --topic <text>             Technical topic for prompt (or optional report title for run)
  --file <path>              Optional text file excerpt (<= 64 KiB) to ground prompt or inject into Turn 1 of run
  --questions <path>         Question list file to replay in one continuous multi-turn FLOP session
  --out <path>               Output path for Markdown transcript (default: ./sessions/<ts>-<slug>.md)
  --allow-rollover           Allow opening a new channel on capacity limits (default: stop and settle cleanly in one channel)`;

async function main(): Promise<void> {
  loadOptionalDotEnv();
  const [cmd, ...rest] = process.argv.slice(2);
  if (!cmd || cmd === "help" || cmd === "-h" || cmd === "--help") {
    console.log(USAGE);
    return;
  }
  const { values } = parseArgs({
    args: rest,
    options: {
      "pool-url": { type: "string" }, miner: { type: "string" }, endpoint: { type: "string" }, model: { type: "string" },
      "indexer-url": { type: "string" }, rpc: { type: "string" }, turns: { type: "string" }, budget: { type: "string" },
      bind: { type: "string" }, "idle-timeout": { type: "string" }, "max-fee-multiplier": { type: "string" },
      system: { type: "string" }, "allow-public-bind": { type: "boolean" }, json: { type: "boolean" },
      questions: { type: "string" }, topic: { type: "string" }, file: { type: "string" }, out: { type: "string" },
      "allow-rollover": { type: "boolean" }, "single-channel": { type: "boolean" }, "no-rollover": { type: "boolean" },
      help: { type: "boolean", short: "h" },
    },
    strict: true,
  });
  if (values.help) return console.log(USAGE);
  if (cmd === "pick") await runPick(values);
  else if (cmd === "serve") await runServe(values);
  else if (cmd === "chat") await runChat(values);
  else if (cmd === "prompt") await runPrompt(values);
  else if (cmd === "run") await runQuestions(values);
  else throw new Error(`Unknown command "${cmd}". Use pick, serve, chat, prompt, or run.`);
}

main().catch((e) => { console.error(`Error: ${e instanceof Error ? e.message : String(e)}`); process.exit(1); });
