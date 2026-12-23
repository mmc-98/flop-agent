import { DEFAULT_MAX_CONTEXT_TOKENS, DEFAULT_SAFE_PROMPT_TOKENS } from "./context-guard.js";

export const DEFAULT_POOL_PICK_URL = "https://flop.0block.net/api/pick";
export const DEFAULT_USER_AGENT = "flop-agent/0.1.0";
export const DEFAULT_ESCROW_FLOP = 5;

export interface MinerCandidate {
  miner: string;
  endpoint: string;
  model: string;
  modelHash?: string;
  precision?: string;
  name?: string;
  freeSlots?: number;
  maxSlots?: number;
  ready?: boolean;
  maxDurationSeconds?: number;
  maxDurationBlocks?: number;
  maxTurns?: number;
  minEscrowFlop?: number;
  recommendedEscrowFlop?: number;
  recommendedEscrowForTurnsFlop?: number;
  recommendedMultiTurnEscrowFlop?: number;
  safePromptTokens?: number;
  maxContextTokens?: number;
  maxChannelGn?: string;
}

export interface PickResult {
  source: "pool" | "direct";
  primary: MinerCandidate;
  fallbacks: MinerCandidate[];
  safePromptTokens: number;
  maxContextTokens: number;
  recommendedMultiTurnEscrowFlop: number;
  maxChannelGn?: string;
  indexerUrl?: string;
  network?: string;
  feeMultiplier?: number;
}

export interface DirectMinerConfig {
  miner: string;
  endpoint: string;
  model: string;
  escrowFlop?: number;
  maxDurationSeconds?: number;
  maxTurns?: number;
  indexerUrl?: string;
  safePromptTokens?: number;
  maxContextTokens?: number;
}

export interface DiscoveryOptions {
  poolUrl?: string;
  turns?: number;
  budgetFlop?: number;
  direct?: DirectMinerConfig;
  userAgent?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

/** Explicit pre-chain failure that may safely fail over to fallback miner candidates. */
export class FailoverCandidateError extends Error {
  readonly failover = true;
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "FailoverCandidateError";
  }
}

const posInt = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isSafeInteger(v) && v > 0 ? v : undefined;
const nonNegInt = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? v : undefined;
const posNum = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) && v > 0 ? v : undefined;
const str = (v: unknown): string | undefined =>
  typeof v === "string" && v.trim() ? v.trim() : undefined;

function posBigIntString(v: unknown): string | undefined {
  if (typeof v === "bigint" && v > 0n) return v.toString();
  if (typeof v === "number" && Number.isSafeInteger(v) && v > 0) return String(v);
  if (typeof v === "string" && /^[1-9]\d*$/.test(v.trim())) return v.trim();
  return undefined;
}

export function parseMaxChannelGn(value?: string): bigint | undefined {
  return value && /^[1-9]\d*$/.test(value) ? BigInt(value) : undefined;
}

export function validateEndpointUrl(raw: string): string {
  const cleaned = raw.trim().replace(/\/+$/, "");
  let parsed: URL;
  try {
    parsed = new URL(cleaned);
  } catch {
    throw new Error(`Invalid miner endpoint URL: ${raw}`);
  }
  const loopback = ["127.0.0.1", "localhost", "[::1]"].includes(parsed.hostname);
  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && loopback)) {
    throw new Error(`Miner endpoint must use HTTPS or loopback HTTP: ${raw}`);
  }
  return cleaned;
}

function parseCandidate(raw: unknown): MinerCandidate | null {
  if (!raw || typeof raw !== "object") return null;
  const o = raw as Record<string, unknown>;
  const miner = str(o.miner);
  const endpointRaw = str(o.endpoint);
  const model = str(o.model);
  if (!miner || !endpointRaw || !model) return null;
  return {
    miner,
    endpoint: validateEndpointUrl(endpointRaw),
    model,
    modelHash: str(o.modelHash),
    precision: str(o.precision),
    name: str(o.name),
    freeSlots: nonNegInt(o.freeSlots),
    maxSlots: posInt(o.maxSlots),
    ready: typeof o.ready === "boolean" ? o.ready : undefined,
    maxDurationSeconds: posInt(o.maxDurationSeconds),
    maxDurationBlocks: posInt(o.maxDurationBlocks),
    maxTurns: posInt(o.maxTurns),
    minEscrowFlop: posNum(o.minEscrowFlop),
    recommendedEscrowFlop: posNum(o.recommendedEscrowFlop),
    recommendedEscrowForTurnsFlop: posNum(o.recommendedEscrowForTurnsFlop),
    recommendedMultiTurnEscrowFlop: posNum(o.recommendedMultiTurnEscrowFlop),
    safePromptTokens: posInt(o.safePromptTokens),
    maxContextTokens: posInt(o.maxContextTokens),
    maxChannelGn: posBigIntString(o.maxChannelGn),
  };
}

export async function pickMiners(options: DiscoveryOptions = {}): Promise<PickResult> {
  if (options.direct) {
    const d = options.direct;
    const maxContextTokens = d.maxContextTokens ?? DEFAULT_MAX_CONTEXT_TOKENS;
    const safePromptTokens = Math.min(d.safePromptTokens ?? DEFAULT_SAFE_PROMPT_TOKENS, maxContextTokens - 1);
    const escrow = d.escrowFlop ?? options.budgetFlop ?? DEFAULT_ESCROW_FLOP;
    return {
      source: "direct",
      primary: {
        miner: d.miner.trim(),
        endpoint: validateEndpointUrl(d.endpoint),
        model: d.model.trim(),
        maxDurationSeconds: d.maxDurationSeconds,
        maxTurns: d.maxTurns,
        recommendedMultiTurnEscrowFlop: escrow,
        safePromptTokens,
        maxContextTokens,
        ready: true,
      },
      fallbacks: [],
      safePromptTokens,
      maxContextTokens,
      recommendedMultiTurnEscrowFlop: escrow,
      indexerUrl: d.indexerUrl,
    };
  }

  const url = new URL(str(options.poolUrl) ?? str(process.env.FLOP_POOL_PICK_URL) ?? DEFAULT_POOL_PICK_URL);
  if (posInt(options.turns)) url.searchParams.set("turns", String(options.turns));
  if (posNum(options.budgetFlop)) url.searchParams.set("budget", String(options.budgetFlop));

  const res = await (options.fetchImpl ?? fetch)(url.toString(), {
    headers: { "User-Agent": options.userAgent ?? DEFAULT_USER_AGENT, Accept: "application/json" },
    redirect: "follow",
    signal: AbortSignal.timeout(options.timeoutMs ?? 15_000),
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Pool pick failed (${res.status}): ${(await res.text().catch(() => "")).slice(0, 200)}`), {
      status: res.status,
    });
  }

  const body = (await res.json()) as Record<string, unknown>;
  if (body.ok === false) throw new Error(`Pool pick returned ok=false: ${String(body.error ?? "unavailable")}`);
  const primary = parseCandidate(body.primary) ?? parseCandidate(body);
  if (!primary) throw new Error("Pool pick response missing primary miner candidate");

  const seen = new Set([`${primary.miner}@${primary.endpoint}`]);
  const fallbacks: MinerCandidate[] = [];
  for (const item of Array.isArray(body.fallbacks) ? body.fallbacks : []) {
    const c = parseCandidate(item);
    if (c && !seen.has(`${c.miner}@${c.endpoint}`)) {
      seen.add(`${c.miner}@${c.endpoint}`);
      fallbacks.push(c);
    }
  }

  const maxContextTokens = posInt(body.maxContextTokens) ?? primary.maxContextTokens ?? DEFAULT_MAX_CONTEXT_TOKENS;
  const safePromptTokens = Math.min(
    posInt(body.safePromptTokens) ?? primary.safePromptTokens ?? DEFAULT_SAFE_PROMPT_TOKENS,
    maxContextTokens - 1,
  );
  const recommendedMultiTurnEscrowFlop =
    posNum(body.recommendedEscrowForTurnsFlop) ??
    primary.recommendedEscrowForTurnsFlop ??
    posNum(body.recommendedMultiTurnEscrowFlop) ??
    primary.recommendedMultiTurnEscrowFlop ??
    posNum(body.recommendedEscrowFlop) ??
    primary.recommendedEscrowFlop ??
    primary.minEscrowFlop ??
    options.budgetFlop ??
    DEFAULT_ESCROW_FLOP;
  const maxChannelGn = posBigIntString(body.maxChannelGn) ?? primary.maxChannelGn;

  return {
    source: "pool",
    primary,
    fallbacks,
    safePromptTokens,
    maxContextTokens,
    recommendedMultiTurnEscrowFlop,
    maxChannelGn,
    indexerUrl: str(body.indexerUrl),
    network: str(body.network),
    feeMultiplier: posNum(body.feeMultiplier),
  };
}

export function extractHttpStatus(error: unknown): number | undefined {
  if (!error || typeof error !== "object") return undefined;
  const s = (error as { status?: unknown }).status;
  if (typeof s === "number" && Number.isInteger(s)) return s;
  const m = /(?:→|->|\bHTTP|\()\s*(4\d{2}|5\d{2})\b/.exec(error instanceof Error ? error.message : String(error));
  return m ? Number(m[1]) : undefined;
}

export function isRetryableMinerError(error: unknown): boolean {
  if (error && typeof error === "object") {
    if ((error as { nonRetryable?: unknown }).nonRetryable === true) return false;
    if ((error as { failover?: unknown }).failover === true) return true;
  }
  const status = extractHttpStatus(error);
  if (status === 429 || status === 503 || status === 502 || status === 504) return true;
  return (
    error instanceof Error &&
    (["TurnTimeoutError", "AbortError", "TimeoutError"].includes(error.name) ||
      /\b(ECONNREFUSED|ECONNRESET|ETIMEDOUT|fetch failed|temporarily unavailable|overloaded)\b/i.test(error.message))
  );
}

export function isPaymentRequiredError(error: unknown): boolean {
  if (extractHttpStatus(error) === 402) return true;
  if (!(error instanceof Error)) return false;
  const code = (error as { code?: unknown }).code;
  return (
    code === "TARIFF_EXCEEDS_ESCROW" ||
    code === "CHANNEL_ROLLOVER_REQUIRED" ||
    /\b(402|payment required|escrow exhausted|tariff exceeds escrow|max turns reached|channel expired)\b/i.test(error.message)
  );
}

export async function selectWithFailover<T>(
  pick: PickResult,
  run: (candidate: MinerCandidate, attempt: number) => Promise<T>,
  onFailover?: (from: MinerCandidate, error: unknown, next: MinerCandidate) => void,
): Promise<{ candidate: MinerCandidate; value: T }> {
  const candidates = [pick.primary, ...pick.fallbacks];
  const failures: string[] = [];
  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i]!;
    try {
      return { candidate, value: await run(candidate, i) };
    } catch (error) {
      if (!isRetryableMinerError(error)) throw error;
      failures.push(`${candidate.endpoint}: ${error instanceof Error ? error.message : String(error)}`);
      if (candidates[i + 1]) onFailover?.(candidate, error, candidates[i + 1]!);
    }
  }
  throw new Error(`All ${candidates.length} miner candidate(s) failed: ${failures.join("; ")}`);
}
