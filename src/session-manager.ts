import { readFile } from "node:fs/promises";
import { TextDecoder } from "node:util";
import type { ApiPromise } from "@polkadot/api";
import { Keyring } from "@polkadot/keyring";
import type { KeyringPair } from "@polkadot/keyring/types";
import { hexToU8a, isHex, u8aToHex } from "@polkadot/util";
import { decodeAddress, randomAsU8a } from "@polkadot/util-crypto";
import {
  FLOP_ENDPOINTS,
  FLOP_SS58_FORMAT,
  computeChannel,
  connectFlopApi,
  flopToRaw,
  listDirectSessionOffers,
} from "@flop-labs/sdk";
import {
  DEFAULT_MAX_COMPLETION_TOKENS,
  calibrateTokenEstimateScale,
  guardMessages,
  type ChatMessage,
} from "./context-guard.js";
import {
  DEFAULT_USER_AGENT,
  FailoverCandidateError,
  extractHttpStatus,
  isPaymentRequiredError,
  isRetryableMinerError,
  parseMaxChannelGn,
  pickMiners,
  selectWithFailover,
  type DirectMinerConfig,
  type MinerCandidate,
  type PickResult,
} from "./discovery.js";

const PRECISIONS = ["FP32", "FP16", "BF16", "INT8", "INT4", "Mixed"] as const;
const CLOSE_TIMEOUT_MS = 180_000;
const CLOSE_FINALITY_POLL_MS = 30_000;
const DEFAULT_IDLE_TIMEOUT_MS = 300_000;
const DEFAULT_TURN_TIMEOUT_MS = 180_000;
const DEFAULT_ROLLOVER_MARGIN_BLOCKS = 45n;
const DEFAULT_PENDING_CLOSE_SWEEP_MS = 12_000;
const DEFAULT_FINALIZED_BLOCK_CACHE_MS = 3_000;
const DEFAULT_SHUTDOWN_WAIT_MS = 30_000;
const DEFAULT_MAX_ACTIVE_SESSIONS = 16;

export interface SignerConfig {
  signerUri?: string;
  keystorePath?: string;
  keystorePassword?: string;
}

export interface FlopSessionManagerOptions {
  rpcUrl?: string;
  api?: ApiPromise;
  signer?: KeyringPair;
  signerConfig?: SignerConfig;
  poolUrl?: string;
  direct?: DirectMinerConfig;
  targetTurns?: number;
  budgetFlop?: number;
  idleTimeoutMs?: number;
  turnTimeoutMs?: number;
  /** Roll over before channel expiry when remaining finalized blocks <= this margin (default 45). */
  rolloverMarginBlocks?: bigint;
  /** Interval for background deferred cooperative close sweeper (default 12s). */
  pendingCloseSweepMs?: number;
  /** Max time closeAll() waits for cooling channels to finish cooperative close (default 30s). */
  shutdownWaitMs?: number;
  maxActiveSessions?: number;
  /** FixedU128 fee multiplier ceiling (`1e18 = 1x`). Defaults to `0n` so high testnet multipliers do not block opens. */
  maxFeeMultiplierRaw?: bigint;
  userAgent?: string;
  onLog?: (message: string) => void;
}

export interface SessionChatRequest {
  sessionId: string;
  model?: string;
  messages: ChatMessage[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  stop?: string | string[];
  seed?: number;
  allowRollover?: boolean;
  onDelta?: (delta: string, model: string) => void;
}

export interface SessionChatResponse {
  sessionId: string;
  channelId: string;
  miner: string;
  endpoint: string;
  model: string;
  content: string;
  finishReason: string;
  promptTokens: number;
  completionTokens: number;
  turnGn: bigint;
  aggregateGn: bigint;
  maxSettleableGn?: bigint | null;
  turnsCompleted: number;
  rolledOver: boolean;
  droppedMessages: number;
}

export interface SessionCloseSummary {
  sessionId: string;
  channelId: string;
  miner: string;
  turnsCompleted: number;
  aggregateGn: bigint;
  status: "settled" | "retirement_accepted" | "deferred_cooling" | "unused";
  cooperative: boolean;
  remainingBlocks?: number;
  txHash?: string;
}

export class SessionRolloverLimitError extends Error {
  readonly closeSummary: SessionCloseSummary;
  constructor(message: string, closeSummary: SessionCloseSummary) {
    super(message);
    this.name = "SessionRolloverLimitError";
    this.closeSummary = closeSummary;
  }
}

export interface SessionCloseAllOptions {
  maxWaitMs?: number;
  signal?: AbortSignal;
}

export interface SessionManagerStats {
  activeSessions: number;
  pendingCloses: number;
  totalTurns: number;
  totalRollovers: number;
  totalCooperativeCloses: number;
}

export interface SessionService {
  chatCompletion(request: SessionChatRequest): Promise<SessionChatResponse>;
  canAcceptNextTurn?(sessionId: string, currentMessages: ChatMessage[], estimatedFollowUpChars?: number): Promise<boolean>;
  closeSession(sessionId: string): Promise<SessionCloseSummary | null>;
  closeAll(opts?: SessionCloseAllOptions): Promise<SessionCloseSummary[]>;
  listModels(): Promise<string[]>;
  getStats(): SessionManagerStats;
}

interface ManagedChannel {
  sessionId: string;
  channelId: Uint8Array;
  channelIdHex: string;
  miner: string;
  endpoint: string;
  model: string;
  session: computeChannel.ChannelSession;
  baseHeaders: Record<string, string>;
  requestHeaders: computeChannel.SessionRequestHeaders;
  authFetch: typeof fetch;
  structuredChatOnly: boolean;
  escrowRaw: bigint;
  basePerTurn: bigint;
  pricePerGn: bigint;
  openedAtBlock: bigint;
  authoredOpenedAtBlock: bigint;
  maxDurationBlocks: bigint;
  snapshotCap: bigint | null;
  maxSettleableGn: bigint | null;
  modelArch: computeChannel.ModelArch | null;
  maxTurns: number;
  safePromptTokens: number;
  maxContextTokens: number;
  observedTokenScale?: number;
  turnsCompleted: number;
  maxObservedTurnGn: bigint;
  maxObservedGnPerToken: bigint;
  lastActiveAtMs: number;
  onDelta?: (delta: string, model: string) => void;
  streamDecoder?: TextDecoder;
}

export interface CoolingStatus {
  allowed: boolean;
  expired: boolean;
  unrecoverable: boolean;
  requiredBlocks: bigint;
  elapsedBlocks: bigint;
  remainingBlocks: bigint;
  endBlock: bigint;
}

export interface PendingCloseItem {
  channelIdHex: string;
  sessionId: string;
  miner: string;
  turnsCompleted: number;
  aggregateGn: bigint;
  remainingBlocks: bigint;
  endBlock: bigint;
  enqueuedAtMs: number;
}

interface InternalPendingClose extends PendingCloseItem {
  channel: ManagedChannel;
}

class PostOpenChannelError extends Error {
  readonly nonRetryable = true;
  readonly channelId: string;
  constructor(message: string, channelId: string, cause?: unknown) {
    super(`${message} (channel ${channelId})`, cause !== undefined ? { cause } : undefined);
    this.name = "PostOpenChannelError";
    this.channelId = channelId;
  }
}

class CooperativeRetirementPendingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CooperativeRetirementPendingError";
  }
}

const asBytes = (v: unknown): Uint8Array =>
  typeof v === "string" ? hexToU8a(v) : v instanceof Uint8Array ? v : (v as { toU8a(b?: boolean): Uint8Array }).toU8a(true);

const chainText = (v: unknown): string => {
  if (typeof v === "string") return v;
  const o = v as { toUtf8?: () => string; toU8a?: (b?: boolean) => Uint8Array; toString(): string };
  return typeof o.toUtf8 === "function" ? o.toUtf8() : typeof o.toU8a === "function" ? new TextDecoder().decode(o.toU8a(true)) : o.toString();
};

const bigMax = (a: bigint, b: bigint): bigint => (a > b ? a : b);
const bigMin = (a: bigint, b: bigint): bigint => (a < b ? a : b);

/** Resolve effective cap distinguishing unavailable RPC/storage from an expired miner calibration lease. */
export function resolveEffectiveCap(
  snapshotCap: bigint | null,
  burstQuery: { queried: boolean; currentCap: bigint | null },
): bigint | null {
  if (burstQuery.queried) {
    if (burstQuery.currentCap === null) return 0n;
    return snapshotCap !== null ? bigMin(snapshotCap, burstQuery.currentCap) : burstQuery.currentCap;
  }
  return snapshotCap;
}

/**
 * Compute channel safe settleable G_n cap, reserving settlement window margin
 * (`margin = maxDuration > 45 ? 45 : maxDuration / 10`) so cooling completes before DA+TOPLOC+settle.
 */
export function computeMaxSettleableGn(
  snapshotCap: bigint | null,
  currentCap: bigint | null,
  maxDurationBlocks: bigint,
  fallbackMaxChannelGn?: bigint,
): bigint | null {
  if (maxDurationBlocks <= 0n) return fallbackMaxChannelGn ?? null;
  const margin =
    maxDurationBlocks > DEFAULT_ROLLOVER_MARGIN_BLOCKS
      ? DEFAULT_ROLLOVER_MARGIN_BLOCKS
      : maxDurationBlocks / 10n;
  const effectiveBlocks = maxDurationBlocks - margin;
  if (effectiveBlocks <= 0n) return 0n;
  if (snapshotCap !== null && currentCap !== null) {
    const cap = bigMin(snapshotCap, currentCap);
    return cap > 0n ? cap * effectiveBlocks : 0n;
  }
  if (snapshotCap !== null && snapshotCap > 0n) return snapshotCap * effectiveBlocks;
  if (currentCap !== null && currentCap > 0n) return currentCap * effectiveBlocks;
  if (fallbackMaxChannelGn !== undefined && fallbackMaxChannelGn > 0n) {
    return (fallbackMaxChannelGn * effectiveBlocks) / maxDurationBlocks;
  }
  return null;
}

/**
 * Estimate next-turn G_n using canonical SDK measuredGn when ModelArch is known, else the conservative
 * max of `1.15x maxObservedTurnGn` and `1.45x maxObservedGnPerToken * (promptTokens + maxCompletionTokens)`.
 */
export function estimateNextTurnGn(input: {
  modelArch?: computeChannel.ModelArch | null;
  promptTokens: number;
  maxCompletionTokens: number;
  maxObservedTurnGn: bigint;
  maxObservedGnPerToken?: bigint;
}): bigint {
  const p = BigInt(Math.max(1, Math.trunc(input.promptTokens)));
  const g = BigInt(Math.max(1, Math.trunc(input.maxCompletionTokens)));
  if (input.modelArch) {
    return computeChannel.measuredGn(input.modelArch, p, g);
  }
  const turnBased = input.maxObservedTurnGn > 0n ? (input.maxObservedTurnGn * 115n + 99n) / 100n : 0n;
  const rateBased =
    input.maxObservedGnPerToken && input.maxObservedGnPerToken > 0n
      ? (input.maxObservedGnPerToken * (p + g) * 145n + 99n) / 100n
      : 0n;
  return bigMax(turnBased, rateBased);
}

/** True when sending another turn on a live channel would exceed its physical on-chain maxSettleableGn. */
export function wouldExceedMaxSettleableGn(
  aggregateGn: bigint,
  estimatedNextTurnGn: bigint,
  maxSettleableGn: bigint | null,
  turnsCompleted: number,
): boolean {
  return (
    turnsCompleted > 0 &&
    maxSettleableGn !== null &&
    maxSettleableGn > 0n &&
    estimatedNextTurnGn > 0n &&
    aggregateGn + estimatedNextTurnGn > maxSettleableGn
  );
}

/** Block-height expiry guard (immune to babe.expectedBlockTime vs real block-time skew). */
export function isChannelNearExpiry(
  endBlock: bigint,
  currentFinalizedBlock: bigint,
  marginBlocks: bigint = DEFAULT_ROLLOVER_MARGIN_BLOCKS,
): boolean {
  return endBlock <= currentFinalizedBlock + marginBlocks;
}

/** Evaluate pallet calibrated allowance cooling status at a finalized block height. */
export function evaluateCoolingStatus(params: {
  aggregateGn: bigint;
  cap: bigint | null;
  currentBlock: bigint;
  openedAtBlock: bigint;
  authoredOpenedAtBlock: bigint;
  maxDurationBlocks: bigint;
}): CoolingStatus {
  const endBlock = params.openedAtBlock + params.maxDurationBlocks;
  const expired = params.currentBlock > endBlock;
  if (params.aggregateGn <= 0n) {
    return { allowed: !expired, expired, unrecoverable: false, requiredBlocks: 0n, elapsedBlocks: 0n, remainingBlocks: 0n, endBlock };
  }
  const cap = params.cap;
  if (cap === null || cap <= 0n) {
    return { allowed: false, expired, unrecoverable: true, requiredBlocks: 0n, elapsedBlocks: 0n, remainingBlocks: 0n, endBlock };
  }
  const requiredBlocks = (params.aggregateGn + cap - 1n) / cap;
  const elapsedBlocks = params.currentBlock > params.authoredOpenedAtBlock ? params.currentBlock - params.authoredOpenedAtBlock : 1n;
  const cappedElapsed = bigMin(elapsedBlocks, params.maxDurationBlocks);
  const unrecoverable =
    requiredBlocks > params.maxDurationBlocks ||
    params.authoredOpenedAtBlock + requiredBlocks > endBlock;
  const allowed = !expired && !unrecoverable && cappedElapsed >= requiredBlocks;
  const remainingBlocks = allowed || expired || unrecoverable ? 0n : requiredBlocks - cappedElapsed;
  return { allowed, expired, unrecoverable, requiredBlocks, elapsedBlocks: cappedElapsed, remainingBlocks, endBlock };
}

/** Case-insensitive model slug check supporting both full org/model and short basename forms. */
export function modelSlugMatches(proofSlug: string, requestedSlug: string): boolean {
  const a = proofSlug.toLowerCase();
  const b = requestedSlug.toLowerCase();
  if (a === b) return true;
  const aBase = a.split("/").pop();
  const bBase = b.split("/").pop();
  return Boolean(aBase && bBase && aBase === bBase);
}

/** Sort candidate offers: satisfy targetTurns when possible, then prefer longest maxDuration, then maxTurns, then lowest minEscrow. */
export function sortCandidateOffers(
  offers: readonly computeChannel.SignedSessionOffer[],
  targetTurns?: number,
): computeChannel.SignedSessionOffer[] {
  const minWanted = targetTurns && targetTurns > 0 ? targetTurns : 1;
  const matchingTurns = offers.filter((o) => o.offer.maxTurns >= minWanted);
  const pool = matchingTurns.length > 0 ? [...matchingTurns] : [...offers];
  pool.sort((a, b) => {
    if (b.offer.maxDuration !== a.offer.maxDuration) return b.offer.maxDuration > a.offer.maxDuration ? 1 : -1;
    if (b.offer.maxTurns !== a.offer.maxTurns) return b.offer.maxTurns - a.offer.maxTurns;
    if (a.offer.minEscrow !== b.offer.minEscrow) return a.offer.minEscrow < b.offer.minEscrow ? -1 : 1;
    return 0;
  });
  return pool;
}

function tryDecodeModelArch(raw: unknown): computeChannel.ModelArch | null {
  if (!raw || typeof raw !== "object") return null;
  const r = raw as Record<string, any>;
  const u = typeof r.isSome === "boolean" ? (r.isSome ? r.unwrap() : null) : r;
  if (!u || typeof u !== "object") return null;
  const fields = ["nLayer", "dModel", "nHeads", "nKvHeads", "dHead", "dFfn", "nVocab", "nExperts", "nActiveExperts"] as const;
  const nums: Record<string, bigint> = {};
  for (const f of fields) {
    const val = u[f];
    if (val === undefined || val === null) return null;
    try { nums[f] = BigInt(val.toString()); } catch { return null; }
  }
  const gatedMlp = typeof u.gatedMlp?.isTrue === "boolean" ? u.gatedMlp.isTrue : Boolean(u.gatedMlp);
  const tiedEmbeddings = typeof u.tiedEmbeddings?.isTrue === "boolean" ? u.tiedEmbeddings.isTrue : Boolean(u.tiedEmbeddings);
  return {
    nLayer: nums.nLayer!,
    dModel: nums.dModel!,
    nHeads: nums.nHeads!,
    nKvHeads: nums.nKvHeads!,
    dHead: nums.dHead!,
    dFfn: nums.dFfn!,
    nVocab: nums.nVocab!,
    nExperts: nums.nExperts!,
    nActiveExperts: nums.nActiveExperts!,
    gatedMlp,
    tiedEmbeddings,
  };
}

function parseOfferRow(row: unknown): computeChannel.SignedSessionOffer | null {
  if (!row || typeof row !== "object") return null;
  const rec = row as Record<string, unknown>;
  const r = rec.offer as Record<string, unknown> | undefined;
  const big = (v: unknown): bigint | null =>
    typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? BigInt(v) : typeof v === "string" && /^\d+$/.test(v) ? BigInt(v) : null;
  if (!r || typeof r.miner !== "string" || !isHex(r.modelHash, 256) || !isHex(r.enclaveKey, 256) || !isHex(rec.minerSignature, 512)) return null;
  const [minEscrow, maxDuration, expiry, nonce] = [big(r.minEscrow), big(r.maxDuration), big(r.expiry), big(r.nonce)];
  if (minEscrow === null || maxDuration === null || expiry === null || nonce === null) return null;
  if (![r.precision, r.maxTurns, r.reattestEvery, r.capacityHint].every(Number.isSafeInteger)) return null;
  return {
    minerSignature: hexToU8a(rec.minerSignature),
    offer: {
      miner: r.miner,
      modelHash: hexToU8a(r.modelHash),
      precision: r.precision as number,
      enclaveKey: hexToU8a(r.enclaveKey),
      minEscrow,
      maxTurns: r.maxTurns as number,
      maxDuration,
      reattestEvery: r.reattestEvery as number,
      capacityHint: r.capacityHint as number,
      expiry,
      nonce,
      feeProfile: r.feeProfile as computeChannel.InferenceFeeProfile | undefined,
      forward: r.forward as computeChannel.ForwardTerms | undefined,
    },
  };
}

export async function loadSignerFromConfig(config: SignerConfig): Promise<KeyringPair> {
  await computeChannel.ready();
  const keyring = new Keyring({ type: "sr25519", ss58Format: FLOP_SS58_FORMAT });
  if (config.keystorePath) {
    const pair = keyring.addFromJson(JSON.parse(await readFile(config.keystorePath, "utf8")));
    pair.decodePkcs8(config.keystorePassword ?? "");
    return pair;
  }
  if (config.signerUri) return keyring.addFromUri(config.signerUri);
  throw new Error("Wallet signer required: set FLOP_KEYSTORE_PATH or FLOP_SIGNER_URI");
}

/** Single-HTTP-request 401 handler: refreshes x-flop-session-challenge and re-signs only that request once. */
export function createAuthedMinerFetch(opts: {
  endpoint: string;
  channelId: Uint8Array;
  sessionKey: computeChannel.SessionSigner;
  baseHeaders: Record<string, string>;
  initialChallenge: string;
  fetchImpl?: typeof fetch;
}): {
  requestHeaders: computeChannel.SessionRequestHeaders;
  authFetch: typeof fetch;
} {
  let challenge = opts.initialChallenge;
  const rawFetch = opts.fetchImpl ?? fetch;

  const sign = (method: string, path: string, body: string): Record<string, string> =>
    computeChannel.signSessionRequest(opts.sessionKey, opts.channelId, method, path, body, challenge);

  const authFetch: typeof fetch = async (input, init) => {
    const res = await rawFetch(input, init);
    if (res.status !== 401) return res;

    let nextChallenge = res.headers.get("x-flop-session-challenge");
    await res.body?.cancel().catch(() => undefined);
    if (!nextChallenge) {
      const probe = await rawFetch(`${opts.endpoint}/session/info`, {
        headers: opts.baseHeaders,
        redirect: "error",
        signal: AbortSignal.timeout(15_000),
      });
      nextChallenge = probe.headers.get("x-flop-session-challenge");
      await probe.body?.cancel().catch(() => undefined);
    }
    if (!nextChallenge) return res;

    challenge = nextChallenge;
    const urlStr = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const pathname = new URL(urlStr).pathname;
    const method = (init?.method ?? "GET").toUpperCase();
    const bodyStr = typeof init?.body === "string" ? init.body : "";
    const headers = new Headers(init?.headers);
    for (const [k, v] of Object.entries(sign(method, pathname, bodyStr))) headers.set(k, v);
    return rawFetch(input, { ...init, headers });
  };

  return { requestHeaders: sign, authFetch };
}

/** Reusable deferred cooperative close controller for cooling channels (never triggers unilateral force_settle). */
export class DeferredCloseQueue<T extends { channelIdHex: string; sessionId: string; miner: string; turnsCompleted: number; aggregateGn: bigint; endBlock: bigint }> {
  private readonly items = new Map<string, T & { remainingBlocks: bigint; enqueuedAtMs: number }>();
  private readonly inFlight = new Set<string>();

  get size(): number {
    return this.items.size;
  }

  list(): Array<T & { remainingBlocks: bigint; enqueuedAtMs: number }> {
    return [...this.items.values()];
  }

  enqueue(entry: T, remainingBlocks: bigint): void {
    this.items.set(entry.channelIdHex, { ...entry, remainingBlocks, enqueuedAtMs: Date.now() });
  }

  async sweepWithResults<R>(
    handler: (item: T & { remainingBlocks: bigint; enqueuedAtMs: number }) => Promise<{
      done: boolean;
      remainingBlocks?: bigint;
      result?: R;
    }>,
  ): Promise<R[]> {
    const eligible = [...this.items.entries()].filter(([key]) => !this.inFlight.has(key));
    if (eligible.length === 0) return [];
    const results: R[] = [];
    await Promise.allSettled(
      eligible.map(async ([key, item]) => {
        this.inFlight.add(key);
        try {
          const outcome = await handler(item);
          if (outcome.done) {
            this.items.delete(key);
            if (outcome.result !== undefined) results.push(outcome.result);
          } else if (outcome.remainingBlocks !== undefined) {
            item.remainingBlocks = outcome.remainingBlocks;
          }
        } catch {
          // Keep in queue for next sweep tick on transient errors.
        } finally {
          this.inFlight.delete(key);
        }
      }),
    );
    return results;
  }

  async sweep(
    handler: (item: T & { remainingBlocks: bigint; enqueuedAtMs: number }) => Promise<{
      done: boolean;
      remainingBlocks?: bigint;
    }>,
  ): Promise<number> {
    const completed = await this.sweepWithResults(async (item) => {
      const outcome = await handler(item);
      return outcome.done ? { ...outcome, result: true as const } : outcome;
    });
    return completed.length;
  }
}

export class FlopSessionManager implements SessionService {
  private readonly opts: FlopSessionManagerOptions;
  private readonly userAgent: string;
  private readonly idleTimeoutMs: number;
  private readonly turnTimeoutMs: number;
  private readonly rolloverMarginBlocks: bigint;
  private readonly shutdownWaitMs: number;
  private readonly maxActiveSessions: number;
  private readonly maxFeeMultiplierRaw: bigint;
  private api?: ApiPromise;
  private ownsApi = false;
  private signer?: KeyringPair;
  private initPromise?: Promise<void>;
  private readonly sessions = new Map<string, ManagedChannel>();
  private readonly pendingCloses = new DeferredCloseQueue<InternalPendingClose>();
  private readonly settledPendingCloses = new Map<string, SessionCloseSummary>();
  private readonly locks = new Map<string, Promise<unknown>>();
  private signerLock: Promise<unknown> = Promise.resolve();
  private finalizedBlockCache?: { block: bigint; fetchedAtMs: number };
  private readonly reaperTimer: ReturnType<typeof setInterval>;
  private readonly pendingCloseTimer: ReturnType<typeof setInterval>;
  private reaping = false;
  private totalTurns = 0;
  private totalRollovers = 0;
  private totalCooperativeCloses = 0;
  private closingAll = false;

  constructor(options: FlopSessionManagerOptions = {}) {
    if (options.maxFeeMultiplierRaw !== undefined && options.maxFeeMultiplierRaw < 0n) {
      throw new Error("maxFeeMultiplierRaw must be a non-negative bigint");
    }
    if (options.maxActiveSessions !== undefined && (!Number.isSafeInteger(options.maxActiveSessions) || options.maxActiveSessions < 1)) {
      throw new Error("maxActiveSessions must be a positive safe integer");
    }
    this.opts = options;
    this.api = options.api;
    this.signer = options.signer;
    this.userAgent = options.userAgent ?? DEFAULT_USER_AGENT;
    this.idleTimeoutMs = options.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS;
    this.turnTimeoutMs = options.turnTimeoutMs ?? DEFAULT_TURN_TIMEOUT_MS;
    this.rolloverMarginBlocks = options.rolloverMarginBlocks ?? DEFAULT_ROLLOVER_MARGIN_BLOCKS;
    this.shutdownWaitMs = options.shutdownWaitMs ?? DEFAULT_SHUTDOWN_WAIT_MS;
    this.maxActiveSessions = options.maxActiveSessions ?? DEFAULT_MAX_ACTIVE_SESSIONS;
    this.maxFeeMultiplierRaw = options.maxFeeMultiplierRaw ?? 0n;

    const sweepMs = Math.max(1_000, Math.min(15_000, Math.floor(this.idleTimeoutMs / 2)));
    this.reaperTimer = setInterval(() => void this.reapIdleSessions(), sweepMs);
    this.reaperTimer.unref();

    const pendingSweepMs = Math.max(1_000, options.pendingCloseSweepMs ?? DEFAULT_PENDING_CLOSE_SWEEP_MS);
    this.pendingCloseTimer = setInterval(() => void this.sweepPendingCloses(), pendingSweepMs);
    this.pendingCloseTimer.unref();
  }

  getStats(): SessionManagerStats {
    return {
      activeSessions: this.sessions.size,
      pendingCloses: this.pendingCloses.size,
      totalTurns: this.totalTurns,
      totalRollovers: this.totalRollovers,
      totalCooperativeCloses: this.totalCooperativeCloses,
    };
  }

  async listModels(): Promise<string[]> {
    const models = new Set<string>([...this.sessions.values()].map((c) => c.model));
    if (models.size === 0) {
      try {
        const pick = await this.discover();
        for (const c of [pick.primary, ...pick.fallbacks]) models.add(c.model);
      } catch { /* discovery optional for listing */ }
    }
    return [...models];
  }

  private async ensureReady(): Promise<{ api: ApiPromise; signer: KeyringPair }> {
    if (this.api && this.signer) return { api: this.api, signer: this.signer };
    this.initPromise ??= (async () => {
      await computeChannel.ready();
      this.signer ??= await loadSignerFromConfig(
        this.opts.signerConfig ?? {
          signerUri: process.env.FLOP_SIGNER_URI,
          keystorePath: process.env.FLOP_KEYSTORE_PATH,
          keystorePassword: process.env.FLOP_KEYSTORE_PASSWORD,
        },
      );
      if (!this.api) {
        this.api = await connectFlopApi(this.opts.rpcUrl ?? process.env.FLOP_RPC_URL ?? FLOP_ENDPOINTS.testnet);
        this.ownsApi = true;
      }
    })();
    try {
      await this.initPromise;
    } catch (e) {
      this.initPromise = undefined;
      throw e;
    }
    return { api: this.api!, signer: this.signer! };
  }

  private async getFinalizedBlockCached(): Promise<bigint | null> {
    if (!this.api) return null;
    const now = Date.now();
    if (this.finalizedBlockCache && now - this.finalizedBlockCache.fetchedAtMs < DEFAULT_FINALIZED_BLOCK_CACHE_MS) {
      return this.finalizedBlockCache.block;
    }
    try {
      const head = await this.api.rpc.chain.getFinalizedHead();
      const header = await this.api.rpc.chain.getHeader(head);
      const block = BigInt(header.number.toString());
      this.finalizedBlockCache = { block, fetchedAtMs: now };
      return block;
    } catch {
      return this.finalizedBlockCache?.block ?? null;
    }
  }

  private discover(): Promise<PickResult> {
    return pickMiners({
      poolUrl: this.opts.poolUrl,
      turns: this.opts.targetTurns,
      budgetFlop: this.opts.budgetFlop,
      direct: this.opts.direct,
      userAgent: this.userAgent,
    });
  }

  private withSessionLock<T>(sessionId: string, fn: () => Promise<T>): Promise<T> {
    const prev = this.locks.get(sessionId) ?? Promise.resolve();
    const run = prev.catch(() => undefined).then(fn);
    const tracked = run.catch(() => undefined).finally(() => {
      if (this.locks.get(sessionId) === tracked) this.locks.delete(sessionId);
    });
    this.locks.set(sessionId, tracked);
    return run;
  }

  /** Serializes single-wallet extrinsic submissions to avoid Substrate nonce collisions (1014). */
  private withSignerLock<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.signerLock.catch(() => undefined).then(fn);
    this.signerLock = run.catch(() => undefined);
    return run;
  }

  private async ensureSessionCapacity(incomingSessionId: string): Promise<void> {
    if (this.sessions.has(incomingSessionId) || this.sessions.size < this.maxActiveSessions) return;
    let oldestId: string | undefined;
    let oldestTs = Infinity;
    for (const [id, ch] of this.sessions.entries()) {
      if (id === incomingSessionId || this.locks.has(id)) continue;
      if (ch.lastActiveAtMs < oldestTs) {
        oldestTs = ch.lastActiveAtMs;
        oldestId = id;
      }
    }
    if (!oldestId) {
      throw Object.assign(new Error(`Maximum active sessions (${this.maxActiveSessions}) reached; retry shortly`), { status: 429 });
    }
    this.opts.onLog?.(`evicting idle session=${oldestId} to stay within maxActiveSessions=${this.maxActiveSessions}`);
    await this.closeSession(oldestId);
  }

  private async openChannelForSession(sessionId: string, excludeEndpoint?: string): Promise<ManagedChannel> {
    await this.ensureSessionCapacity(sessionId);
    const { api, signer } = await this.ensureReady();
    const pick = await this.discover();
    const ordered: PickResult =
      excludeEndpoint && pick.primary.endpoint === excludeEndpoint && pick.fallbacks.length > 0
        ? { ...pick, primary: pick.fallbacks[0]!, fallbacks: [...pick.fallbacks.slice(1), pick.primary] }
        : pick;
    const { value } = await selectWithFailover(
      ordered,
      (candidate) => this.openOnCandidate(api, signer, sessionId, candidate, ordered),
      (from, _e, to) => this.opts.onLog?.(`failover session=${sessionId} from=${from.endpoint} to=${to.endpoint}`),
    );
    return value;
  }

  /** Pre-chain liveness probe: verifies miner is ready and extracts its live enclave key before spending gas. */
  private async probeMinerPreOpen(
    candidate: MinerCandidate,
    genesisHash: Uint8Array,
    identity: Omit<computeChannel.VerifiedModelIdentity, "backendModelName">,
  ): Promise<Uint8Array> {
    const fetchWithUa: typeof fetch = (input, init) => {
      const headers = new Headers(init?.headers);
      headers.set("User-Agent", this.userAgent);
      return fetch(input, { ...init, headers });
    };
    try {
      const { challenge, proof } = await computeChannel.requestSessionInfoProof(candidate.endpoint, fetchWithUa, AbortSignal.timeout(15_000), 1);
      const raw = proof as Record<string, any>;
      if (!raw || raw.ready !== true || typeof raw.enclave_key !== "string" || !/^[0-9a-f]{64}$/.test(raw.enclave_key)) {
        throw new FailoverCandidateError(`Miner ${candidate.endpoint} info-proof reports not ready`);
      }
      const liveEnclaveKey = hexToU8a(`0x${raw.enclave_key}`);
      const proofSlug = typeof raw.model_identity?.requested_slug === "string" ? raw.model_identity.requested_slug : undefined;
      if (proofSlug && !modelSlugMatches(proofSlug, identity.requestedSlug)) {
        throw new FailoverCandidateError(`Miner ${candidate.endpoint} model slug mismatch (${proofSlug} != ${identity.requestedSlug})`);
      }
      const backendModelName = typeof raw.model_identity?.backend_model_name === "string" ? raw.model_identity.backend_model_name : "";
      const verified = computeChannel.verifyProvenSessionInfo(
        { challenge, proof },
        {
          genesisHash,
          account: decodeAddress(candidate.miner),
          minerAddress: candidate.miner,
          enclaveKey: liveEnclaveKey,
          modelIdentity: { ...identity, requestedSlug: proofSlug ?? identity.requestedSlug, backendModelName },
        },
      );
      if (!verified.isReady) throw new FailoverCandidateError(`Miner ${candidate.endpoint} not ready`);
      return liveEnclaveKey;
    } catch (proofErr) {
      if (proofErr instanceof FailoverCandidateError) throw proofErr;
      try {
        const info = await computeChannel.fetchMinerSessionInfo(candidate.endpoint, { "User-Agent": this.userAgent }, AbortSignal.timeout(15_000));
        if (!info.isReady || !computeChannel.sameSessionAccount(info.minerAddress, candidate.miner)) {
          throw new FailoverCandidateError(`Miner ${candidate.endpoint} unready or identity mismatch`);
        }
        return info.enclaveKey;
      } catch (infoErr) {
        throw new FailoverCandidateError(
          `Pre-open probe failed for ${candidate.endpoint}: ${proofErr instanceof Error ? proofErr.message : String(proofErr)}`,
          { cause: infoErr },
        );
      }
    }
  }

  private async assertSufficientBalance(
    api: ApiPromise,
    head: any,
    at: Awaited<ReturnType<ApiPromise["at"]>>,
    signer: KeyringPair,
    openParams: computeChannel.OfferOpenParams,
  ): Promise<void> {
    const account = (await (at.query.system as Record<string, any>).account(signer.address)) as any;
    const consts = at.consts as unknown as Record<string, Record<string, { toString(): string }>>;
    const ed = BigInt(consts.balances?.existentialDeposit?.toString() ?? "0");
    const free = BigInt(account.data.free.toString());
    const frozen = BigInt(account.data.frozen?.toString() ?? account.data.miscFrozen?.toString() ?? "0");
    const reserved = BigInt(account.data.reserved.toString());
    const preserved = bigMax(ed, bigMax(0n, frozen - reserved));

    const [method, args] = computeChannel.offerOpenCall(openParams);
    let estimatedFee = 0n;
    try {
      const tx = (api.tx.computeChannel as Record<string, (...a: unknown[]) => any>)[method]!(...args);
      const info = await tx.paymentInfo(signer.address, { blockHash: head });
      const spotFee = BigInt(info.partialFee.toString());
      estimatedFee = spotFee + (spotFee * 4n) / 100n;
    } catch {
      estimatedFee = flopToRaw(0.05);
    }
    const required = openParams.escrow + estimatedFee + preserved;
    if (free < required) {
      throw Object.assign(
        new Error(`Insufficient finalized FLOP balance: free=${free}, required=${required} (escrow=${openParams.escrow}, fee~=${estimatedFee}, preserved=${preserved})`),
        { nonRetryable: true },
      );
    }
  }

  private async readOptionalModelArch(
    at: Awaited<ReturnType<ApiPromise["at"]>>,
    modelHash: Uint8Array,
  ): Promise<computeChannel.ModelArch | null> {
    try {
      const reg = at.query.modelRegistry as Record<string, any>;
      const raw = reg.modelArches ? await reg.modelArches(modelHash) : reg.modelArch ? await reg.modelArch(modelHash) : null;
      return tryDecodeModelArch(raw);
    } catch {
      return null;
    }
  }

  private async openOnCandidate(
    api: ApiPromise,
    signer: KeyringPair,
    sessionId: string,
    candidate: MinerCandidate,
    pick: PickResult,
  ): Promise<ManagedChannel> {
    if (this.maxFeeMultiplierRaw > 0n) {
      computeChannel.assertFeeMultiplierWithin(await computeChannel.readNextFeeMultiplier(api), this.maxFeeMultiplierRaw, "session open");
    }

    const head = await api.rpc.chain.getFinalizedHead();
    const [at, header] = await Promise.all([api.at(head), api.rpc.chain.getHeader(head)]);
    const finalizedBlock = BigInt(header.number.toString());
    this.finalizedBlockCache = { block: finalizedBlock, fetchedAtMs: Date.now() };
    const consts = at.consts as unknown as Record<string, Record<string, { toString(): string }>>;
    const blockMs = BigInt(consts.babe!.expectedBlockTime!.toString());
    const basePerTurn = BigInt(consts.computeChannel!.basePerTurn!.toString());
    const maxSettlementTurns = Number(consts.computeChannel!.maxSettlementTurns!.toString());
    const genesisHash = api.genesisHash.toU8a();

    const identity = await this.resolveVerifiedModel(at, candidate);
    const liveEnclaveKey = await this.probeMinerPreOpen(candidate, genesisHash, identity);
    const modelArch = await this.readOptionalModelArch(at, identity.modelHash);

    const archHashes = (at.query.modelRegistry as Record<string, any>).modelArchHashes;
    const profiles = (at.query.meteringVerifier as Record<string, any> | undefined)?.hybridProfiles;
    const arch = archHashes && profiles ? await archHashes(identity.modelHash) : null;
    const structuredChatOnly = Boolean(arch?.isSome && (await profiles(arch.unwrap())).isSome);

    const escrowRaw = flopToRaw(Math.max(this.opts.budgetFlop ?? pick.recommendedMultiTurnEscrowFlop, candidate.minEscrowFlop ?? 0));
    if (escrowRaw <= 0n) throw new Error("Escrow budget must be positive");

    const signedOffer = await this.findSignedOffer(
      api, at, genesisHash, finalizedBlock, blockMs, maxSettlementTurns, candidate, identity, liveEnclaveKey, escrowRaw, pick.indexerUrl,
    );
    if (!signedOffer) {
      throw new FailoverCandidateError(`No live signed offer matching enclave key for ${candidate.miner} (${candidate.endpoint})`);
    }

    const sessionKey = computeChannel.SessionKey.fromSeed(randomAsU8a(32));
    const acceptance: computeChannel.OfferAcceptance = {
      agent: signer.address,
      offer: signedOffer.offer,
      measuredRoot: identity.measuredRoot,
      decodePolicyHash: identity.decodePolicyHash,
      agentKey: sessionKey.publicKey,
      escrow: escrowRaw,
    };
    const openParams: computeChannel.OfferOpenParams = {
      ...acceptance,
      minerSignature: signedOffer.minerSignature,
      agentSignature: computeChannel.signOfferAcceptance(genesisHash, acceptance, sessionKey),
    };
    const chain = new computeChannel.ComputeChannelChainClient(new computeChannel.FlopChainSubmitter(api, signer, true));

    // Serialize balance check + extrinsic submission under single-wallet signer lock.
    const opened = await this.withSignerLock(async () => {
      const freshHead = await api.rpc.chain.getFinalizedHead();
      const freshAt = await api.at(freshHead);
      await this.assertSufficientBalance(api, freshHead, freshAt, signer, openParams);
      try {
        return await chain.openChannelWithOffer(openParams);
      } catch (err) {
        const expectedId = u8aToHex(computeChannel.channelIdV1(genesisHash, decodeAddress(signer.address), decodeAddress(candidate.miner), signedOffer.offer.nonce));
        throw new PostOpenChannelError(`openChannelWithOffer submission failed: ${err instanceof Error ? err.message : String(err)}`, expectedId, err);
      }
    });

    // Funding guard: once openChannelWithOffer has been broadcast, never silently failover to another miner.
    const channelIdHex = u8aToHex(opened.channelId);
    try {
      const fallbackMaxChannelGn = parseMaxChannelGn(candidate.maxChannelGn ?? pick.maxChannelGn);
      const onChain = await this.waitForOpenChannel(api, opened.channelId, fallbackMaxChannelGn);
      const baseHeaders = { "User-Agent": this.userAgent, "x-flop-session-key": u8aToHex(onChain.enclaveKey) };
      const initialChallenge = await this.fetchChallenge(candidate.endpoint, baseHeaders);
      const { requestHeaders, authFetch } = createAuthedMinerFetch({
        endpoint: candidate.endpoint,
        channelId: opened.channelId,
        sessionKey,
        baseHeaders,
        initialChallenge,
      });

      const info = await computeChannel.fetchMinerSessionInfo(
        candidate.endpoint,
        { ...baseHeaders, ...requestHeaders("GET", "/session/info", "") },
        AbortSignal.timeout(30_000),
        authFetch,
      );
      if (!info.isReady || !computeChannel.sameSessionAccount(info.minerAddress, candidate.miner) || !computeChannel.u8aEq(info.enclaveKey, onChain.enclaveKey) || !info.modelIdentity) {
        throw new Error(`Miner ${candidate.endpoint} failed readiness or identity verification after open`);
      }
      await computeChannel.notifyMinerOpen(candidate.endpoint, opened.channelId, sessionKey.publicKey, baseHeaders, AbortSignal.timeout(60_000), requestHeaders, authFetch);

      const managed: ManagedChannel = {
        sessionId,
        channelId: opened.channelId,
        channelIdHex,
        miner: candidate.miner,
        endpoint: candidate.endpoint,
        model: info.modelIdentity.requestedSlug || candidate.model,
        session: undefined as unknown as computeChannel.ChannelSession,
        baseHeaders,
        requestHeaders,
        authFetch,
        structuredChatOnly,
        escrowRaw: onChain.escrow,
        basePerTurn,
        pricePerGn: onChain.pricePerGn,
        openedAtBlock: onChain.openedAtBlock,
        authoredOpenedAtBlock: onChain.authoredOpenedAtBlock,
        maxDurationBlocks: onChain.maxDurationBlocks,
        snapshotCap: onChain.snapshotCap,
        maxSettleableGn: onChain.maxSettleableGn,
        modelArch,
        maxTurns: Math.min(signedOffer.offer.maxTurns, candidate.maxTurns ?? signedOffer.offer.maxTurns),
        safePromptTokens: pick.safePromptTokens,
        maxContextTokens: pick.maxContextTokens,
        turnsCompleted: 0,
        maxObservedTurnGn: 0n,
        maxObservedGnPerToken: 0n,
        lastActiveAtMs: Date.now(),
      };

      const transport = new computeChannel.HttpSessionTransport(candidate.endpoint, this.turnTimeoutMs, {
        headers: baseHeaders,
        requestHeaders,
        fetchImpl: authFetch,
        onFrame: (frame) => {
          if (frame.type === "chunk" && frame.kind === "output" && managed.onDelta) {
            managed.streamDecoder ??= new TextDecoder("utf-8", { fatal: false });
            const text = managed.streamDecoder.decode(hexToU8a(frame.data), { stream: true });
            if (text) managed.onDelta(text, managed.model);
          }
        },
      });
      transport.bind(opened.channelId);
      managed.session = computeChannel.ChannelSession.fromOpenChannel(
        { chain, transport, enclaveKey: onChain.enclaveKey, agentKey: sessionKey, measuredRoot: identity.measuredRoot, modelIdentity: info.modelIdentity, maxUnackedGn: info.maxUnackedGn, basePerTurn },
        { channelId: opened.channelId, decodePolicyHash: identity.decodePolicyHash, escrow: onChain.escrow, pricePerGn: onChain.pricePerGn },
      );
      this.opts.onLog?.(
        `opened session=${sessionId} channel=${channelIdHex} miner=${candidate.endpoint} endBlock=${onChain.openedAtBlock + onChain.maxDurationBlocks}${onChain.maxSettleableGn ? ` maxSettleableGn=${onChain.maxSettleableGn}` : ""}`,
      );
      return managed;
    } catch (err) {
      throw new PostOpenChannelError(err instanceof Error ? err.message : String(err), channelIdHex, err);
    }
  }

  private async resolveVerifiedModel(at: Awaited<ReturnType<ApiPromise["at"]>>, c: MinerCandidate): Promise<Omit<computeChannel.VerifiedModelIdentity, "backendModelName">> {
    const reg = at.query.modelRegistry as Record<string, any>;
    const wantPrec = c.precision ? computeChannel.modelPrecisionCode(c.precision) : undefined;
    for (const [key, raw] of (await reg.models.entries()) as Array<[any, any]>) {
      if (!raw.isSome) continue;
      const entry = raw.unwrap();
      if (entry.status.toString() !== "Verified") continue;
      const modelHash = asBytes(key.args[0]);
      const name = chainText(entry.get?.("modelName") ?? entry.modelName);
      const match = c.modelHash
        ? u8aToHex(modelHash).toLowerCase() === c.modelHash.toLowerCase()
        : name.toLowerCase() === c.model.toLowerCase() || name.split("/").pop()?.toLowerCase() === c.model.split("/").pop()?.toLowerCase();
      if (!match) continue;
      const polRaw = await reg.allowedDecodePolicies(modelHash);
      const policy = polRaw.isSome ? Array.from(polRaw.unwrap() as Iterable<unknown>, asBytes)[0] : undefined;
      if (!policy) continue;
      for (const p of entry.supportedPrecisions as Iterable<unknown>) {
        const code = computeChannel.modelPrecisionCode(String(p));
        if (wantPrec !== undefined && code !== wantPrec) continue;
        const root = await reg.measuredRoots(modelHash, PRECISIONS[code]);
        if (root.isSome) {
          return { requestedSlug: c.model, registryModel: name, registryVersion: chainText(entry.get?.("version") ?? entry.version), modelHash, measuredRoot: asBytes(root.unwrap()), decodePolicyHash: policy, precision: code };
        }
      }
    }
    throw new FailoverCandidateError(`Model ${c.model} not found as Verified in modelRegistry`);
  }

  private async findSignedOffer(
    api: ApiPromise,
    at: Awaited<ReturnType<ApiPromise["at"]>>,
    genesisHash: Uint8Array,
    block: bigint,
    blockMs: bigint,
    maxTurns: number,
    c: MinerCandidate,
    id: Omit<computeChannel.VerifiedModelIdentity, "backendModelName">,
    liveEnclaveKey: Uint8Array,
    escrowRaw: bigint,
    indexerUrl?: string,
  ): Promise<computeChannel.SignedSessionOffer | null> {
    const declaredBlocks = c.maxDurationBlocks
      ? BigInt(c.maxDurationBlocks)
      : c.maxDurationSeconds
        ? (BigInt(c.maxDurationSeconds) * 1000n) / blockMs
        : undefined;
    const minDuration = declaredBlocks && declaredBlocks < 300n ? declaredBlocks : 300n;
    const fitsLiveTerms = ({ offer }: computeChannel.SignedSessionOffer) =>
      !offer.forward &&
      computeChannel.u8aEq(offer.enclaveKey, liveEnclaveKey) &&
      offer.expiry > block + 12n &&
      offer.maxDuration >= minDuration &&
      offer.maxTurns >= 1 &&
      offer.maxTurns <= maxTurns &&
      offer.minEscrow <= escrowRaw;

    const offers: computeChannel.SignedSessionOffer[] = [];
    if (indexerUrl) {
      try {
        const listed = await listDirectSessionOffers({ api, indexerUrl, miner: c.miner, modelHash: id.modelHash, precision: id.precision, maxFlop: escrowRaw });
        offers.push(...listed.offers.filter(fitsLiveTerms));
      } catch { /* fall through to on-demand miner offer */ }
    }
    if (offers.length === 0) {
      try {
        const res = await fetch(`${c.endpoint}/session/offer`, {
          method: "POST",
          headers: { "User-Agent": this.userAgent, Accept: "application/json", "Content-Type": "application/json" },
          body: "{}",
          redirect: "error",
          signal: AbortSignal.timeout(10_000),
        });
        if (res.status === 429 || res.status === 503) {
          throw new FailoverCandidateError(`Miner ${c.endpoint} /session/offer returned HTTP ${res.status}`);
        }
        const parsed = res.ok ? parseOfferRow(await res.json()) : null;
        if (parsed && fitsLiveTerms(parsed)) {
          const feeProfile = await computeChannel.newSessionOfferFeeProfile(at);
          const { offer, minerSignature } = parsed;
          const used = await (at.query.computeChannel as Record<string, any>).usedOfferNonces(c.miner, offer.nonce);
          if (
            !used.isSome &&
            offer.feeProfile === feeProfile &&
            computeChannel.sameSessionAccount(offer.miner, c.miner) &&
            computeChannel.u8aEq(offer.modelHash, id.modelHash) &&
            offer.precision === id.precision &&
            computeChannel.verify(decodeAddress(c.miner), computeChannel.sessionOfferMessage(genesisHash, offer), minerSignature)
          ) {
            offers.push(parsed);
          }
        }
      } catch (err) {
        if (err instanceof FailoverCandidateError) throw err;
      }
    }
    return sortCandidateOffers(offers, this.opts.targetTurns)[0] ?? null;
  }

  private async waitForOpenChannel(api: ApiPromise, channelId: Uint8Array, fallbackMaxChannelGn?: bigint) {
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline) {
      const head = await api.rpc.chain.getFinalizedHead();
      const [at, header] = await Promise.all([api.at(head), api.rpc.chain.getHeader(head)]);
      const block = BigInt(header.number.toString());
      this.finalizedBlockCache = { block, fetchedAtMs: Date.now() };
      const q = at.query.computeChannel as Record<string, any>;
      const raw = await q.channels(channelId);
      if (raw.isSome) {
        const ch = raw.unwrap();
        if (ch.state.type === "Open") {
          const hw = at.query.hwCalibration as Record<string, any> | undefined;
          const [fwd, pinned, snapRaw, authoredRaw, burstRaw] = await Promise.all([
            q.forwardPositions?.(channelId),
            computeChannel.runtimePinsChannelPrice(at) ? q.channelPricePerGn(channelId) : undefined,
            q.channelCalibrationSnapshots?.(channelId).catch(() => null),
            q.channelAuthoredOpenedAt?.(channelId).catch(() => null),
            hw?.benchmarkBurstCaps?.(ch.miner).catch(() => null),
          ]);
          const openedAtBlock = BigInt(ch.openedAt.toString());
          const authoredOpenedAtBlock = BigInt((authoredRaw?.isSome ? authoredRaw.unwrap() : ch.openedAt).toString());
          const maxDurationBlocks = BigInt(ch.sla.maxDuration.toString());
          const snapshotCap = snapRaw?.isSome ? BigInt(snapRaw.unwrap().capGflopsPerSec.toString()) : null;
          const burstQueried = burstRaw !== null && burstRaw !== undefined;
          let currentCap: bigint | null = null;
          if (burstRaw?.isSome) {
            const cur = burstRaw.unwrap();
            const consts = at.consts as unknown as Record<string, Record<string, { toString(): string }>>;
            const lease = BigInt(consts.hwCalibration?.calibrationLeaseBlocks?.toString() ?? "0");
            if (lease === 0n || block < BigInt(cur.acceptedAt.toString()) + lease) {
              currentCap = BigInt(cur.capGflopsPerSec.toString());
            }
          }
          const effectiveCap = resolveEffectiveCap(snapshotCap, { queried: burstQueried, currentCap });
          const maxSettleableGn = computeMaxSettleableGn(effectiveCap, effectiveCap, maxDurationBlocks, fallbackMaxChannelGn);
          return {
            block,
            enclaveKey: asBytes(ch.enclaveKey),
            escrow: BigInt(ch.escrow.toString()),
            openedAtBlock,
            authoredOpenedAtBlock,
            maxDurationBlocks,
            snapshotCap,
            maxSettleableGn,
            pricePerGn: computeChannel.resolveChannelPricePerGn({ forward: Boolean(fwd?.isSome), pinned: pinned?.isSome ? BigInt(pinned.unwrap().toString()) : null }),
          };
        }
        if (ch.state.type !== "PendingAck") throw new Error(`Unexpected channel state: ${ch.state.type}`);
      }
      await new Promise((r) => setTimeout(r, 1_000));
    }
    throw new Error("Timed out waiting for finalized Open channel");
  }

  private async fetchChallenge(endpoint: string, headers: Record<string, string>): Promise<string> {
    const probe = await fetch(`${endpoint}/session/info`, { headers, redirect: "error", signal: AbortSignal.timeout(15_000) });
    const challenge = probe.headers.get("x-flop-session-challenge");
    await probe.body?.cancel();
    if (!challenge) throw new Error(`Miner ${endpoint} did not return x-flop-session-challenge`);
    return challenge;
  }

  private async isChannelClosedOnChain(channelId: Uint8Array): Promise<boolean> {
    if (!this.api) return false;
    try {
      const head = await this.api.rpc.chain.getFinalizedHead();
      const at = await this.api.at(head);
      const raw = await (at.query.computeChannel as Record<string, any>).channels(channelId);
      if (!raw.isSome) return true;
      return raw.unwrap().state.type !== "Open";
    } catch {
      return false;
    }
  }

  /** Single finalized snapshot inspection for cooling/expiry eligibility (never blocks). */
  private async inspectCloseEligibility(
    ch: ManagedChannel,
    aggregateGn: bigint,
  ): Promise<{ alreadyClosed: boolean; currentBlock: bigint; cooling: CoolingStatus }> {
    if (!this.api) {
      const fallback = evaluateCoolingStatus({
        aggregateGn: 0n,
        cap: ch.snapshotCap,
        currentBlock: ch.openedAtBlock,
        openedAtBlock: ch.openedAtBlock,
        authoredOpenedAtBlock: ch.authoredOpenedAtBlock,
        maxDurationBlocks: ch.maxDurationBlocks,
      });
      return { alreadyClosed: false, currentBlock: ch.openedAtBlock, cooling: fallback };
    }
    const head = await this.api.rpc.chain.getFinalizedHead();
    const [at, header] = await Promise.all([this.api.at(head), this.api.rpc.chain.getHeader(head)]);
    const currentBlock = BigInt(header.number.toString());
    this.finalizedBlockCache = { block: currentBlock, fetchedAtMs: Date.now() };
    const q = at.query.computeChannel as Record<string, any>;
    const raw = await q.channels(ch.channelId);
    if (!raw.isSome || raw.unwrap().state.type !== "Open") {
      return {
        alreadyClosed: true,
        currentBlock,
        cooling: evaluateCoolingStatus({
          aggregateGn: 0n,
          cap: ch.snapshotCap,
          currentBlock,
          openedAtBlock: ch.openedAtBlock,
          authoredOpenedAtBlock: ch.authoredOpenedAtBlock,
          maxDurationBlocks: ch.maxDurationBlocks,
        }),
      };
    }
    const c = raw.unwrap();
    const openedAtBlock = BigInt(c.openedAt.toString());
    const maxDurationBlocks = BigInt(c.sla.maxDuration.toString());
    const hw = at.query.hwCalibration as Record<string, any> | undefined;
    const [snapRaw, authoredRaw, capRaw] = await Promise.all([
      q.channelCalibrationSnapshots?.(ch.channelId).catch(() => null),
      q.channelAuthoredOpenedAt?.(ch.channelId).catch(() => null),
      hw?.benchmarkBurstCaps?.(c.miner).catch(() => null),
    ]);
    const consts = at.consts as unknown as Record<string, Record<string, { toString(): string }>>;
    const lease = BigInt(consts.hwCalibration?.calibrationLeaseBlocks?.toString() ?? "0");
    const snapCap = snapRaw?.isSome ? BigInt(snapRaw.unwrap().capGflopsPerSec.toString()) : ch.snapshotCap;
    const burstQueried = capRaw !== null && capRaw !== undefined;
    const curRaw = capRaw?.isSome ? capRaw.unwrap() : null;
    const curCap = curRaw && (lease === 0n || currentBlock < BigInt(curRaw.acceptedAt.toString()) + lease)
      ? BigInt(curRaw.capGflopsPerSec.toString())
      : null;
    const cap = resolveEffectiveCap(snapCap, { queried: burstQueried, currentCap: curCap });
    const authoredOpenedAtBlock = BigInt((authoredRaw?.isSome ? authoredRaw.unwrap() : ch.authoredOpenedAtBlock).toString());
    const cooling = evaluateCoolingStatus({
      aggregateGn,
      cap,
      currentBlock,
      openedAtBlock,
      authoredOpenedAtBlock,
      maxDurationBlocks,
    });
    return { alreadyClosed: false, currentBlock, cooling };
  }

  private async waitForClosedOnChain(channelId: Uint8Array, waitMs: number): Promise<boolean> {
    const deadline = Date.now() + waitMs;
    while (Date.now() <= deadline) {
      if (await this.isChannelClosedOnChain(channelId)) return true;
      await new Promise((r) => setTimeout(r, 1_000));
    }
    return false;
  }

  private async needsProactiveRollover(
    ch: ManagedChannel,
    messages: readonly ChatMessage[],
    maxTokens: number = DEFAULT_MAX_COMPLETION_TOKENS,
  ): Promise<boolean> {
    if (ch.turnsCompleted >= ch.maxTurns) return true;
    const finalizedBlock = await this.getFinalizedBlockCached();
    if (finalizedBlock !== null && isChannelNearExpiry(ch.openedAtBlock + ch.maxDurationBlocks, finalizedBlock, this.rolloverMarginBlocks)) {
      return true;
    }
    if (ch.turnsCompleted > 0) {
      const guarded = guardMessages(messages, {
        safePromptTokens: ch.safePromptTokens,
        maxContextTokens: ch.maxContextTokens,
        maxTokens,
        tokenEstimateScale: ch.observedTokenScale,
      });
      const estNextGn = estimateNextTurnGn({
        modelArch: ch.modelArch,
        promptTokens: guarded.estimatedPromptTokens,
        maxCompletionTokens: guarded.effectiveMaxTokens,
        maxObservedTurnGn: ch.maxObservedTurnGn,
        maxObservedGnPerToken: ch.maxObservedGnPerToken,
      });
      if (wouldExceedMaxSettleableGn(ch.session.aggregateGn(), estNextGn, ch.maxSettleableGn, ch.turnsCompleted)) {
        return true;
      }
      if (estNextGn > 0n) {
        const projected = computeChannel.forceSettlePayable(ch.basePerTurn, ch.turnsCompleted + 1, ch.session.aggregateGn() + estNextGn, ch.pricePerGn);
        if (projected > ch.escrowRaw) return true;
      }
    }
    return false;
  }

  async canAcceptNextTurn(
    sessionId: string,
    currentMessages: ChatMessage[],
    estimatedFollowUpChars = 1600,
  ): Promise<boolean> {
    const ch = this.sessions.get(sessionId);
    if (!ch) return true;
    const syntheticMessages: ChatMessage[] = [
      ...currentMessages,
      { role: "user", content: "x".repeat(Math.max(0, Math.trunc(estimatedFollowUpChars))) },
    ];
    return !(await this.needsProactiveRollover(ch, syntheticMessages, DEFAULT_MAX_COMPLETION_TOKENS));
  }

  async chatCompletion(request: SessionChatRequest): Promise<SessionChatResponse> {
    if (this.closingAll) {
      throw Object.assign(new Error("Session manager is shutting down"), { status: 503 });
    }
    return this.withSessionLock(request.sessionId, async () => {
      if (this.closingAll) throw Object.assign(new Error("Session manager is shutting down"), { status: 503 });

      let ch = this.sessions.get(request.sessionId);
      let rolledOver = false;
      if (ch && (await this.needsProactiveRollover(ch, request.messages, request.maxTokens ?? DEFAULT_MAX_COMPLETION_TOKENS))) {
        if (request.allowRollover === false && ch.turnsCompleted > 0) {
          const closeSummary = await this.closeManaged(ch);
          this.sessions.delete(request.sessionId);
          throw new SessionRolloverLimitError(
            `Channel ${ch.channelIdHex} reached single-channel limit before turn ${ch.turnsCompleted + 1}`,
            closeSummary,
          );
        }
        await this.closeManaged(ch);
        this.sessions.delete(request.sessionId);
        ch = undefined;
        rolledOver = true;
        this.totalRollovers += 1;
      }
      if (!ch) {
        ch = await this.openChannelForSession(request.sessionId);
        this.sessions.set(request.sessionId, ch);
      }

      let emittedDelta = false;
      const trackedRequest: SessionChatRequest = request.onDelta
        ? {
            ...request,
            onDelta: (delta, model) => {
              emittedDelta = true;
              request.onDelta!(delta, model);
            },
          }
        : request;

      try {
        return await this.executeTurn(ch, trackedRequest, rolledOver);
      } catch (error) {
        if (emittedDelta || (!isPaymentRequiredError(error) && !isRetryableMinerError(error))) {
          throw error;
        }
        if (request.allowRollover === false && ch.turnsCompleted > 0) {
          const closeSummary = await this.closeManaged(ch);
          this.sessions.delete(request.sessionId);
          throw new SessionRolloverLimitError(
            `Channel ${ch.channelIdHex} reached single-channel limit: ${error instanceof Error ? error.message : String(error)}`,
            closeSummary,
          );
        }
        const exclude = isRetryableMinerError(error) ? ch.endpoint : undefined;
        await this.closeManaged(ch);
        this.sessions.delete(request.sessionId);
        this.totalRollovers += 1;
        this.opts.onLog?.(`rollover session=${request.sessionId} reason=${error instanceof Error ? error.message : String(error)}`);
        const fresh = await this.openChannelForSession(request.sessionId, exclude);
        this.sessions.set(request.sessionId, fresh);
        return await this.executeTurn(fresh, trackedRequest, true);
      }
    });
  }

  private async executeTurn(ch: ManagedChannel, req: SessionChatRequest, rolledOver: boolean): Promise<SessionChatResponse> {
    const guarded = guardMessages(req.messages, {
      safePromptTokens: ch.safePromptTokens,
      maxContextTokens: ch.maxContextTokens,
      maxTokens: req.maxTokens ?? DEFAULT_MAX_COMPLETION_TOKENS,
      tokenEstimateScale: ch.observedTokenScale,
    });
    const estNextGn = estimateNextTurnGn({
      modelArch: ch.modelArch,
      promptTokens: guarded.estimatedPromptTokens,
      maxCompletionTokens: guarded.effectiveMaxTokens,
      maxObservedTurnGn: ch.maxObservedTurnGn,
      maxObservedGnPerToken: ch.maxObservedGnPerToken,
    });
    if (wouldExceedMaxSettleableGn(ch.session.aggregateGn(), estNextGn, ch.maxSettleableGn, ch.turnsCompleted)) {
      throw Object.assign(new Error("projected aggregateGn exceeds channel maxSettleableGn"), { code: "CHANNEL_ROLLOVER_REQUIRED" });
    }

    const normalizedMessages: ChatMessage[] = guarded.messages.map((m) =>
      m.role === "developer" ? { ...m, role: "system" } : m,
    );
    const envelope: computeChannel.ChatTurnEnvelope = {
      version: ch.structuredChatOnly ? computeChannel.STRUCTURED_CHAT_TURN_VERSION : computeChannel.CHAT_TURN_VERSION,
      model: ch.model,
      messages: normalizedMessages,
      max_tokens: guarded.effectiveMaxTokens,
      ...(req.temperature !== undefined ? { temperature: req.temperature } : {}),
      ...(req.topP !== undefined ? { top_p: req.topP } : {}),
      ...(req.stop !== undefined ? { stop: req.stop } : {}),
      ...(req.seed !== undefined ? { seed: req.seed } : {}),
    };

    const decoder = req.onDelta ? new TextDecoder("utf-8", { fatal: false }) : undefined;
    ch.onDelta = req.onDelta;
    ch.streamDecoder = decoder;
    let receipt: computeChannel.TurnReceipt;
    try {
      receipt = await ch.session.chatTurn(envelope, (r) => {
        const payable = computeChannel.forceSettlePayable(ch.basePerTurn, ch.session.turnsVerified() + 1, ch.session.aggregateGn() + r.gN, ch.pricePerGn);
        if (payable > ch.escrowRaw) throw Object.assign(new Error("turn tariff exceeds escrow"), { code: "CHANNEL_ROLLOVER_REQUIRED" });
      });
    } finally {
      const tail = decoder?.decode();
      if (tail && req.onDelta) req.onDelta(tail, ch.model);
      ch.onDelta = undefined;
      ch.streamDecoder = undefined;
    }

    ch.turnsCompleted = ch.session.turnsVerified();
    if (receipt.gN > ch.maxObservedTurnGn) ch.maxObservedTurnGn = receipt.gN;
    const obsPrompt = receipt.promptTokens !== undefined ? Number(receipt.promptTokens) : guarded.estimatedPromptTokens;
    const obsCompletion = receipt.completionTokens !== undefined ? Number(receipt.completionTokens) : 0;
    const obsTokens = BigInt(Math.max(1, obsPrompt + obsCompletion));
    const obsRate = (receipt.gN + obsTokens - 1n) / obsTokens;
    if (obsRate > ch.maxObservedGnPerToken) ch.maxObservedGnPerToken = obsRate;
    ch.lastActiveAtMs = Date.now();
    this.totalTurns += 1;

    if (receipt.promptTokens !== undefined && receipt.promptTokens > 0n) {
      ch.observedTokenScale = calibrateTokenEstimateScale({
        messages: guarded.messages,
        reportedPromptTokens: Number(receipt.promptTokens),
        previousScale: ch.observedTokenScale,
      });
    }

    let content: string;
    if (computeChannel.isFramedTurnOutput(receipt.output) || envelope.version === computeChannel.STRUCTURED_CHAT_TURN_VERSION) {
      try { content = computeChannel.renderDirectChat(receipt, envelope).content; }
      catch { content = new TextDecoder("utf-8", { fatal: false }).decode(computeChannel.decodeTextTurnOutput(receipt.output)); }
    } else {
      content = new TextDecoder("utf-8", { fatal: false }).decode(computeChannel.decodeTextTurnOutput(receipt.output));
    }

    return {
      sessionId: ch.sessionId,
      channelId: ch.channelIdHex,
      miner: ch.miner,
      endpoint: ch.endpoint,
      model: ch.model,
      content,
      finishReason: receipt.finishReason ?? "stop",
      promptTokens: receipt.promptTokens !== undefined ? Number(receipt.promptTokens) : guarded.estimatedPromptTokens,
      completionTokens: receipt.completionTokens !== undefined ? Number(receipt.completionTokens) : 0,
      turnGn: receipt.gN,
      aggregateGn: ch.session.aggregateGn(),
      maxSettleableGn: ch.maxSettleableGn,
      turnsCompleted: ch.turnsCompleted,
      rolledOver,
      droppedMessages: guarded.droppedMessages,
    };
  }

  private async submitCooperativeCloseNow(ch: ManagedChannel, turns: number, aggregateGn: bigint): Promise<SessionCloseSummary> {
    try {
      const settled = await ch.session.closeCooperative(async (claim) => {
        try {
          const wire = await computeChannel.notifyMinerClose(
            ch.endpoint,
            claim,
            ch.baseHeaders,
            AbortSignal.timeout(CLOSE_TIMEOUT_MS),
            ch.requestHeaders,
            ch.authFetch,
          );
          if (wire) {
            return {
              channelId: hexToU8a(wire.channelId),
              minerPaid: BigInt(wire.minerPaid),
              burned: BigInt(wire.burned),
              aggregateGn: BigInt(wire.aggregateGn),
              cooperative: Boolean(wire.cooperative),
              txHash: wire.txHash,
            };
          }
          if (await this.waitForClosedOnChain(ch.channelId, CLOSE_FINALITY_POLL_MS)) {
            return { channelId: claim.channelId, minerPaid: claim.payable, burned: 0n, aggregateGn: claim.aggregateGn, cooperative: true, txHash: "" };
          }
          throw new CooperativeRetirementPendingError("miner accepted async close; awaiting finalized settlement");
        } catch (err) {
          if (err instanceof CooperativeRetirementPendingError) throw err;
          const status = extractHttpStatus(err);
          const isPending =
            err instanceof computeChannel.RetirementAccepted ||
            status === 409 ||
            (err instanceof Error && ["AbortError", "TimeoutError", "TurnTimeoutError"].includes(err.name));
          if (isPending) {
            if (await this.waitForClosedOnChain(ch.channelId, CLOSE_FINALITY_POLL_MS)) {
              return { channelId: claim.channelId, minerPaid: claim.payable, burned: 0n, aggregateGn: claim.aggregateGn, cooperative: true, txHash: "" };
            }
            throw new CooperativeRetirementPendingError(err instanceof Error ? err.message : String(err));
          }
          throw err;
        }
      });

      this.totalCooperativeCloses += 1;
      const summary: SessionCloseSummary = {
        sessionId: ch.sessionId,
        channelId: ch.channelIdHex,
        miner: ch.miner,
        turnsCompleted: turns,
        aggregateGn,
        status: "settled",
        cooperative: true,
        txHash: settled.txHash || undefined,
      };
      this.opts.onLog?.(`closed session=${ch.sessionId} channel=${ch.channelIdHex} turns=${turns} status=settled`);
      return summary;
    } catch (error) {
      if (error instanceof CooperativeRetirementPendingError) {
        this.totalCooperativeCloses += 1;
        this.opts.onLog?.(`closed session=${ch.sessionId} channel=${ch.channelIdHex} turns=${turns} status=retirement_accepted`);
        return { sessionId: ch.sessionId, channelId: ch.channelIdHex, miner: ch.miner, turnsCompleted: turns, aggregateGn, status: "retirement_accepted", cooperative: true };
      }
      throw error;
    }
  }

  private async closeManaged(ch: ManagedChannel): Promise<SessionCloseSummary> {
    const turns = ch.session.turnsVerified();
    const aggregateGn = ch.session.aggregateGn();
    if (turns === 0) {
      return { sessionId: ch.sessionId, channelId: ch.channelIdHex, miner: ch.miner, turnsCompleted: 0, aggregateGn: 0n, status: "unused", cooperative: false };
    }

    const { alreadyClosed, cooling } = await this.inspectCloseEligibility(ch, aggregateGn);
    if (alreadyClosed) {
      this.totalCooperativeCloses += 1;
      return { sessionId: ch.sessionId, channelId: ch.channelIdHex, miner: ch.miner, turnsCompleted: turns, aggregateGn, status: "settled", cooperative: true };
    }

    if (cooling.allowed) {
      return this.submitCooperativeCloseNow(ch, turns, aggregateGn);
    }

    // Channel still cooling: never send premature /session/close or unilateral force_settle.
    // Move to background Deferred Cooperative Close queue so the session can open a new channel immediately.
    if (!cooling.expired && !cooling.unrecoverable) {
      this.pendingCloses.enqueue(
        {
          channel: ch,
          channelIdHex: ch.channelIdHex,
          sessionId: ch.sessionId,
          miner: ch.miner,
          turnsCompleted: turns,
          aggregateGn,
          remainingBlocks: cooling.remainingBlocks,
          endBlock: cooling.endBlock,
          enqueuedAtMs: Date.now(),
        },
        cooling.remainingBlocks,
      );
      this.opts.onLog?.(
        `deferred-close session=${ch.sessionId} channel=${ch.channelIdHex} turns=${turns} aggregateGn=${aggregateGn} remainingBlocks=${cooling.remainingBlocks}`,
      );
      return {
        sessionId: ch.sessionId,
        channelId: ch.channelIdHex,
        miner: ch.miner,
        turnsCompleted: turns,
        aggregateGn,
        status: "deferred_cooling",
        cooperative: true,
        remainingBlocks: Number(cooling.remainingBlocks),
      };
    }

    this.opts.onLog?.(
      `skip-close session=${ch.sessionId} channel=${ch.channelIdHex} expired=${cooling.expired} unrecoverable=${cooling.unrecoverable} (no unilateral force_settle)`,
    );
    return {
      sessionId: ch.sessionId,
      channelId: ch.channelIdHex,
      miner: ch.miner,
      turnsCompleted: turns,
      aggregateGn,
      status: "deferred_cooling",
      cooperative: false,
      remainingBlocks: 0,
    };
  }

  private recordSettledPendingClose(summary: SessionCloseSummary): void {
    this.settledPendingCloses.set(summary.channelId, summary);
    if (this.settledPendingCloses.size > 64) {
      const oldest = this.settledPendingCloses.keys().next().value;
      if (oldest !== undefined) this.settledPendingCloses.delete(oldest);
    }
  }

  private async sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
    if (ms <= 0 || signal?.aborted) return;
    await new Promise<void>((resolve) => {
      const onAbort = () => {
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      }, ms);
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }

  private async sweepPendingCloses(): Promise<SessionCloseSummary[]> {
    return this.pendingCloses.sweepWithResults<SessionCloseSummary>(async (item) => {
      const { alreadyClosed, cooling } = await this.inspectCloseEligibility(item.channel, item.aggregateGn);
      if (alreadyClosed) {
        this.totalCooperativeCloses += 1;
        this.opts.onLog?.(`deferred-close already-settled channel=${item.channelIdHex}`);
        const summary: SessionCloseSummary = {
          sessionId: item.sessionId,
          channelId: item.channelIdHex,
          miner: item.miner,
          turnsCompleted: item.turnsCompleted,
          aggregateGn: item.aggregateGn,
          status: "settled",
          cooperative: true,
        };
        this.recordSettledPendingClose(summary);
        return { done: true, result: summary };
      }
      if (cooling.expired || cooling.unrecoverable) {
        this.opts.onLog?.(`deferred-close dropped channel=${item.channelIdHex} expired=${cooling.expired} unrecoverable=${cooling.unrecoverable}`);
        const summary: SessionCloseSummary = {
          sessionId: item.sessionId,
          channelId: item.channelIdHex,
          miner: item.miner,
          turnsCompleted: item.turnsCompleted,
          aggregateGn: item.aggregateGn,
          status: "deferred_cooling",
          cooperative: false,
          remainingBlocks: 0,
        };
        this.recordSettledPendingClose(summary);
        return { done: true, result: summary };
      }
      if (cooling.allowed) {
        const summary = await this.submitCooperativeCloseNow(item.channel, item.turnsCompleted, item.aggregateGn);
        this.recordSettledPendingClose(summary);
        return { done: true, result: summary };
      }
      return { done: false, remainingBlocks: cooling.remainingBlocks };
    });
  }

  async closeSession(sessionId: string): Promise<SessionCloseSummary | null> {
    return this.withSessionLock(sessionId, async () => {
      const ch = this.sessions.get(sessionId);
      if (!ch) return null;
      try {
        const summary = await this.closeManaged(ch);
        this.sessions.delete(sessionId);
        return summary;
      } catch (err) {
        if (await this.isChannelClosedOnChain(ch.channelId)) {
          this.sessions.delete(sessionId);
          return {
            sessionId: ch.sessionId,
            channelId: ch.channelIdHex,
            miner: ch.miner,
            turnsCompleted: ch.session.turnsVerified(),
            aggregateGn: ch.session.aggregateGn(),
            status: "settled",
            cooperative: true,
          };
        }
        throw err;
      }
    });
  }

  private async reapIdleSessions(): Promise<void> {
    if (this.closingAll || this.reaping) return;
    this.reaping = true;
    try {
      const now = Date.now();
      for (const [id, ch] of [...this.sessions.entries()]) {
        if (now - ch.lastActiveAtMs >= this.idleTimeoutMs) {
          await this.closeSession(id).catch((e) => this.opts.onLog?.(`idle-close error session=${id}: ${e instanceof Error ? e.message : String(e)}`));
        }
      }
    } finally {
      this.reaping = false;
    }
  }

  async closeAll(opts?: SessionCloseAllOptions): Promise<SessionCloseSummary[]> {
    this.closingAll = true;
    clearInterval(this.reaperTimer);
    clearInterval(this.pendingCloseTimer);
    const results = await Promise.allSettled([...this.sessions.keys()].map((id) => this.closeSession(id)));
    const summaryMap = new Map<string, SessionCloseSummary>();
    for (const r of results) {
      if (r.status === "fulfilled" && r.value) {
        summaryMap.set(r.value.channelId, r.value);
      }
    }
    for (const [channelId, s] of this.settledPendingCloses.entries()) {
      summaryMap.set(channelId, s);
    }

    for (const item of this.pendingCloses.list()) {
      if (!summaryMap.has(item.channelIdHex)) {
        summaryMap.set(item.channelIdHex, {
          sessionId: item.sessionId,
          channelId: item.channelIdHex,
          miner: item.miner,
          turnsCompleted: item.turnsCompleted,
          aggregateGn: item.aggregateGn,
          status: "deferred_cooling",
          cooperative: true,
          remainingBlocks: Number(item.remainingBlocks),
        });
      }
    }

    const maxWaitMs = opts?.maxWaitMs ?? this.shutdownWaitMs;
    const signal = opts?.signal;

    if (this.pendingCloses.size > 0 && maxWaitMs > 0 && !signal?.aborted) {
      for (const item of this.pendingCloses.list()) {
        this.opts.onLog?.(
          `shutdown waiting for cooling channel=${item.channelIdHex} remainingBlocks=${item.remainingBlocks} (max ${Math.round(maxWaitMs / 1000)}s)`,
        );
      }
      const deadline = Date.now() + maxWaitMs;
      const pollStepMs = Math.min(2_000, Math.max(50, Math.floor(maxWaitMs / 4)));
      while (this.pendingCloses.size > 0 && Date.now() < deadline && !signal?.aborted) {
        const updated = await this.sweepPendingCloses();
        for (const s of updated) {
          summaryMap.set(s.channelId, s);
        }
        for (const [channelId, s] of this.settledPendingCloses.entries()) {
          summaryMap.set(channelId, s);
        }
        if (this.pendingCloses.size === 0 || signal?.aborted) break;
        const remainingMs = deadline - Date.now();
        if (remainingMs <= 0) break;
        await this.sleepWithAbort(Math.min(pollStepMs, remainingMs), signal);
      }
    }
    for (const [channelId, s] of this.settledPendingCloses.entries()) {
      summaryMap.set(channelId, s);
    }

    for (const item of this.pendingCloses.list()) {
      const existing = summaryMap.get(item.channelIdHex);
      if (!existing || existing.status === "deferred_cooling") {
        summaryMap.set(item.channelIdHex, {
          sessionId: item.sessionId,
          channelId: item.channelIdHex,
          miner: item.miner,
          turnsCompleted: item.turnsCompleted,
          aggregateGn: item.aggregateGn,
          status: "deferred_cooling",
          cooperative: true,
          remainingBlocks: Number(item.remainingBlocks),
        });
      }
      this.opts.onLog?.(
        `shutdown note: channel=${item.channelIdHex} still cooling (${item.remainingBlocks} blocks left); skipped unilateral force_settle`,
      );
    }

    if (this.ownsApi && this.api) {
      await this.api.disconnect().catch(() => undefined);
      this.api = undefined;
      this.ownsApi = false;
      this.initPromise = undefined;
    }
    return [...summaryMap.values()];
  }
}
