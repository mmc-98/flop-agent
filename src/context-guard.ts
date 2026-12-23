import type { computeChannel } from "@flop-labs/sdk";

export type ChatMessage = computeChannel.ChatMessage;
export type ChatContentPart = computeChannel.ChatContentPart;

export const DEFAULT_SAFE_PROMPT_TOKENS = 24576;
export const DEFAULT_MAX_CONTEXT_TOKENS = 32768;
export const DEFAULT_MAX_COMPLETION_TOKENS = 2048;

const MESSAGE_OVERHEAD = 6;
const PRIME_OVERHEAD = 3;
const TRUNC_SUFFIX = "\n...[truncated]";
const DEFAULT_WORD_CHARS_PER_TOKEN = 3.8;
const DEFAULT_SYMBOL_CHARS_PER_TOKEN = 2.4;
const DEFAULT_DIGIT_CHARS_PER_TOKEN = 1.25;
const NON_ASCII_TOKENS_PER_CHAR = 1.35;
const MIN_TOKEN_ESTIMATE_SCALE = 0.88;
const MAX_TOKEN_ESTIMATE_SCALE = 2.0;
const CALIBRATION_SAFETY_FACTOR = 0.92; // Retain >= 8% conservative headroom vs reported BPE counts.

export interface ContextGuardOptions {
  safePromptTokens?: number;
  maxContextTokens?: number;
  maxTokens?: number;
  /** Optional bounded multiplier over piecewise baseline tokens (clamped to [0.88, 2.0]). */
  tokenEstimateScale?: number;
}

export interface ContextGuardResult {
  messages: ChatMessage[];
  estimatedPromptTokens: number;
  effectiveMaxTokens: number;
  droppedMessages: number;
  truncatedLatestUser: boolean;
}

function clampScale(scale: number | undefined): number {
  if (scale === undefined || !Number.isFinite(scale) || scale <= 0) return 1.0;
  return Math.max(MIN_TOKEN_ESTIMATE_SCALE, Math.min(MAX_TOKEN_ESTIMATE_SCALE, scale));
}

function countCharClasses(text: string): {
  wordAscii: number;
  digitAscii: number;
  symbolAscii: number;
  nonAscii: number;
} {
  let wordAscii = 0;
  let digitAscii = 0;
  let symbolAscii = 0;
  let nonAscii = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c > 0x7f) {
      nonAscii += 1;
    } else if (
      (c >= 0x41 && c <= 0x5a) || // A-Z
      (c >= 0x61 && c <= 0x7a) || // a-z
      c === 0x20 || c === 0x0a || c === 0x09 // whitespace
    ) {
      wordAscii += 1;
    } else if (c >= 0x30 && c <= 0x39) {
      digitAscii += 1;
    } else {
      symbolAscii += 1;
    }
  }
  return { wordAscii, digitAscii, symbolAscii, nonAscii };
}

function baseTextTokens(text: string): number {
  const { wordAscii, digitAscii, symbolAscii, nonAscii } = countCharClasses(text);
  return (
    wordAscii / DEFAULT_WORD_CHARS_PER_TOKEN +
    symbolAscii / DEFAULT_SYMBOL_CHARS_PER_TOKEN +
    digitAscii / DEFAULT_DIGIT_CHARS_PER_TOKEN +
    nonAscii * NON_ASCII_TOKENS_PER_CHAR
  );
}

/**
 * Piecewise conservative token estimator with bounded session scaling:
 * - Preserves separate baselines for ASCII words (~3.8 chars/tok), symbols (~2.4 chars/tok),
 *   digits (~1.25 chars/tok), and non-ASCII/CJK (~1.35 tok/char).
 * - Multiplies by `tokenEstimateScale` clamped to [0.88, 2.0] so prose calibration never
 *   collapses on mixed CJK/English or sudden JSON+digit tool outputs.
 */
export function estimateTextTokens(text: string, tokenEstimateScale?: number): number {
  if (!text) return 0;
  return Math.ceil(baseTextTokens(text) * clampScale(tokenEstimateScale));
}

function fixedMessageOverhead(msg: ChatMessage, tokenEstimateScale?: number): number {
  let overhead = MESSAGE_OVERHEAD;
  if (msg.name) overhead += estimateTextTokens(msg.name, tokenEstimateScale) + 2;
  if (msg.tool_calls?.length) overhead += estimateTextTokens(JSON.stringify(msg.tool_calls), tokenEstimateScale);
  return overhead;
}

export function estimateMessageTokens(msg: ChatMessage, tokenEstimateScale?: number): number {
  let tokens = fixedMessageOverhead(msg, tokenEstimateScale);
  if (typeof msg.content === "string") {
    tokens += estimateTextTokens(msg.content, tokenEstimateScale);
  } else if (Array.isArray(msg.content)) {
    for (const part of msg.content) {
      tokens += part.type === "text" || part.type === "input_text" ? estimateTextTokens(part.text, tokenEstimateScale) : 256;
    }
  }
  return tokens;
}

export function estimateMessagesTokens(messages: readonly ChatMessage[], tokenEstimateScale?: number): number {
  let total = PRIME_OVERHEAD;
  for (const m of messages) total += estimateMessageTokens(m, tokenEstimateScale);
  return total;
}

/**
 * Dynamically calibrate a bounded multiplier over the piecewise baseline from TurnReceipt.promptTokens:
 * `scale = clamp((reportedPromptTokens / uncalibratedEstimate) / 0.92, 0.88, 2.0)`.
 * Relaxes at most 12% on sparse prose and tightens immediately up to 2.0x on dense inputs.
 */
export function calibrateTokenEstimateScale(input: {
  messages: readonly ChatMessage[];
  reportedPromptTokens: number;
  previousScale?: number;
}): number | undefined {
  if (!Number.isFinite(input.reportedPromptTokens) || input.reportedPromptTokens <= 0) {
    return input.previousScale;
  }
  const uncalibratedEstimate = estimateMessagesTokens(input.messages);
  if (uncalibratedEstimate <= PRIME_OVERHEAD + MESSAGE_OVERHEAD) return input.previousScale;

  const observedScale = clampScale((input.reportedPromptTokens / uncalibratedEstimate) / CALIBRATION_SAFETY_FACTOR);
  if (input.previousScale === undefined || !Number.isFinite(input.previousScale) || input.previousScale <= 0) {
    return observedScale;
  }
  const prev = clampScale(input.previousScale);
  if (observedScale > prev) return observedScale;
  return clampScale(prev * 0.4 + observedScale * 0.6);
}

function truncateText(text: string, maxTokens: number, tokenEstimateScale?: number): string {
  if (maxTokens <= 0) return "";
  if (estimateTextTokens(text, tokenEstimateScale) <= maxTokens) return text;
  const suffix = estimateTextTokens(TRUNC_SUFFIX, tokenEstimateScale) < maxTokens ? TRUNC_SUFFIX : "";
  const bodyBudget = Math.max(0, maxTokens - estimateTextTokens(suffix, tokenEstimateScale));
  let lo = 0;
  let hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (estimateTextTokens(text.slice(0, mid), tokenEstimateScale) <= bodyBudget) lo = mid;
    else hi = mid - 1;
  }
  if (lo > 0 && text.charCodeAt(lo - 1) >= 0xd800 && text.charCodeAt(lo - 1) <= 0xdbff) lo -= 1;
  return text.slice(0, lo) + suffix;
}

function messageContentTokens(msg: ChatMessage, tokenEstimateScale?: number): number {
  return Math.max(0, estimateMessageTokens(msg, tokenEstimateScale) - fixedMessageOverhead(msg, tokenEstimateScale));
}

function truncateMessage(msg: ChatMessage, maxMsgTokens: number, tokenEstimateScale?: number): ChatMessage {
  const budget = Math.max(0, maxMsgTokens - fixedMessageOverhead(msg, tokenEstimateScale));
  if (typeof msg.content === "string") return { ...msg, content: truncateText(msg.content, budget, tokenEstimateScale) };
  if (!Array.isArray(msg.content)) return msg;
  let left = budget;
  const parts: ChatContentPart[] = [];
  for (const part of msg.content) {
    if (part.type === "text" || part.type === "input_text") {
      const text = truncateText(part.text, left, tokenEstimateScale);
      left = Math.max(0, left - estimateTextTokens(text, tokenEstimateScale));
      parts.push({ ...part, text });
    } else if (left >= 256) {
      left -= 256;
      parts.push(part);
    }
  }
  return { ...msg, content: parts };
}

function extractText(msg: ChatMessage): string {
  if (typeof msg.content === "string") return msg.content;
  if (!Array.isArray(msg.content)) return "";
  return msg.content
    .filter((p): p is { type: "text" | "input_text"; text: string } => p.type === "text" || p.type === "input_text")
    .map((p) => p.text)
    .join("\n");
}

function pickLargestShrinkableIndex(
  list: readonly ChatMessage[],
  start: number,
  end: number,
  scale: number,
  skipIndex = -1,
): number {
  let best = -1;
  let bestTokens = 0;
  for (let i = start; i < end; i++) {
    if (i === skipIndex) continue;
    const t = messageContentTokens(list[i]!, scale);
    if (t > bestTokens) {
      bestTokens = t;
      best = i;
    }
  }
  return best;
}

/**
 * Pure sliding-window guard:
 * - Always keeps system/developer messages and the latest user message, dropping oldest
 *   (user, assistant) history pairs first.
 * - If still over budget, trims largest tail outputs (e.g. tool outputs), then latest user,
 *   then oversized system tail so `estimatedPromptTokens <= safePromptTokens` and
 *   `estimatedPromptTokens + effectiveMaxTokens <= maxContextTokens` always hold.
 */
export function guardMessages(messages: readonly ChatMessage[], options: ContextGuardOptions = {}): ContextGuardResult {
  if (messages.length === 0) throw new Error("messages must not be empty");
  const maxContextTokens = options.maxContextTokens ?? DEFAULT_MAX_CONTEXT_TOKENS;
  if (!Number.isSafeInteger(maxContextTokens) || maxContextTokens < 16) {
    throw new Error("maxContextTokens must be a safe integer >= 16");
  }
  const safePromptTokens = Math.min(options.safePromptTokens ?? DEFAULT_SAFE_PROMPT_TOKENS, maxContextTokens - 1);
  const requestedMaxTokens = options.maxTokens ?? DEFAULT_MAX_COMPLETION_TOKENS;
  if (!Number.isSafeInteger(safePromptTokens) || safePromptTokens < 1 || !Number.isSafeInteger(requestedMaxTokens) || requestedMaxTokens < 1) {
    throw new Error("safePromptTokens and maxTokens must be positive safe integers");
  }
  const scale = clampScale(options.tokenEstimateScale);

  let effectiveMaxTokens = Math.min(requestedMaxTokens, maxContextTokens - 1);
  const system: ChatMessage[] = [];
  const conv: ChatMessage[] = [];
  for (const m of messages) (m.role === "system" || m.role === "developer" ? system : conv).push(m);

  let lastUser = -1;
  for (let i = conv.length - 1; i >= 0; i--) {
    if (conv[i]!.role === "user") {
      lastUser = i;
      break;
    }
  }
  const history = lastUser >= 0 ? conv.slice(0, lastUser) : conv.slice(0, Math.max(0, conv.length - 1));
  const tail = lastUser >= 0 ? conv.slice(lastUser) : conv.slice(-1);

  const groups: ChatMessage[][] = [];
  for (const m of history) {
    if (m.role === "user" || groups.length === 0) groups.push([m]);
    else groups[groups.length - 1]!.push(m);
  }

  const promptBudget = Math.min(safePromptTokens, Math.max(1, maxContextTokens - effectiveMaxTokens));
  let droppedMessages = 0;
  while (groups.length > 0 && estimateMessagesTokens([...system, ...groups.flat(), ...tail], scale) > promptBudget) {
    droppedMessages += groups.shift()!.length;
  }

  let assembled = [...system, ...groups.flat(), ...tail];
  let estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
  let truncatedLatestUser = false;

  if (estimatedPromptTokens <= safePromptTokens && estimatedPromptTokens + effectiveMaxTokens > maxContextTokens) {
    effectiveMaxTokens = Math.max(1, maxContextTokens - estimatedPromptTokens);
  }

  const hardPromptLimit = Math.min(safePromptTokens, maxContextTokens - 1);
  if (estimatedPromptTokens > hardPromptLimit) {
    const minOut = Math.min(effectiveMaxTokens, Math.max(1, maxContextTokens - safePromptTokens));
    const targetLimit = Math.min(hardPromptLimit, Math.max(1, maxContextTokens - minOut));
    let sysCount = system.length;
    const latestUserIdx = () => (lastUser >= 0 && sysCount < assembled.length ? sysCount : -1);

    // 1. Shrink largest non-latest-user tail messages first (e.g. huge tool outputs).
    for (let step = 0; step < assembled.length + 4 && estimatedPromptTokens > targetLimit; step++) {
      const uIdx = latestUserIdx();
      const idx = pickLargestShrinkableIndex(assembled, sysCount, assembled.length, scale, uIdx);
      if (idx < 0) break;
      const excess = estimatedPromptTokens - targetLimit;
      const curTokens = estimateMessageTokens(assembled[idx]!, scale);
      const next = truncateMessage(assembled[idx]!, Math.max(fixedMessageOverhead(assembled[idx]!, scale), curTokens - excess), scale);
      if (estimateMessageTokens(next, scale) >= curTokens) break;
      assembled = [...assembled.slice(0, idx), next, ...assembled.slice(idx + 1)];
      estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
    }

    // 2. Shrink latest user message if still over budget.
    if (estimatedPromptTokens > targetLimit && latestUserIdx() >= 0) {
      const idx = latestUserIdx();
      const excess = estimatedPromptTokens - targetLimit;
      const curTokens = estimateMessageTokens(assembled[idx]!, scale);
      const next = truncateMessage(assembled[idx]!, Math.max(fixedMessageOverhead(assembled[idx]!, scale), curTokens - excess), scale);
      if (estimateMessageTokens(next, scale) < curTokens) {
        assembled = [...assembled.slice(0, idx), next, ...assembled.slice(idx + 1)];
        estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
        truncatedLatestUser = true;
      }
    }

    // 3. Shrink oversized system messages from tail backward if still over budget.
    for (let i = sysCount - 1; i >= 0 && estimatedPromptTokens > targetLimit; i--) {
      const excess = estimatedPromptTokens - targetLimit;
      const curTokens = estimateMessageTokens(assembled[i]!, scale);
      const next = truncateMessage(assembled[i]!, Math.max(fixedMessageOverhead(assembled[i]!, scale), curTokens - excess), scale);
      if (estimateMessageTokens(next, scale) < curTokens) {
        assembled = [...assembled.slice(0, i), next, ...assembled.slice(i + 1)];
        estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
      }
    }

    // 4. Extreme edge case: merge many system messages or trim trailing metadata to guarantee hard limit.
    if (estimatedPromptTokens > hardPromptLimit && sysCount > 1) {
      const mergedText = assembled.slice(0, sysCount).map(extractText).filter(Boolean).join("\n");
      const merged: ChatMessage = { role: assembled[0]!.role, content: mergedText };
      const rest = assembled.slice(sysCount);
      const budget = Math.max(MESSAGE_OVERHEAD, hardPromptLimit - estimateMessagesTokens(rest, scale) + PRIME_OVERHEAD);
      assembled = [truncateMessage(merged, budget, scale), ...rest];
      sysCount = 1;
      estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
    }
    while (estimatedPromptTokens > hardPromptLimit && assembled.length > sysCount + 1) {
      assembled = assembled.slice(0, -1);
      droppedMessages += 1;
      estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
    }
    if (estimatedPromptTokens > hardPromptLimit) {
      for (let i = assembled.length - 1; i >= 0 && estimatedPromptTokens > hardPromptLimit; i--) {
        const m = assembled[i]!;
        const clean: ChatMessage = { role: m.role, content: extractText(m) };
        const restTokens = estimatedPromptTokens - estimateMessageTokens(m, scale);
        const budget = Math.max(MESSAGE_OVERHEAD, hardPromptLimit - restTokens);
        const next = truncateMessage(clean, budget, scale);
        if (i === latestUserIdx() && estimateMessageTokens(next, scale) < estimateMessageTokens(m, scale)) truncatedLatestUser = true;
        assembled = [...assembled.slice(0, i), next, ...assembled.slice(i + 1)];
        estimatedPromptTokens = estimateMessagesTokens(assembled, scale);
      }
    }
  }

  effectiveMaxTokens = Math.max(1, Math.min(effectiveMaxTokens, maxContextTokens - estimatedPromptTokens));
  return { messages: assembled, estimatedPromptTokens, effectiveMaxTokens, droppedMessages, truncatedLatestUser };
}
