import { chmod, mkdir, open, writeFile } from "node:fs/promises";
import { basename, dirname, extname } from "node:path";
import type { ChatMessage } from "./context-guard.js";
import {
  SessionRolloverLimitError,
  type SessionCloseSummary,
  type SessionService,
} from "./session-manager.js";

const SEED_MAX_BYTES = 64 * 1024;
const SEED_MAX_CHARS = 12_000;

export interface QuestionSetPromptInput {
  topic?: string;
  turns: number;
  fileExcerpt?: string;
}

export interface QuestionTurnRecord {
  turn: number;
  question: string;
  answer: string;
  model: string;
  channelId: string;
  promptTokens: number;
  completionTokens: number;
  turnGn: bigint;
  aggregateGn: bigint;
  rolledOver: boolean;
  droppedMessages: number;
}

export interface QuestionSessionResult {
  sessionId: string;
  topic?: string;
  questions: string[];
  turns: QuestionTurnRecord[];
  closeSummaries: SessionCloseSummary[];
  savedTranscriptPath?: string;
  stoppedReason: "completed" | "single_channel_limit" | "aborted";
}

export interface RunQuestionSessionOptions {
  questions: readonly string[];
  topic?: string;
  fileExcerpt?: string;
  turns?: number;
  systemPrompt?: string;
  /** Default false: stop cleanly and settle in one channel instead of opening a 2nd channel. */
  allowRollover?: boolean;
  sessionId?: string;
  /** Output path for Markdown Q&A transcript (written with mode 0o600; input file is never modified). */
  outPath?: string;
  /** Max wait (ms) for cooperative cooling settlement in closeAll(). */
  shutdownWaitMs?: number;
  /** Abort signal to stop issuing new turns while still settling cooperatively. */
  signal?: AbortSignal;
  /** Separate abort signal to cancel cooling wait without unilateral force_settle. */
  closeSignal?: AbortSignal;
  onLog?: (message: string) => void;
  onTurnStart?: (turnIndex: number, totalTurns: number, question: string) => void;
  onDelta?: (delta: string, model: string) => void;
  onTurnComplete?: (record: QuestionTurnRecord) => void;
}

const trimNonEmpty = (v: string | undefined): string | undefined => {
  const s = v?.trim();
  return s ? s : undefined;
};

function safeSliceChars(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  let end = maxChars;
  if (end > 0 && text.charCodeAt(end - 1) >= 0xd800 && text.charCodeAt(end - 1) <= 0xdbff) {
    end -= 1;
  }
  return text.slice(0, end);
}

/** Safely read a UTF-8 text seed file: rejects NUL bytes, reads <= 64 KiB, caps excerpt at 12,000 chars. */
export async function readTextSeedFile(filePath: string): Promise<string> {
  const fh = await open(filePath, "r");
  let bytesRead = 0;
  const buf = Buffer.alloc(SEED_MAX_BYTES + 1);
  try {
    let offset = 0;
    while (offset < buf.length) {
      const res = await fh.read(buf, offset, buf.length - offset, offset);
      if (res.bytesRead === 0) break;
      offset += res.bytesRead;
    }
    bytesRead = offset;
  } finally {
    await fh.close();
  }

  const truncatedByBytes = bytesRead > SEED_MAX_BYTES;
  const slice = buf.subarray(0, Math.min(bytesRead, SEED_MAX_BYTES));
  if (slice.includes(0)) {
    throw new Error(`Seed file "${filePath}" appears to be binary (contains NUL bytes)`);
  }

  let text = slice
    .toString("utf8")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n?/g, "\n");
  if (truncatedByBytes) {
    text = text.replace(/\uFFFD+$/, "");
  }
  if (!text.trim()) {
    throw new Error(`Seed file "${filePath}" is empty`);
  }
  if (text.length > SEED_MAX_CHARS || truncatedByBytes) {
    return `${safeSliceChars(text, SEED_MAX_CHARS).trimEnd()}\n[...truncated]`;
  }
  return text;
}

function phaseBounds(turns: number): { p1End: number; p2End: number; p3End: number } {
  const n = Math.max(1, Math.trunc(turns));
  const p1End = Math.max(1, Math.ceil(0.25 * n));
  const p2End = Math.max(p1End, Math.ceil(0.55 * n));
  const p3End = Math.max(p2End, n - 1);
  return { p1End, p2End, p3End };
}

/**
 * Build a clean-room, 4-phase turn-targeting prompt that users paste into their own AI chat UI
 * (ChatGPT, Claude, Gemini, DeepSeek, Qwen, etc.) to generate N progressive multi-turn questions.
 */
export function buildQuestionSetPrompt(input: QuestionSetPromptInput): string {
  const topic = trimNonEmpty(input.topic);
  const fileExcerpt = trimNonEmpty(input.fileExcerpt);
  if (!topic && !fileExcerpt) {
    throw new Error("A --topic or --file is required to build a multi-turn question prompt");
  }
  if (!Number.isSafeInteger(input.turns) || input.turns < 1) {
    throw new Error("turns must be a positive integer");
  }

  const n = input.turns;
  const { p1End, p2End, p3End } = phaseBounds(n);
  const phaseLines: string[] = [];
  if (n === 1) {
    phaseLines.push(
      "- Turn 1: cover core mechanics, architecture boundaries, key trade-offs, edge cases, and a concise engineering checklist.",
    );
  } else if (n === 2) {
    phaseLines.push(
      "- Turn 1 (Phase 1-2): core mechanics, architecture boundaries, invariants, and quantitative trade-offs / failure modes.",
      "- Turn 2 (Phase 3-4): extreme edge cases, implementation verification, and an end-to-end engineering checklist & trade-off matrix.",
    );
  } else if (n === 3) {
    phaseLines.push(
      "- Turn 1 (Phase 1): core mechanics, architecture boundaries, data structures, and invariants.",
      "- Turn 2 (Phase 2-3): quantitative trade-offs, concurrency/error edge cases, failure modes, and high-load verification.",
      "- Turn 3 (Phase 4): end-to-end engineering checklist, trade-off matrix, and synthesis.",
    );
  } else {
    phaseLines.push(
      `- Phase 1 (Turns 1-${p1End}): core mechanics, architecture boundaries, data structures, and invariants.`,
      `- Phase 2 (Turns ${p1End + 1}-${p2End}): quantitative trade-offs, concurrency/error edge cases, and failure modes building on prior turns.`,
      `- Phase 3 (Turns ${p2End + 1}-${p3End}): high-load/extreme scenarios, concrete implementation verification, counterexamples, and tuning.`,
      `- Phase 4 (Turn ${n}): end-to-end engineering checklist, trade-off matrix, and synthesis.`,
    );
  }

  const lines: string[] = [
    `Generate exactly ${n} progressive technical user questions for ONE continuous multi-turn engineering conversation.`,
    "",
  ];
  if (topic) {
    lines.push(`Topic: ${topic}`);
  }
  if (fileExcerpt) {
    lines.push(
      "",
      "Reference material excerpt:",
      "<<<REFERENCE",
      fileExcerpt,
      "REFERENCE>>>",
    );
  }
  lines.push(
    "",
    "Conversation structure and progression:",
    ...phaseLines,
    "",
    "Guidelines:",
    `- All ${n} questions will be sent sequentially in ONE continuous conversation thread.`,
    `- Turns 2..${n} should build naturally on the evolving technical discussion without fabricating specific quotes or numbers from unseen prior replies.`,
    "- Make every question concrete, technical, specific, and free of small talk or filler.",
    `- Do NOT wrap up or summarize prematurely before Turn ${n}; keep every turn substantive until the final synthesis turn.`,
    "",
    "Strict output format:",
    `- Output ONLY the ${n} questions, formatted as "Turn 1: ..." through "Turn ${n}: ...".`,
    "- Separate each turn with a standalone line containing only `---`.",
    "- Do NOT include any introduction, commentary, epilogue, or outer Markdown code fence.",
  );
  return lines.join("\n");
}

/** Format questions into clean-room plain text that round-trips losslessly through parseQuestionsText(). */
export function formatQuestionsText(
  questions: readonly string[],
  meta?: { topic?: string },
): string {
  const header: string[] = [`# flop-agent questions (turns: ${questions.length})`];
  if (meta?.topic) {
    header.push(`# topic: ${meta.topic.replace(/\s+/g, " ").trim()}`);
  }
  const body = questions.map((q, idx) => `Turn ${idx + 1}: ${q.trim()}`).join("\n\n---\n\n");
  return `${header.join("\n")}\n\n${body}\n`;
}

function unwrapSingleOuterFence(text: string): string {
  const lines = text.split("\n");
  if (lines.length < 3) return text;
  const openMatch = /^(`{3,}|~{3,})[^\n]*$/.exec(lines[0]!.trim());
  if (!openMatch) return text;
  const fenceChar = openMatch[1]![0]!;
  const fenceLen = openMatch[1]!.length;
  const closePattern = new RegExp(`^${fenceChar}{${fenceLen},}\\s*$`);
  if (!closePattern.test(lines[lines.length - 1]!.trim())) return text;

  for (let i = 1; i < lines.length - 1; i++) {
    if (closePattern.test(lines[i]!.trim())) {
      return text;
    }
  }
  return lines.slice(1, -1).join("\n").trim();
}

const BOLD_LABEL_RE =
  /^\*\*\s*(?:(?:Turn|Question|Q)\s*\.?\s*\d+\s*[:：.)、-]?|第\s*\d+\s*[轮问题]\s*[:：.)、-]?|\d+\s*[.)、])\s*\*\*\s*[:：-]?\s*/i;
const HEADING_LABEL_RE =
  /^#{1,6}\s+(?:(?:Turn|Question|Q)\s*\.?\s*\d+\s*[:：.)、-]?|第\s*\d+\s*[轮问题]\s*[:：.)、-]?)\s*/i;
const PLAIN_LABEL_RE =
  /^(?:(?:Turn|Question|Q)\s*\.?\s*\d+\s*[:：.)、-]|第\s*\d+\s*[轮问题]\s*[:：.)、-]|\d+\s*(?:[.)](?:\s+|$)|、\s*))\s*/i;

function stripLeadingCommentLines(block: string): string {
  const lines = block.split("\n");
  let start = 0;
  while (start < lines.length) {
    const trimmed = lines[start]!.trim();
    if (!trimmed || (trimmed.startsWith("#") && !HEADING_LABEL_RE.test(trimmed))) {
      start += 1;
    } else {
      break;
    }
  }
  return lines.slice(start).join("\n").trim();
}

function stripQuestionPrefix(text: string): string {
  const trimmed = text.trim();
  if (BOLD_LABEL_RE.test(trimmed)) return trimmed.replace(BOLD_LABEL_RE, "").trim();
  if (HEADING_LABEL_RE.test(trimmed)) return trimmed.replace(HEADING_LABEL_RE, "").trim();
  if (PLAIN_LABEL_RE.test(trimmed)) return trimmed.replace(PLAIN_LABEL_RE, "").trim();
  return trimmed;
}

interface ParsedMarker {
  num: number;
  style: "label" | "number";
  rest: string;
}

function matchLineMarker(line: string): ParsedMarker | null {
  if (/^\s{2,}/.test(line)) return null;
  const trimmed = line.trim();

  const boldLabel =
    /^\*\*\s*(?:(?:Turn|Question|Q)\s*\.?\s*(\d+)|第\s*(\d+)\s*[轮问题])\s*[:：.)、-]?\s*\*\*\s*[:：-]?\s*(.*)$/i.exec(
      trimmed,
    );
  if (boldLabel) {
    return { num: Number(boldLabel[1] ?? boldLabel[2]), style: "label", rest: boldLabel[3] ?? "" };
  }

  const boldNum = /^\*\*\s*(\d+)\s*[.)、]\s*\*\*\s*[:：-]?\s*(.*)$/.exec(trimmed);
  if (boldNum) {
    return { num: Number(boldNum[1]), style: "number", rest: boldNum[2] ?? "" };
  }

  const plainLabel =
    /^(?:#{1,6}\s+)?(?:(?:Turn|Question|Q)\s*\.?\s*(\d+)\s*[:：.)、-]|第\s*(\d+)\s*[轮问题]\s*[:：.)、-])\s*(.*)$/i.exec(
      trimmed,
    );
  if (plainLabel) {
    return { num: Number(plainLabel[1] ?? plainLabel[2]), style: "label", rest: plainLabel[3] ?? "" };
  }

  const plainNum = /^(\d+)\s*(?:[.)](?:\s+|$)|、\s*)(.*)$/.exec(trimmed);
  if (plainNum) {
    return { num: Number(plainNum[1]), style: "number", rest: plainNum[2] ?? "" };
  }

  return null;
}

function splitBySeparatorsOutsideFences(text: string): { blocks: string[]; foundSeparator: boolean } {
  const lines = text.split("\n");
  const blocks: string[] = [];
  let current: string[] = [];
  let foundSeparator = false;
  let activeFence: { char: string; len: number } | null = null;

  for (const line of lines) {
    const trimmed = line.trim();
    const fenceMatch = /^(`{3,}|~{3,})/.exec(trimmed);
    if (fenceMatch) {
      const char = fenceMatch[1]![0]!;
      const len = fenceMatch[1]!.length;
      if (!activeFence) {
        activeFence = { char, len };
      } else if (activeFence.char === char && len >= activeFence.len && trimmed.length === len) {
        activeFence = null;
      }
      current.push(line);
      continue;
    }

    if (!activeFence && /^\s*---+\s*$/.test(line)) {
      foundSeparator = true;
      blocks.push(current.join("\n"));
      current = [];
    } else {
      current.push(line);
    }
  }
  blocks.push(current.join("\n"));
  return { blocks, foundSeparator };
}

function parseNumberedBlocks(text: string): string[] | null {
  const lines = text.split("\n");
  let activeFence: { char: string; len: number } | null = null;
  let startIdx = -1;
  let startMarker: ParsedMarker | null = null;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    const trimmed = line.trim();
    const fenceMatch = /^(`{3,}|~{3,})/.exec(trimmed);
    if (fenceMatch) {
      const char = fenceMatch[1]![0]!;
      const len = fenceMatch[1]!.length;
      if (!activeFence) activeFence = { char, len };
      else if (activeFence.char === char && len >= activeFence.len && trimmed.length === len) activeFence = null;
      continue;
    }
    if (activeFence) continue;
    const m = matchLineMarker(line);
    if (m && (m.style === "label" ? m.num >= 1 : m.num === 1)) {
      startIdx = i;
      startMarker = m;
      break;
    }
  }

  if (startIdx < 0 || !startMarker) return null;

  const items: string[][] = [[startMarker.rest]];
  let lastNum = startMarker.num;
  const preferredStyle = startMarker.style;
  activeFence = null;

  for (let i = startIdx + 1; i < lines.length; i++) {
    const line = lines[i]!;
    const trimmed = line.trim();
    const fenceMatch = /^(`{3,}|~{3,})/.exec(trimmed);
    if (fenceMatch) {
      const char = fenceMatch[1]![0]!;
      const len = fenceMatch[1]!.length;
      if (!activeFence) activeFence = { char, len };
      else if (activeFence.char === char && len >= activeFence.len && trimmed.length === len) activeFence = null;
      items[items.length - 1]!.push(line);
      continue;
    }
    if (!activeFence) {
      const m = matchLineMarker(line);
      if (m && m.style === preferredStyle && m.num > lastNum && m.num <= lastNum + 3) {
        lastNum = m.num;
        items.push([m.rest]);
        continue;
      }
    }
    items[items.length - 1]!.push(line);
  }

  if (preferredStyle === "number" && items.length < 2) return null;

  const cleaned = items
    .map((chunk) => chunk.join("\n").trim())
    .filter((q) => q.length > 0);
  return cleaned.length > 0 ? cleaned : null;
}

/**
 * Parse AI-generated or hand-edited question lists in 4 resilient formats:
 * A) JSON array of strings or `{ question: string }` objects
 * B) `---`-separated blocks (ignoring `---` inside fenced code blocks)
 * C) Numbered/labeled lists (`1.`, `1)`, `**1.**`, `Q1:`, `Turn 1:`, `Question 1:`, `第1轮：`, `1、`,
 *    and label continuations like `Turn 11:`) dropping any preamble and preserving multi-line bodies
 * D) Plain lines (ignoring blank and `#` comment lines)
 */
export function parseQuestionsText(raw: string): string[] {
  if (raw.includes("\0")) {
    throw new Error("Question input appears to be binary (contains NUL bytes)");
  }
  const normalized = raw.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) {
    throw new Error("No valid questions found in input");
  }

  const unwrapped = unwrapSingleOuterFence(normalized);
  if (!unwrapped) {
    throw new Error("No valid questions found in input");
  }

  // Format A: JSON array
  if (unwrapped.startsWith("[")) {
    let parsed: unknown;
    let validJson = false;
    try {
      parsed = JSON.parse(unwrapped);
      validJson = true;
    } catch {
      validJson = false;
    }
    if (validJson) {
      if (!Array.isArray(parsed)) {
        throw new Error("JSON question file must contain an array");
      }
      const questions: string[] = [];
      for (const item of parsed) {
        if (typeof item === "string" && item.trim()) {
          questions.push(item.trim());
        } else if (item && typeof item === "object" && typeof (item as { question?: unknown }).question === "string") {
          const q = (item as { question: string }).question.trim();
          if (q) questions.push(q);
        }
      }
      if (questions.length === 0) {
        throw new Error("No valid questions found in JSON array");
      }
      return questions;
    }
  }

  // Format B: `---`-separated blocks outside code fences
  const { blocks, foundSeparator } = splitBySeparatorsOutsideFences(unwrapped);
  if (foundSeparator) {
    const questions: string[] = [];
    for (let idx = 0; idx < blocks.length; idx++) {
      let cleaned = stripLeadingCommentLines(blocks[idx]!);
      if (!cleaned) continue;
      if (idx === 0 && !matchLineMarker(cleaned.split("\n")[0] ?? "")) {
        const blockLines = cleaned.split("\n");
        const firstTurnLine = blockLines.findIndex((l) => {
          const m = matchLineMarker(l);
          return m !== null && m.style === "label" && m.num >= 1;
        });
        if (firstTurnLine > 0) {
          cleaned = blockLines.slice(firstTurnLine).join("\n").trim();
        }
      }
      const stripped = stripQuestionPrefix(cleaned);
      if (stripped) questions.push(stripped);
    }
    if (questions.length === 0) {
      throw new Error("No valid questions found between `---` separators");
    }
    return questions;
  }

  // Format C: Numbered / labeled list (web-LLM copy-paste friendly)
  const numbered = parseNumberedBlocks(unwrapped);
  if (numbered && numbered.length > 0) {
    return numbered;
  }

  // Format D: Plain lines (skip blank and `#` comment lines)
  const plain = unwrapped
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (plain.length === 0) {
    throw new Error("No valid questions found in input");
  }
  return plain;
}

/**
 * Determine effective target turns for `flop-agent prompt` and `flop-agent run`:
 * - When a questions file is provided and `--turns` was NOT explicitly passed, use the exact parsed
 *   question count (overriding `FLOP_TARGET_TURNS`) so `/api/pick?turns=N` and escrow sizing match.
 */
export function resolveRunEffectiveTurns(opts: {
  cliTurns?: number;
  envTargetTurns?: string;
  parsedQuestionsCount?: number;
  defaultTurns?: number;
}): number {
  if (opts.parsedQuestionsCount !== undefined) {
    if (opts.cliTurns !== undefined) {
      return Math.min(opts.cliTurns, opts.parsedQuestionsCount);
    }
    return opts.parsedQuestionsCount;
  }
  if (opts.cliTurns !== undefined) return opts.cliTurns;
  const envVal = trimNonEmpty(opts.envTargetTurns);
  if (envVal) {
    const n = Number(envVal);
    if (!Number.isSafeInteger(n) || n <= 0) {
      throw new Error("FLOP_TARGET_TURNS must be a positive integer");
    }
    return n;
  }
  return opts.defaultTurns ?? 12;
}

/** Build default `./sessions/<YYYYMMDD-HHMMSS>-<slug>.{questions.txt,md}` paths and clean slug. */
export function buildDefaultSessionPaths(
  label: string,
  now: Date = new Date(),
): { slug: string; questionsPath: string; transcriptPath: string } {
  const pad = (n: number) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  const base = label.includes("/") || label.includes("\\") ? basename(label, extname(label)) : label;
  const slug =
    base
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 40) || "session";
  return {
    slug,
    questionsPath: `sessions/${stamp}-${slug}.questions.txt`,
    transcriptPath: `sessions/${stamp}-${slug}.md`,
  };
}

export function formatTranscriptMarkdown(input: {
  sessionId: string;
  topic?: string;
  turns: readonly QuestionTurnRecord[];
  closeSummaries: readonly SessionCloseSummary[];
  stoppedReason: QuestionSessionResult["stoppedReason"];
}): string {
  const lines: string[] = [
    `# FLOP Multi-Turn Session Transcript`,
    "",
    `- **Session ID**: \`${input.sessionId}\``,
    `- **Status**: \`${input.stoppedReason}\``,
    `- **Turns Completed**: ${input.turns.length}`,
  ];
  if (input.topic) lines.push(`- **Topic**: ${input.topic.replace(/\s+/g, " ").trim()}`);

  for (const t of input.turns) {
    lines.push(
      "",
      `---`,
      "",
      `## Turn ${t.turn}`,
      "",
      `**User**`,
      "",
      t.question,
      "",
      `**Assistant** (\`${t.model}\` | channel \`${t.channelId}\` | prompt=${t.promptTokens} | completion=${t.completionTokens} | turnGn=${t.turnGn} | aggregateGn=${t.aggregateGn}${t.rolledOver ? " | rollover" : ""})`,
      "",
      t.answer,
    );
  }

  if (input.closeSummaries.length > 0) {
    lines.push("", "---", "", "## Settlement Summary", "");
    lines.push("| Channel | Turns | Aggregate Gn | Status | Cooperative | Tx Hash |");
    lines.push("| :--- | ---: | ---: | :--- | :--- | :--- |");
    for (const s of input.closeSummaries) {
      lines.push(
        `| \`${s.channelId}\` | ${s.turnsCompleted} | ${s.aggregateGn} | \`${s.status}\` | ${s.cooperative ? "yes" : "no"} | ${s.txHash ? `\`${s.txHash}\`` : "-"} |`,
      );
    }
  }

  return `${lines.join("\n")}\n`;
}

async function writeSecureFile(filePath: string, content: string): Promise<void> {
  await mkdir(dirname(filePath), { recursive: true });
  await writeFile(filePath, content, { encoding: "utf8", mode: 0o600 });
  await chmod(filePath, 0o600).catch(() => undefined);
}

/**
 * Run a parsed question list sequentially in ONE multi-turn FLOP Compute Channel session:
 * - Injects optional `--file` excerpt into Turn 1's user message only.
 * - Defaults `allowRollover` to `false` (checks `canAcceptNextTurn` pre-turn and catches
 *   `SessionRolloverLimitError` so a second channel is never opened unless explicitly opted in).
 * - Always settles channels cooperatively via `service.closeAll` and writes the `0o600` Markdown
 *   transcript in `finally` without modifying any input questions file.
 */
export async function runQuestionSession(
  service: SessionService,
  opts: RunQuestionSessionOptions,
): Promise<QuestionSessionResult> {
  if (opts.questions.length === 0) {
    throw new Error("Question list must not be empty");
  }
  const maxTurns = opts.turns ?? opts.questions.length;
  if (!Number.isSafeInteger(maxTurns) || maxTurns < 1) {
    throw new Error("turns must be a positive integer");
  }

  const sessionId = opts.sessionId ?? `run-${Date.now()}`;
  const allowRollover = opts.allowRollover ?? false;
  const seedExcerpt = trimNonEmpty(opts.fileExcerpt);
  const queue = opts.questions.slice(0, maxTurns);
  const messages: ChatMessage[] = trimNonEmpty(opts.systemPrompt)
    ? [{ role: "system", content: trimNonEmpty(opts.systemPrompt)! }]
    : [];

  const askedQuestions: string[] = [];
  const turnsRecords: QuestionTurnRecord[] = [];
  const rolloverCloseSummaries: SessionCloseSummary[] = [];
  let stoppedReason: QuestionSessionResult["stoppedReason"] = "completed";
  let closeSummaries: SessionCloseSummary[] = [];
  let savedTranscriptPath: string | undefined;
  let runError: unknown;

  try {
    for (let i = 0; i < queue.length; i++) {
      if (opts.signal?.aborted) {
        stoppedReason = "aborted";
        break;
      }
      const question = queue[i]!;
      if (!allowRollover && i > 0 && service.canAcceptNextTurn) {
        const canFit = await service.canAcceptNextTurn(sessionId, messages, question.length);
        if (!canFit) {
          stoppedReason = "single_channel_limit";
          opts.onLog?.(`stopping before turn ${i + 1}: active channel reached single-channel capacity`);
          break;
        }
      }

      const isFirstTurn = i === 0;
      const userContent =
        isFirstTurn && seedExcerpt
          ? `Reference material:\n<<<REFERENCE\n${seedExcerpt}\nREFERENCE>>>\n\n${question}`
          : question;
      messages.push({ role: "user", content: userContent });
      opts.onTurnStart?.(i + 1, queue.length, question);

      try {
        const res = await service.chatCompletion({
          sessionId,
          messages,
          allowRollover,
          onDelta: opts.onDelta,
        });
        messages.push({ role: "assistant", content: res.content });
        askedQuestions.push(question);
        const record: QuestionTurnRecord = {
          turn: i + 1,
          question,
          answer: res.content,
          model: res.model,
          channelId: res.channelId,
          promptTokens: res.promptTokens,
          completionTokens: res.completionTokens,
          turnGn: res.turnGn,
          aggregateGn: res.aggregateGn,
          rolledOver: res.rolledOver,
          droppedMessages: res.droppedMessages,
        };
        turnsRecords.push(record);
        opts.onTurnComplete?.(record);
      } catch (err) {
        messages.pop();
        if (err instanceof SessionRolloverLimitError) {
          rolloverCloseSummaries.push(err.closeSummary);
          stoppedReason = "single_channel_limit";
          opts.onLog?.(`stopped at single-channel limit: ${err.message}`);
          break;
        }
        throw err;
      }
    }
  } catch (err) {
    runError = err;
    throw err;
  } finally {
    const merged = new Map<string, SessionCloseSummary>();
    for (const s of rolloverCloseSummaries) {
      merged.set(s.channelId, s);
    }
    try {
      const settled = await service.closeAll({
        maxWaitMs: opts.shutdownWaitMs,
        signal: opts.closeSignal,
      });
      for (const s of settled) {
        merged.set(s.channelId, s);
      }
    } catch (closeErr) {
      opts.onLog?.(`cooperative close error: ${closeErr instanceof Error ? closeErr.message : String(closeErr)}`);
      if (!runError) throw closeErr;
    }
    closeSummaries = [...merged.values()];

    if (opts.outPath && turnsRecords.length > 0) {
      try {
        const md = formatTranscriptMarkdown({
          sessionId,
          topic: opts.topic,
          turns: turnsRecords,
          closeSummaries,
          stoppedReason,
        });
        await writeSecureFile(opts.outPath, md);
        savedTranscriptPath = opts.outPath;
      } catch (e) {
        opts.onLog?.(`failed to save transcript: ${e instanceof Error ? e.message : String(e)}`);
      }
    }
  }

  return {
    sessionId,
    topic: opts.topic,
    questions: askedQuestions,
    turns: turnsRecords,
    closeSummaries,
    savedTranscriptPath,
    stoppedReason,
  };
}
