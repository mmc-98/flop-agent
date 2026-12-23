import { randomUUID, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { ChatMessage } from "./context-guard.js";
import type { SessionService } from "./session-manager.js";

const MAX_BODY_BYTES = 4 * 1024 * 1024;
const ALLOWED_ROLES = new Set(["developer", "system", "user", "assistant", "tool"]);

export interface OpenAIServerOptions {
  host?: string;
  port?: number;
  allowPublicBind?: boolean;
  /** Optional Bearer token for /v1/* routes (falls back to FLOP_AGENT_API_KEY env). */
  apiKey?: string;
}

export interface StartedOpenAIServer {
  server: Server;
  host: string;
  port: number;
  url: string;
  close(): Promise<void>;
}

export function isLoopbackHost(host: string): boolean {
  const n = host.trim().toLowerCase().replace(/^\[|\]$/g, "");
  return n === "127.0.0.1" || n === "localhost" || n === "::1";
}

export function parseBindAddress(bind: string): { host: string; port: number } {
  const s = bind.trim();
  const v6 = /^\[([^\]]+)\]:(\d+)$/.exec(s);
  let host: string;
  let portRaw: string;
  if (v6) {
    host = v6[1]!;
    portRaw = v6[2]!;
  } else {
    const idx = s.lastIndexOf(":");
    if (idx <= 0) {
      throw new Error(`Invalid bind address "${bind}"; expected host:port (e.g. 127.0.0.1:8787)`);
    }
    host = s.slice(0, idx).trim();
    portRaw = s.slice(idx + 1).trim();
  }
  if (!host || !/^\d+$/.test(portRaw)) {
    throw new Error(`Invalid bind address "${bind}"; expected host:port (e.g. 127.0.0.1:8787)`);
  }
  const port = Number(portRaw);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid TCP port in bind address "${bind}"; expected 1..65535`);
  }
  return { host, port };
}

function extractHostHeaderHostname(hostHeader: string): string {
  const trimmed = hostHeader.trim();
  const v6 = /^\[([^\]]+)\](?::\d+)?$/.exec(trimmed);
  if (v6) return v6[1]!;
  const idx = trimmed.lastIndexOf(":");
  return idx > 0 ? trimmed.slice(0, idx) : trimmed;
}

function constantTimeTokenMatch(provided: string, expected: string): boolean {
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(expected, "utf8");
  return a.length === b.length && timingSafeEqual(a, b);
}

function sendJson(res: ServerResponse, status: number, body: unknown, headers?: Record<string, string>): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(payload), ...headers });
  res.end(payload);
}

function sendErr(res: ServerResponse, status: number, message: string, type = "invalid_request_error"): void {
  sendJson(res, status, { error: { message, type, code: null } });
}

async function readJsonBody(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let bytes = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    bytes += buf.byteLength;
    if (bytes > MAX_BODY_BYTES) throw Object.assign(new Error("Request body too large"), { status: 413 });
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString("utf8");
  if (!raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("body must be a JSON object");
    return parsed as Record<string, unknown>;
  } catch (e) {
    throw Object.assign(new Error(`Invalid JSON body: ${e instanceof Error ? e.message : String(e)}`), { status: 400 });
  }
}

function validateMessages(raw: unknown): ChatMessage[] {
  if (!Array.isArray(raw) || raw.length === 0) throw Object.assign(new Error("messages must be a non-empty array"), { status: 400 });
  return raw.map((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) throw Object.assign(new Error("each message must be an object"), { status: 400 });
    const m = item as Record<string, unknown>;
    if (typeof m.role !== "string" || !ALLOWED_ROLES.has(m.role)) throw Object.assign(new Error(`unsupported role: ${String(m.role)}`), { status: 400 });
    const content = m.content === undefined ? null : m.content;
    if (content !== null && typeof content !== "string" && !Array.isArray(content)) throw Object.assign(new Error("invalid message content"), { status: 400 });
    return { ...m, content } as unknown as ChatMessage;
  });
}

function resolveSessionId(req: IncomingMessage, body: Record<string, unknown>): string {
  const h = req.headers["x-flop-session-id"];
  const hv = Array.isArray(h) ? h[0] : h;
  if (typeof hv === "string" && hv.trim()) return hv.trim();
  if (typeof body.user === "string" && body.user.trim()) return body.user.trim();
  return "default";
}

export function createOpenAIServer(service: SessionService, options: Pick<OpenAIServerOptions, "allowPublicBind" | "apiKey"> = {}): Server {
  const allowPublicBind = options.allowPublicBind === true;
  const apiKey = options.apiKey !== undefined ? (options.apiKey.trim() || undefined) : (process.env.FLOP_AGENT_API_KEY?.trim() || undefined);
  return createServer((req, res) => void handleRequest(service, req, res, allowPublicBind, apiKey));
}

async function handleRequest(
  service: SessionService,
  req: IncomingMessage,
  res: ServerResponse,
  allowPublicBind: boolean,
  apiKey?: string,
): Promise<void> {
  const method = req.method ?? "GET";
  const pathname = new URL(req.url ?? "/", "http://127.0.0.1").pathname;

  try {
    // Local loopback hardening against DNS rebinding and browser CSRF.
    if (!allowPublicBind) {
      const hostHeader = req.headers.host;
      if (typeof hostHeader === "string" && hostHeader.trim()) {
        if (!isLoopbackHost(extractHostHeaderHostname(hostHeader))) {
          return sendErr(res, 403, "Forbidden Host header for loopback proxy", "forbidden");
        }
      }
      const origin = req.headers.origin;
      if (method === "POST" && typeof origin === "string" && origin.trim().length > 0) {
        return sendErr(res, 403, "Cross-origin POST requests are forbidden on loopback proxy", "forbidden");
      }
    }

    if (method === "GET" && pathname === "/healthz") {
      return sendJson(res, 200, { status: "ok", ...service.getStats() });
    }

    if (apiKey && pathname.startsWith("/v1/")) {
      const auth = req.headers.authorization;
      const bearer = typeof auth === "string" && auth.startsWith("Bearer ") ? auth.slice(7).trim() : "";
      if (!bearer || !constantTimeTokenMatch(bearer, apiKey)) {
        return sendErr(res, 401, "Invalid or missing Bearer API key", "authentication_error");
      }
    }

    if (method === "GET" && pathname === "/v1/models") {
      const created = Math.floor(Date.now() / 1000);
      return sendJson(res, 200, {
        object: "list",
        data: (await service.listModels()).map((id) => ({ id, object: "model", created, owned_by: "flop-network" })),
      });
    }

    const closeMatch = /^\/v1\/sessions\/([^/]+)\/close$/.exec(pathname);
    if (method === "POST" && closeMatch) {
      const sessionId = decodeURIComponent(closeMatch[1]!);
      const summary = await service.closeSession(sessionId);
      if (!summary) return sendErr(res, 404, `Session "${sessionId}" not found`);
      return sendJson(res, 200, { ok: true, session: { ...summary, aggregateGn: summary.aggregateGn.toString() } });
    }

    if (method === "POST" && pathname === "/v1/chat/completions") {
      const contentType = req.headers["content-type"] ?? "";
      if (!contentType.toLowerCase().includes("application/json")) {
        return sendErr(res, 415, "Content-Type must include application/json");
      }
      const body = await readJsonBody(req);
      const messages = validateMessages(body.messages);
      const sessionId = resolveSessionId(req, body);
      const maxRaw = body.max_tokens ?? body.max_completion_tokens;
      const maxTokens = typeof maxRaw === "number" && Number.isSafeInteger(maxRaw) && maxRaw > 0 ? maxRaw : undefined;
      const completionId = `chatcmpl-${randomUUID().replace(/-/g, "").slice(0, 24)}`;
      const created = Math.floor(Date.now() / 1000);
      const baseReq = {
        sessionId,
        model: typeof body.model === "string" ? body.model : undefined,
        messages,
        maxTokens,
        temperature: typeof body.temperature === "number" ? body.temperature : undefined,
        topP: typeof body.top_p === "number" ? body.top_p : undefined,
        stop: typeof body.stop === "string" || Array.isArray(body.stop) ? (body.stop as string | string[]) : undefined,
        seed: typeof body.seed === "number" ? body.seed : undefined,
      };

      if (body.stream === true) {
        let headersWritten = false;
        let emittedDelta = false;
        let streamModel: string | undefined;
        const writeSseHeaders = (extra?: Record<string, string>) => {
          if (headersWritten) return;
          headersWritten = true;
          res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache", Connection: "keep-alive", "X-Flop-Session-Id": sessionId, ...extra });
        };
        const result = await service.chatCompletion({
          ...baseReq,
          onDelta: (delta, model) => {
            writeSseHeaders();
            streamModel ??= model;
            const deltaPayload = emittedDelta ? { content: delta } : { role: "assistant", content: delta };
            emittedDelta = true;
            res.write(`data: ${JSON.stringify({ id: completionId, object: "chat.completion.chunk", created, model: streamModel, choices: [{ index: 0, delta: deltaPayload, finish_reason: null }] })}\n\n`);
          },
        });
        const finalModel = streamModel ?? result.model;
        const extraSseHeaders: Record<string, string> = {
          "X-Flop-Channel-Id": result.channelId,
          "X-Flop-Turns": String(result.turnsCompleted),
          "X-Flop-Rollover": String(result.rolledOver),
          "X-Flop-Aggregate-Gn": result.aggregateGn.toString(),
        };
        if (result.maxSettleableGn !== undefined && result.maxSettleableGn !== null) {
          extraSseHeaders["X-Flop-Max-Settleable-Gn"] = result.maxSettleableGn.toString();
        }
        writeSseHeaders(extraSseHeaders);
        if (!emittedDelta && result.content) {
          res.write(`data: ${JSON.stringify({ id: completionId, object: "chat.completion.chunk", created, model: finalModel, choices: [{ index: 0, delta: { role: "assistant", content: result.content }, finish_reason: null }] })}\n\n`);
        }
        res.write(`data: ${JSON.stringify({ id: completionId, object: "chat.completion.chunk", created, model: finalModel, choices: [{ index: 0, delta: {}, finish_reason: result.finishReason }] })}\n\n`);
        res.end("data: [DONE]\n\n");
        return;
      }

      const result = await service.chatCompletion(baseReq);
      const responseHeaders: Record<string, string> = {
        "X-Flop-Session-Id": result.sessionId,
        "X-Flop-Channel-Id": result.channelId,
        "X-Flop-Turns": String(result.turnsCompleted),
        "X-Flop-Rollover": String(result.rolledOver),
        "X-Flop-Aggregate-Gn": result.aggregateGn.toString(),
      };
      if (result.maxSettleableGn !== undefined && result.maxSettleableGn !== null) {
        responseHeaders["X-Flop-Max-Settleable-Gn"] = result.maxSettleableGn.toString();
      }
      return sendJson(
        res,
        200,
        {
          id: completionId,
          object: "chat.completion",
          created,
          model: result.model,
          choices: [{ index: 0, message: { role: "assistant", content: result.content }, finish_reason: result.finishReason }],
          usage: { prompt_tokens: result.promptTokens, completion_tokens: result.completionTokens, total_tokens: result.promptTokens + result.completionTokens },
        },
        responseHeaders,
      );
    }
    sendErr(res, 404, `Route not found: ${method} ${pathname}`);
  } catch (error) {
    const status = error && typeof error === "object" && "status" in error && typeof error.status === "number" ? error.status : 500;
    const message = error instanceof Error ? error.message : String(error);
    if (!res.headersSent) sendErr(res, status, message, status >= 500 ? "server_error" : "invalid_request_error");
    else if (!res.writableEnded) res.end();
  }
}

export async function startOpenAIServer(service: SessionService, options: OpenAIServerOptions = {}): Promise<StartedOpenAIServer> {
  const host = options.host ?? "127.0.0.1";
  const port = options.port ?? 8787;
  if (!isLoopbackHost(host) && options.allowPublicBind !== true) {
    throw new Error(`Refusing to bind non-loopback host "${host}" by default. Bind 127.0.0.1 / localhost / ::1 or pass --allow-public-bind explicitly.`);
  }
  const server = createOpenAIServer(service, options);
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => { server.off("error", reject); resolve(); });
  });
  const addr = server.address();
  const boundPort = typeof addr === "object" && addr ? addr.port : port;
  const urlHost = host.includes(":") && !host.startsWith("[") ? `[${host}]` : host;
  return { server, host, port: boundPort, url: `http://${urlHost}:${boundPort}`, close: () => new Promise((res, rej) => server.close((e) => (e ? rej(e) : res()))) };
}
