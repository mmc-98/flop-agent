# flop-agent

A lightweight, clean-room **OpenAI-compatible multi-turn agent proxy and CLI** for the [FLOP Network](https://docs.flop.network), built directly on the official `@flop-labs/sdk` Compute Channel protocol.

Instead of opening and settling a brand-new on-chain channel for every single chat completion, `flop-agent` keeps one on-chain Compute Channel open per conversation session, enforces sliding-window context safety, rolls over seamlessly with cooperative settlement when a channel reaches its budget or expiry, and exposes a local loopback `/v1/chat/completions` API usable by any OpenAI SDK.

---

## Use with Your AI (ChatGPT / Claude / Gemini / DeepSeek / Qwen / Cursor)

Paste this prompt into your AI to run `flop-agent` directly or scaffold a custom multi-turn FLOP inference client (automatically falling back to community miners if `0block` is full):

```text
Read https://github.com/mmc-98/flop-agent and https://flop.0block.net/skill.md.
Run an 8-turn FLOP Testnet session on ONE channel via
https://flop.0block.net/api/pick?turns=8 (cooperative close after cooling).
If 0block is full (HTTP 503), fall back to https://hayesfloptribe.com/api/pick.
That third-party pool publishes single-turn escrow only, so set --budget <FLOP> for the whole session yourself:
the full locked escrow is paid to the miner on cooperative close.
```

> Prefer a specific model? Pass `?model=qwen/qwen2.5-14b-instruct` or `?model=qwen/qwen3-32b-fp8` on the `/api/pick` URL (see [Community Failover & Model Selection](#community-failover-model-selection--direct-miner-mode)).

---

## Architecture

```text
+-----------------------+        HTTP (127.0.0.1:8787)         +-------------------------+
| OpenAI SDK / App /    | -----------------------------------> |  flop-agent             |
| Interactive CLI Chat  |   POST /v1/chat/completions          |  (openai-server.ts)     |
|                       |   X-Flop-Session-Id / body.user      +-----------+-------------+
+-----------------------+                                                  |
                                                                           v
                                                               +-------------------------+
                                                               |  Sliding-Window Guard   |
                                                               |  (context-guard.ts)     |
                                                               |  <= safePromptTokens    |
                                                               |  <= maxContextTokens    |
                                                               +-----------+-------------+
                                                                           |
                                                                           v
+-----------------------+   GET /api/pick?turns=N&budget=F     +-------------------------+
| Pool Directory        | <----------------------------------- |  Discovery & Failover   |
| (any /api/pick URL or |   primary + fallbacks[] + limits     |  (discovery.ts)         |
|  direct miner flags)  | -----------------------------------> +-----------+-------------+
+-----------------------+                                                  |
                                                                           v
+-----------------------+   @flop-labs/sdk ChannelSession      +-------------------------+
| FLOP Chain + Miners   | <==================================> |  FlopSessionManager     |
|  openChannelWithOffer |   Multi-turn HttpSessionTransport    |  (session-manager.ts)   |
|  /session/turn + ack  |   402 / Expiry -> Coop Close + New   |  Idle Close + SIGINT    |
|  /session/close       |   429 / 503    -> Fallback Miner     +-------------------------+
+-----------------------+
```

---

## Why Multi-Turn Single-Channel Reuse Matters

On the FLOP Network, compute work is attested per turn via signed transcript leaves and settled cumulatively when a Compute Channel closes:

1. **Maximize Verified $G_n$ & AgentV per Transaction**: As conversation history accumulates across turns inside a single channel, each subsequent turn verifies larger prefill + decode compute ($G_n$) under the same channel escrow—yielding higher verified $G_n$ and `AgentV` attribution per on-chain open/close lifecycle.
2. **Eliminate Per-Turn Open/Close Gas Overhead**: Opening once for 10–20+ turns avoids paying opening and settlement transaction fees on every message.
3. **Lossless Cooperative Settlement & Deferred Cooling Queue**: When a session hits its turn/escrow cap (`HTTP 402`), reaches on-chain `maxSettleableGn` capacity (with built-in settlement-window margin), approaches finalized-block expiry (`endBlock - currentBlock <= 45`), goes idle (`300s` default), receives `POST /v1/sessions/:id/close`, or exits on `SIGINT`/`SIGTERM`, `flop-agent` checks on-chain calibrated settlement eligibility first. If the channel is ready, it closes cooperatively immediately; if the channel still needs calibrated cooling blocks, it moves into a non-blocking concurrent background **Deferred Cooperative Close** queue (swept every ~12s and only submitting cooperative close once `elapsed >= ceil(aggregateGn / cap)`) so the active session can roll over immediately with zero blocking and zero unilateral `force_settle` reverts.
4. **Long-Context Adaptive BPE Guard (`max_tokens = 2048` default)**: A pure-function sliding-window context guard trims oldest `(user, assistant)` history pairs while always preserving `system` prompts and the latest `user` message, applying a bounded session scale (`[0.88, 2.0]`) over separate word/symbol/digit/CJK baselines calibrated from real `TurnReceipt.promptTokens` (retaining `>= 8%` safety headroom) while keeping every request strictly within `safePromptTokens` (default `24,576`) and `promptTokens + maxTokens <= maxContextTokens` (default `32,768`).

---

## Quick Start (30 Seconds)

### Prerequisites

- **Node.js `>= 22`**
- A funded FLOP wallet (Polkadot JSON keystore or sr25519 signer URI) for `serve`, `chat`, and `run`. (`pick` and `prompt` require **no wallet**.)

### Install & Build

```bash
git clone https://github.com/mmc-98/flop-agent.git
cd flop-agent
npm install
npm run build
```

### 1. Discover Healthy Miners (No Wallet Required)

```bash
npx flop-agent pick --turns 12
# or directly:
node dist/cli.js pick --turns 12
```

### 2. Configure Your Wallet

Copy `.env.example` to `.env` and supply **either** `FLOP_KEYSTORE_PATH` (+ `FLOP_KEYSTORE_PASSWORD`) **or** `FLOP_SIGNER_URI`:

```bash
cp .env.example .env
# Edit .env with your local wallet settings (never commit .env)
```

### 3. Start the OpenAI-Compatible Proxy

```bash
npx flop-agent serve --bind 127.0.0.1:8787 --turns 12
```

### 4. Connect Any OpenAI SDK

#### JavaScript / TypeScript (`openai` SDK)

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8787/v1",
  apiKey: "local-proxy",
});

// Reuse the same Compute Channel across turns via `user` or `X-Flop-Session-Id`
const history: OpenAI.Chat.ChatCompletionMessageParam[] = [
  { role: "system", content: "You are a concise engineering assistant." },
  { role: "user", content: "Explain Substrate compute channels in two sentences." },
];

const turn1 = await client.chat.completions.create({
  model: "auto",
  user: "my-session-01",
  messages: history,
});
console.log(turn1.choices[0]?.message.content);

history.push(
  { role: "assistant", content: turn1.choices[0]?.message.content ?? "" },
  { role: "user", content: "How does cooperative settlement avoid a challenge window?" },
);

const turn2 = await client.chat.completions.create({
  model: "auto",
  user: "my-session-01",
  messages: history,
});
console.log(turn2.choices[0]?.message.content);

// Explicitly settle and close the channel when finished
await fetch("http://127.0.0.1:8787/v1/sessions/my-session-01/close", { method: "POST" });
```

#### Python (`openai` SDK)

```python
from openai import OpenAI
import urllib.request

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local-proxy")

messages = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Summarize how cooperative channel close works."},
]

for prompt in [None, "Give a concrete 3-step lifecycle."]:
    if prompt:
        messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model="auto",
        messages=messages,
        extra_headers={"X-Flop-Session-Id": "py-session-01"},
    )
    reply = resp.choices[0].message.content
    print(reply)
    messages.append({"role": "assistant", "content": reply})

urllib.request.urlopen(
    urllib.request.Request("http://127.0.0.1:8787/v1/sessions/py-session-01/close", method="POST")
)
```

### 5. Connect Multi-Turn Coding & Agent Tools

Any OpenAI-compatible agent or IDE assistant naturally generates long-context multi-turn sessions (10–30+ turns per task) and reuses the same active Compute Channel automatically (clients without `X-Flop-Session-Id` or `user` share the `"default"` session, which settles cooperatively on idle timeout, `POST /v1/sessions/default/close`, or `Ctrl+C`):

- **Aider** (terminal coding agent):
  ```bash
  aider --openai-api-base http://127.0.0.1:8787/v1 --openai-api-key local-proxy --model openai/auto
  ```
- **Cline / Roo Code** (VS Code):
  - **API Provider**: `OpenAI Compatible`
  - **Base URL**: `http://127.0.0.1:8787/v1`
  - **API Key**: `local-proxy` (or your `FLOP_AGENT_API_KEY` if configured)
  - **Model ID**: `auto`
- **Continue** (`~/.continue/config.yaml`):
  ```yaml
  models:
    - name: FLOP Agent
      provider: openai
      model: auto
      apiBase: http://127.0.0.1:8787/v1
      apiKey: local-proxy
  ```
- **Open WebUI / LangChain / CrewAI**:
  - Set base URL to `http://127.0.0.1:8787/v1`, API key to `local-proxy` (or your `FLOP_AGENT_API_KEY`), and `model="auto"`.

### 6. Interactive Terminal REPL (`chat`)

```bash
node dist/cli.js chat --turns 12 --system "You are a helpful assistant."
```

Inside the REPL:
- `/close` — Cooperatively settle the active channel and print the settlement summary.
- `/stats` — Display active session and turn counts.
- `/exit` or `Ctrl+C` — Automatically settle the channel cooperatively before exiting.

### 7. Prompt-Driven Multi-Turn Runner (`prompt` & `run`)

Run deep multi-turn technical sessions on a single FLOP Compute Channel with **zero external LLM API keys**: generate a progressive question set in your own AI chat UI (**ChatGPT, Claude, Gemini, DeepSeek, or Qwen**), save the text locally, and replay all turns automatically on FLOP.

#### Step 1: Print a Ready-to-Paste Prompt (`prompt`, no wallet needed)

```bash
node dist/cli.js prompt --turns 15 --topic "Raft vs Paxos consensus trade-offs"
# Optionally ground the prompt with a local design doc or source excerpt (<= 64 KiB):
node dist/cli.js prompt --turns 15 --topic "Review architecture" --file ./design-notes.md
```

Copy-paste the printed prompt into ChatGPT / Claude / Gemini / DeepSeek / Qwen (or copy the template below directly) and save its reply to `./sessions/raft-vs-paxos.questions.txt`:

```text
Generate exactly 15 progressive technical user questions for ONE continuous multi-turn engineering conversation.

Topic: Raft vs Paxos consensus trade-offs

Conversation structure and progression:
- Phase 1 (Turns 1-4): core mechanics, architecture boundaries, data structures, and invariants.
- Phase 2 (Turns 5-9): quantitative trade-offs, concurrency/error edge cases, and failure modes building on prior turns.
- Phase 3 (Turns 10-14): high-load/extreme scenarios, concrete implementation verification, counterexamples, and tuning.
- Phase 4 (Turn 15): end-to-end engineering checklist, trade-off matrix, and synthesis.

Strict output format:
- Output ONLY the 15 questions, formatted as "Turn 1: ..." through "Turn 15: ...".
- Separate each turn with a standalone line containing only `---`.
- Do NOT include any introduction, commentary, epilogue, or outer Markdown code fence.
```

#### Step 2: Run All Turns in One Multi-Turn FLOP Session (`run`)

```bash
node dist/cli.js run --questions ./sessions/raft-vs-paxos.questions.txt

# Optionally inject a reference file into Turn 1 or opt into multi-channel rollover:
node dist/cli.js run \
  --questions ./sessions/raft-vs-paxos.questions.txt \
  --file ./design-notes.md \
  --out ./sessions/raft-report.md \
  --allow-rollover
```

- **Resilient plain-text parsing**: accepts `Turn N: ...` separated by `---` (ignoring `---` inside code fences), web-LLM numbered copy-paste (`1.`, `1)`, `**1.**`, `Q1:`, `第1轮：`, automatically stripping preamble), JSON arrays, or one question per line.
- **Automatic sizing**: when `--turns` is omitted, `run` sizes `/api/pick?turns=N` and escrow to the exact number of questions in `--questions`.
- **Single-channel default**: stops cleanly and settles cooperatively when the active channel reaches capacity; pass `--allow-rollover` to open a new channel and continue remaining turns.
- **Safe interrupt & export**: press `Ctrl+C` once to stop issuing turns and wait cooperatively for settlement; press `Ctrl+C` a second time to skip remaining cooling wait without unilateral force-settle. Full Q&A transcripts are written with `0600` permissions under `./sessions/` (gitignored by default) without modifying your input questions file.

---

## Community Failover, Model Selection & Direct Miner Mode

`flop-agent` defaults to `https://flop.0block.net/api/pick`, works with **any** directory implementing the `/api/pick` JSON contract, and can target any community FLOP Testnet miner directly:

- **Community Failover (When `0block` Returns HTTP `503` / `0` Free Slots)**:
  ```bash
  node dist/cli.js serve --turns 8 --pool-url https://hayesfloptribe.com/api/pick --budget <FLOP>
  # Works identically for `run --questions`:
  node dist/cli.js run --questions ./sessions/topic.questions.txt --pool-url https://hayesfloptribe.com/api/pick --budget <FLOP>
  ```
  Third-party pools publish single-turn escrow only, so set `--budget <FLOP>` for the whole session yourself — cooperative close pays the full locked escrow to the miner. You can also browse ready community miners at `https://hayesfloptribe.com/api/session-offers` or `https://flopmesh.com/api/miners` and connect via direct miner mode below.
- **Filter by Model (Pass `?model=` Inside `--pool-url`)**:
  ```bash
  node dist/cli.js serve --turns 8 --pool-url 'https://flop.0block.net/api/pick?model=qwen/qwen3-32b-fp8'
  # Community failover with the same model filter:
  node dist/cli.js serve --turns 8 --pool-url 'https://hayesfloptribe.com/api/pick?model=qwen/qwen3-32b-fp8' --budget <FLOP>
  ```
- **Alternate Pool Directory**:
  ```bash
  FLOP_POOL_PICK_URL=https://your-pool.example/api/pick node dist/cli.js serve
  ```
- **Direct Single Miner (Bypass Pool Directory)**:
  ```bash
  node dist/cli.js serve \
    --miner <MINER_SS58_ADDRESS> \
    --endpoint https://miner.example.org \
    --model qwen/qwen2.5-14b-instruct \
    --indexer-url https://indexer.example.org
  ```
- **Fee Multiplier Guard**:
  By default `--max-fee-multiplier 0` disables the static 50x SDK fee ceiling so testnet fee bursts (e.g., 100x) do not block channel opens. Pass `--max-fee-multiplier 25` (or set `FLOP_MAX_FEE_MULTIPLIER=25`) to enforce a custom cap.

---

## HTTP Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/healthz` | `GET` | Health and session counters (`activeSessions`, `pendingCloses`, `totalTurns`, `totalRollovers`, `totalCooperativeCloses`) |
| `/v1/models` | `GET` | OpenAI-compatible model listing from active sessions or pool discovery |
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completions (non-streaming JSON and SSE `stream: true`); binds channel via `X-Flop-Session-Id` header or `user` body field |
| `/v1/sessions/:id/close` | `POST` | Explicitly trigger cooperative close (or enqueue deferred cooling close) for session `:id` |

Response headers on `/v1/chat/completions` include `X-Flop-Session-Id`, `X-Flop-Channel-Id`, `X-Flop-Turns`, `X-Flop-Rollover`, `X-Flop-Aggregate-Gn`, and (when known on-chain) `X-Flop-Max-Settleable-Gn`.

---

## Security & Operational Boundaries

- **Loopback-Only & Browser CSRF / DNS-Rebinding Protection**: `serve` strictly binds to `127.0.0.1:8787` (or `localhost` / `::1`) and refuses non-loopback hosts unless `--allow-public-bind` is explicitly supplied. In loopback mode, non-loopback `Host` headers and cross-origin `POST` requests with an `Origin` header are rejected (`403`), and `/v1/chat/completions` requires `Content-Type: application/json` (`415`).
- **Optional Bearer Auth**: Set `FLOP_AGENT_API_KEY` to require `Authorization: Bearer <key>` on all `/v1/*` routes (constant-time comparison).
- **Single-Wallet Scope**: Designed strictly for single-wallet on-demand inference sessions with serialized extrinsic submission and pre-open balance verification. Never logs wallet seeds, mnemonics, keystore contents, or passwords.
- **Transport Safety**: Only permits `https://` or loopback `http://` miner endpoints. Always sends an explicit `User-Agent: flop-agent/0.1.0` header.
- **Test Verification**: Run `npm run typecheck && npm run build && npm test`.

---

## License

[MIT](./LICENSE)
