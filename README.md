# Multi-Agent Research System

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-339933)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-19-61DAFB)](https://react.dev)
[![Tailwind](https://img.shields.io/badge/Tailwind-3-06B6D4)](https://tailwindcss.com)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED)](https://docker.com)

End-to-end AI research system: accepts a topic, searches ArXiv/OpenAlex/Exa via DeepSeek, writes a LaTeX paper, fact-checks it with a deep review loop, and serves results through a React UI with real-time SSE streaming.

---

## Architecture

![System Architecture](system_diagram.png)

### Multi-Agent Topology

```
Planner ──► Approval Gate ──► Search Agent ──► Writer Agent ──► Review Team ──► Supervisor
             (opt-in)         parallel fan-out  draft/compile/    citation ─┐        │
                              + ReAct loop       repair (max 3)    fact ─────┼──►     │
                              ArXiv/OpenAlex/Exa                 style ────┘        │
                                                                                    │
        ┌───────────────────────────────────────────────────────────────────────────┤
        ▼                              ▼                        ▼                   ▼
       END                      Search Agent                Analyst             Writer Agent
  (score ≥ 80,              (source gap, one           (claim gap, one      (prose gap or
   budget/time exhausted)    repair round)              analysis round)      revisions remain)
```

The workers are agents, not fixed LLM steps. The search worker chooses its own
tools and queries. The writer compiles its own LaTeX and repairs compile errors.
The review team runs three specialists in parallel and aggregates their scores.

A deterministic **supervisor** owns routing. It never writes, searches, or
reviews; it reads the review dimensions and issues, enforces repair budgets, and
issues a typed `Handoff` to the next specialist. Routing is code rather than an
LLM call, so it is reproducible and cannot loop. Every worker reports a typed
`AgentResult` (`ok` / `partial` / `failed`) to the shared blackboard.

| Agent | Type | Responsibility |
|-------|------|----------------|
| **Planner** | LLM step | Generates focused search queries and a research direction |
| **Approval gate** | Interrupt (opt-in) | Pauses after planning until a human approves or rejects the plan |
| **Search agent** | ReAct subgraph | Fetches planned queries in parallel, then chooses ArXiv/OpenAlex/Exa, assesses coverage, and refines queries in a bounded loop |
| **Curator** | LLM step | Ranks, deduplicates, and assigns citation keys to the retrieved sources |
| **Analyst** | LLM specialist | Checks flagged claims against sources and gives the writer concrete fixes |
| **Writer agent** | Subgraph | Drafts LaTeX, compiles it, reads the `pdflatex` log, and repairs errors |
| **Citation checker** | Deterministic | Extracts `\cite`/`\bibitem` keys and flags missing or fabricated citations |
| **Fact checker** | LLM specialist | Verifies claims against source abstracts |
| **Style checker** | LLM specialist | Checks structure, writing, and LaTeX correctness |
| **Review aggregator** | Deterministic | Weights the three reviews into a 0–100 score and merged feedback |
| **Supervisor** | Deterministic router | Accepts, repairs sources, analyzes claims, or sends the paper back to the writer |

The run ends when the score is ≥ 80 or the revision budget is exhausted. Low
citation scores route to the search agent for one source-repair round;
unsupported or misattributed claims route to the analyst for one claim-check
round; prose and LaTeX issues go to the writer.

---

## Features

- **Agentic search** — the search worker decides which of ArXiv/OpenAlex/Exa to call, assesses coverage, and refines queries in a bounded ReAct loop
- **Parallel search fan-out** — the first planned queries hit all providers concurrently; tool calls emitted in one turn also run in parallel
- **Cost and latency budgets** — token usage is priced per call, accumulated per run, and the supervisor stops cleanly at `MAX_BUDGET_PER_RUN` or `MAX_RUN_SECONDS`
- **Budget-aware breadth** — Higher `max_budget` → more queries, more results per source, includes Exa
- **Self-repairing LaTeX** — the writer agent compiles its draft, feeds `pdflatex` errors back into a repair loop (up to 3 attempts), and auto-fixes missing boilerplate
- **Parallel review team** — citation, fact, and style specialists run concurrently; the aggregator weights their scores 40/25/35
- **Supervisor-driven routing** — a deterministic supervisor reads review findings and sends work to the search agent (source gaps), analyst (claim gaps), or writer (prose/LaTeX), with bounded recovery budgets and typed handoffs
- **Typed worker results** — every agent appends an `AgentResult` (`ok`/`partial`/`failed`) so failures degrade visibly instead of silently
- **Opt-in human approval** — `HUMAN_APPROVAL=true` pauses after planning; resume with `POST /research/approve/{thread_id}`. Off by default, so the existing API and frontend contract is unchanged
- **Postgres checkpointing** — every graph step is checkpointed; `thread_id` is a real resumable run ID, including paused approval runs
- **Smart JSON parsing** — Handles invalid backslash escapes, trailing commas, markdown fences from LLM output
- **Real-time SSE streaming** — `/research/run/stream` pushes planner → search → analyst → writer → reviewer → supervisor progress to the UI, plus `approval_required` when human approval is enabled
- **PDF compilation** — Docker container runs `pdflatex` 3× for correct citation cross-references
- **Dark/light theme** — Persistent toggle via Tailwind `dark:` class, emerald accent in both modes
- **Research history** — All results persisted to PostgreSQL, browsable from the UI
- **LangSmith observability** — Full tracing of every LLM call and agent step (optional, key-based)
- **nginx reverse proxy** — SSL termination via Let's Encrypt certbot, SSE-safe buffering off, HTTP→301→HTTPS
- **Vercel deployment** — SPA rewrites configured, `VITE_API_URL` env var for production API base

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3.12, FastAPI, LangGraph, LangChain-OpenAI |
| **Database** | PostgreSQL 16 (async via asyncpg + SQLAlchemy; LangGraph Postgres checkpointer via psycopg) |
| **PDF** | TeX Live (pdflatex ×3 passes) |
| **Frontend** | React 19, Vite, Tailwind CSS v3, motion, Phosphor Icons |
| **LLM** | DeepSeek `deepseek-chat` (OpenAI-compatible API) |
| **Search APIs** | ArXiv, OpenAlex, Exa (optional) |
| **Reverse Proxy** | nginx (SSL termination, SSE proxy, Let's Encrypt certbot) |
| **Observability** | LangSmith (tracing via `LANGSMITH_API_KEY`) |
| **Infrastructure** | Docker Compose, Oracle Cloud VM, Vercel, DuckDNS, Let's Encrypt |

---

## Quick Start (Development)

### Prerequisites

- Docker & Docker Compose
- [DeepSeek API key](https://platform.deepseek.com)

### Setup

```bash
git clone <repo-url>
cd multi-agent

# Copy environment template
cp .env.prod.template .env

# Edit .env with your API keys
nano .env
```

Required in `.env`:
```env
DEEPSEEK_API_KEY=sk-...
EXA_API_KEY=       # optional, skip if not using Exa
LANGSMITH_TRACING=false
```

### Run

```bash
docker compose up --build -d
```

Backend at `http://localhost:8000`, health check at `/health`.

### Local backend (Windows)

The Postgres checkpointer requires a selector event loop on Windows. Start the
API with:

```bash
python run_dev.py --port 8000
```

Do not use `uvicorn app.main:app` directly on Windows: psycopg rejects the
default `ProactorEventLoop`, and the app falls back to in-memory checkpoints.

`run_dev.py` is a Windows-only development helper. It is excluded from the
Docker build context; the production image starts `uvicorn` directly.

### Frontend (development)

```bash
cd frontend
npm install
npm run dev
```

Opens at `http://localhost:5173` — Vite proxies API calls to the backend.

---

## Production Deployment

```
┌─ User ───────────────────────────────────────────────────┐
│  https://ressearch.duckdns.org  ────  Vercel (frontend)  │
│                                          │                │
│  Frontend calls API at VITE_API_URL ─────┘                │
│  (e.g. https://ressearch.duckdns.org)                     │
└───────────────────────────────────────────────────────────┘
                           │ HTTPS
                           ▼
┌─ Oracle Cloud VM ────────────────────────────────────────┐
│  DuckDNS ──► nginx (port 443, SSL via certbot)           │
│               │ proxy_pass http://127.0.0.1:8000         │
│               ▼                                          │
│  Docker: agent (FastAPI) ←──→ db (PostgreSQL 16)         │
│               │ ─── LangSmith (tracing)                   │
│               │ ─── ArXiv / OpenAlex / Exa (search)      │
└──────────────────────────────────────────────────────────┘
```

### Backend (Oracle Cloud VM)

```bash
# On the VM
git clone <repo-url>
cd multi-agent

cp .env.prod.template .env.prod
nano .env.prod   # fill in secrets and CORS_ORIGINS

./deploy.sh
```

**Infrastructure stack on the VM:**

| Component | Detail |
|-----------|--------|
| **Docker** | `docker-compose.prod.yml` — agent (FastAPI) + db (PostgreSQL 16) |
| **nginx** | Reverse proxy on port 80/443, SSL termination, SSE-safe (`proxy_buffering off`) |
| **SSL** | Let's Encrypt certbot, auto-renewal via systemd timer |
| **DNS** | DuckDNS (`ressearch.duckdns.org` → VM public IP) |
| **Firewall** | iptables: SSH, HTTP, HTTPS allowed; reject-all catch rule |

**Firewall setup** (iptables rules on the VM):
```bash
sudo iptables -I INPUT ... -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT ... -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

### Frontend (Vercel)

1. Push repo to GitHub
2. On Vercel: **Add New Project → Import GitHub repo**
3. Root directory: `frontend`
4. Environment variable: `VITE_API_URL=https://ressearch.duckdns.org`
5. Deploy

`vercel.json` provides SPA rewrites (`/(.*)` → `/index.html`).

### Connect

- Set `CORS_ORIGINS` in `.env.prod` to your Vercel URL (or `*`)
- Restart backend after config changes: `docker compose -f docker-compose.prod.yml up -d agent`

### SSL Renewal

Certbot auto-renewal is pre-configured as a systemd timer. To test manually:
```bash
sudo certbot renew --dry-run
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/research/run` | Run full pipeline (blocking) |
| `POST` | `/research/run/stream` | Run pipeline with SSE streaming |
| `POST` | `/research/approve/{thread_id}` | Approve or reject a paused run (`HUMAN_APPROVAL=true` only) |
| `GET` | `/research/history` | List past research runs |
| `GET` | `/research/result/{id}` | Get full result by thread ID |
| `POST` | `/compile` | Compile LaTeX to PDF |
| `POST` | `/research/download-latex` | Download .tex file |

### Human approval (optional)

Set `HUMAN_APPROVAL=true` to pause after planning. `POST /research/run` then
returns `status="awaiting_approval"`, and the SSE stream emits an
`approval_required` event with the thread ID, plan, and research direction.
Resume the checkpointed run with:

```bash
curl -X POST http://localhost:8000/research/approve/<thread_id> \
  -H "Content-Type: application/json" \
  -d '{"approved": true, "feedback": "focus on 2024+ papers"}'
```

The bundled frontend does not include an approval UI; leave the flag off to
keep the existing API and UI behavior unchanged.

---

## Configuration

### Backend (.env.prod)

| Variable | Default | Description |
|----------|---------|-------------|
| `DEEPSEEK_API_KEY` | — | DeepSeek API key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek model name (must support tool calling) |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible API base URL |
| `LLM_INPUT_PRICE_PER_MTOK` | `0.28` | USD per million input tokens, used for budget accounting |
| `LLM_OUTPUT_PRICE_PER_MTOK` | `1.10` | USD per million output tokens, used for budget accounting |
| `EXA_API_KEY` | — | Exa search API key (optional) |
| `DATABASE_URL` | `postgresql://agent:agent@db:5432/agent_checkpoints` | PostgreSQL connection |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith observability |
| `LANGSMITH_API_KEY` | — | LangSmith API key (starts with `lsv2_pt_`) |
| `MAX_BUDGET_PER_RUN` | `0.50` | Server-side per-run cost cap and default in USD (`0` disables the cost stop) |
| `MAX_RUN_SECONDS` | `900` | Wall-clock budget per run (`0` disables the timeout stop) |
| `MAX_REVISIONS` | `3` | Server-side revision cap and default |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `CHECKPOINTING_ENABLED` | `true` | Use the Postgres checkpointer (falls back to in-memory if unavailable) |
| `CHECKPOINT_POOL_MAX_SIZE` | `10` | Max connections in the checkpoint pool |
| `SEARCH_MAX_ITERATIONS` | `3` | Max tool-calling rounds for the search agent |
| `SEARCH_FANOUT_QUERIES` | `4` | Planned queries fetched concurrently before the ReAct loop |
| `MAX_SEARCH_WORKERS` | `8` | Max threads for parallel search calls |
| `MAX_SOURCES_PER_RUN` | `20` | Hard cap on curated sources |
| `MAX_COMPILE_ATTEMPTS` | `3` | Max writer compile/repair attempts |
| `COMPILE_PDFS` | `true` | Compile inside the writer agent (skipped automatically if `pdflatex` is absent) |
| `MAX_SEARCH_ROUNDS` | `1` | Supervisor source-repair rounds per run |
| `MAX_ANALYST_ROUNDS` | `1` | Supervisor claim-analysis rounds per run |
| `HUMAN_APPROVAL` | `false` | Pause after planning and wait for `POST /research/approve/{thread_id}` |

### Frontend (Vercel env vars)

| Variable | Description |
|----------|-------------|
| `VITE_API_URL` | Backend base URL (e.g. `https://ressearch.duckdns.org` or empty for dev proxy) |

### nginx (sites-enabled/research)

| Directive | Value |
|-----------|-------|
| `proxy_buffering` | `off` (required for SSE streaming) |
| `proxy_pass` | `http://127.0.0.1:8000` |
| SSL | Let's Encrypt via certbot, auto-renewal |
| HTTP→HTTPS | 301 redirect managed by certbot |

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push and open a pull request

---

## License

[MIT](LICENSE)
