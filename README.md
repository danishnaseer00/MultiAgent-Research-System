# Multi-Agent Research System

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139-009688)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-339933)](https://langchain-ai.github.io/langgraph/)
[![React](https://img.shields.io/badge/React-19-61DAFB)](https://react.dev)
[![Tailwind](https://img.shields.io/badge/Tailwind-3-06B6D4)](https://tailwindcss.com)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED)](https://docker.com)

End-to-end AI research system: accepts a topic, searches ArXiv/OpenAlex/Exa via Mistral LLM, writes a LaTeX paper, fact-checks it with a deep review loop, and serves results through a React UI with real-time SSE streaming.

---

## Architecture

![System Architecture](system_diagram.png)

### Multi-Agent Topology

```
                         ┌─────────────┐
                         │   Planner   │
                         └──────┬──────┘
                                ▼
                    ┌───────────────────────┐
                    │     Search Agent      │
                    │  ReAct tool loop      │
                    │  ArXiv/OpenAlex/Exa   │
                    └──────────┬────────────┘
                               ▼
                    ┌───────────────────────┐
                    │     Writer Agent      │
                    │  draft → compile →    │
                    │  repair (max 3)       │
                    └──────────┬────────────┘
                               ▼
              ┌─────────────────────────────────┐
              │          Review Team            │
              │  citation ─┐                    │
              │  fact ─────┼──► aggregator      │
              │  style ────┘                    │
              └──────────────┬──────────────────┘
                             ▼
              score ≥ 80 or revisions exhausted?
                    │ yes                    │ no
                    ▼                        ▼
                   END                Writer (revise)
```

The top-level graph is deterministic; the workers are agents. The search
worker chooses its own tools and queries. The writer compiles its own LaTeX and
repairs compile errors. The review team runs three specialists in parallel and
aggregates their scores.

| Agent | Type | Responsibility |
|-------|------|----------------|
| **Planner** | LLM step | Generates focused search queries and a research direction |
| **Search agent** | ReAct subgraph | Chooses ArXiv/OpenAlex/Exa, assesses coverage, refines queries, caps at `search_max_iterations` |
| **Curator** | LLM step | Ranks, deduplicates, and assigns citation keys to the retrieved sources |
| **Writer agent** | Subgraph | Drafts LaTeX, compiles it, reads the `pdflatex` log, and repairs errors |
| **Citation checker** | Deterministic | Extracts `\cite`/`\bibitem` keys and flags missing or fabricated citations |
| **Fact checker** | LLM specialist | Verifies claims against source abstracts |
| **Style checker** | LLM specialist | Checks structure, writing, and LaTeX correctness |
| **Review aggregator** | Deterministic | Weights the three reviews into a 0–100 score and merged feedback |

The pipeline loops back to Writer if score < 80 and `revision_count < max_revisions`.

---

## Features

- **Agentic search** — the search worker decides which of ArXiv/OpenAlex/Exa to call, assesses coverage, and refines queries in a bounded ReAct loop
- **Budget-aware** — Higher `max_budget` → more queries, more results per source, includes Exa
- **Self-repairing LaTeX** — the writer agent compiles its draft, feeds `pdflatex` errors back into a repair loop (up to 3 attempts), and auto-fixes missing boilerplate
- **Parallel review team** — citation, fact, and style specialists run concurrently; the aggregator weights their scores 40/25/35
- **Postgres checkpointing** — every graph step is checkpointed; `thread_id` is a real resumable run ID
- **Smart JSON parsing** — Handles invalid backslash escapes, trailing commas, markdown fences from LLM output
- **Real-time SSE streaming** — `/research/run/stream` pushes planner → searcher → writer → reviewer progress to the UI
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
| **Backend** | Python 3.12, FastAPI, LangGraph, LangChain-MistralAI |
| **Database** | PostgreSQL 16 (async via asyncpg + SQLAlchemy; LangGraph Postgres checkpointer via psycopg) |
| **PDF** | TeX Live (pdflatex ×3 passes) |
| **Frontend** | React 19, Vite, Tailwind CSS v3, motion, Phosphor Icons |
| **LLM** | Mistral-small-2506 (via Mistral AI API) |
| **Search APIs** | ArXiv, OpenAlex, Exa (optional) |
| **Reverse Proxy** | nginx (SSL termination, SSE proxy, Let's Encrypt certbot) |
| **Observability** | LangSmith (tracing via `LANGSMITH_API_KEY`) |
| **Infrastructure** | Docker Compose, Oracle Cloud VM, Vercel, DuckDNS, Let's Encrypt |

---

## Quick Start (Development)

### Prerequisites

- Docker & Docker Compose
- [Mistral API key](https://console.mistral.ai)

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
MISTRAL_API_KEY=mk_...
EXA_API_KEY=       # optional, skip if not using Exa
LANGSMITH_TRACING=false
```

### Run

```bash
docker compose up --build -d
```

Backend at `http://localhost:8000`, health check at `/health`.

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
| `GET` | `/research/history` | List past research runs |
| `GET` | `/research/result/{id}` | Get full result by thread ID |
| `POST` | `/compile` | Compile LaTeX to PDF |
| `POST` | `/research/download-latex` | Download .tex file |

---

## Configuration

### Backend (.env.prod)

| Variable | Default | Description |
|----------|---------|-------------|
| `MISTRAL_API_KEY` | — | Mistral AI API key |
| `MISTRAL_MODEL` | `mistral-small-2506` | Model name |
| `EXA_API_KEY` | — | Exa search API key (optional) |
| `DATABASE_URL` | `postgresql://agent:agent@db:5432/agent_checkpoints` | PostgreSQL connection |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith observability |
| `LANGSMITH_API_KEY` | — | LangSmith API key (starts with `lsv2_pt_`) |
| `MAX_BUDGET_PER_RUN` | `0.50` | Default search budget |
| `MAX_REVISIONS` | `3` | Max revision cycles |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `CHECKPOINTING_ENABLED` | `true` | Use the Postgres checkpointer (falls back to in-memory if unavailable) |
| `CHECKPOINT_POOL_MAX_SIZE` | `10` | Max connections in the checkpoint pool |
| `SEARCH_MAX_ITERATIONS` | `3` | Max tool-calling rounds for the search agent |
| `MAX_SOURCES_PER_RUN` | `20` | Hard cap on curated sources |
| `MAX_COMPILE_ATTEMPTS` | `3` | Max writer compile/repair attempts |
| `COMPILE_PDFS` | `true` | Compile inside the writer agent (skipped automatically if `pdflatex` is absent) |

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
