# Updating the Oracle Cloud deployment

This runbook assumes the current production shape described in the README:
an Ubuntu VM running Docker Compose, nginx in front of the API, and the React
frontend on Vercel. Adjust paths and domains to match your server.

The repository lives at `/opt/multi-agent` in these examples. The app was
previously deployed with Mistral; this update switches it to DeepSeek and adds
parallel search plus cost/latency budgets.

---

## 0. What changes on the server

- `MISTRAL_API_KEY` / `MISTRAL_MODEL` are replaced by `DEEPSEEK_*`.
- New optional settings: `MAX_RUN_SECONDS`, `SEARCH_FANOUT_QUERIES`,
  `MAX_SEARCH_WORKERS`, `LLM_INPUT_PRICE_PER_MTOK`,
  `LLM_OUTPUT_PRICE_PER_MTOK`.
- The API and SSE contract is additive; the frontend needs no code change.
- No SQL schema migration is required. `research_runs` is unchanged and the
  LangGraph checkpoint tables are created idempotently at startup.
- `run_dev.py` is Windows-only and is excluded from the Docker build context.

---

## 1. Get the new code onto GitHub and the VM

The new commits currently exist only on your laptop. Push the branch first:

```bash
git push -u origin feat/multi-agent-supervisor
```

Then either:

- merge `feat/multi-agent-supervisor` into `main` on GitHub and deploy `main`, or
- deploy the feature branch directly.

On the VM:

```bash
cd /opt/multi-agent
git fetch --all --prune
git checkout main          # or feat/multi-agent-supervisor
git pull
```

Confirm the commit is present:

```bash
git log --oneline -5
```

You should see the `add parallel search and run budgets on DeepSeek` commit.

---

## 2. Back up before touching anything

```bash
cd /opt/multi-agent
STAMP=$(date +%F-%H%M)
BACKUP_DIR="$HOME/backups/multiagent-$STAMP"
mkdir -p "$BACKUP_DIR"

cp .env.prod "$BACKUP_DIR/env.prod.bak"

docker compose -f docker-compose.prod.yml exec -T db \
  pg_dump -U agent -d agent_checkpoints > "$BACKUP_DIR/db.sql"

ls -lh "$BACKUP_DIR"
```

Also take an OCI boot-volume backup from the console:
**Compute → Instances → your instance → Boot volume → Create backup**.

Do not continue unless the SQL dump is non-empty.

---

## 3. Update `.env.prod`

```bash
nano .env.prod
```

Remove:

```env
MISTRAL_API_KEY=...
MISTRAL_MODEL=...
```

Add or update:

```env
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com

MAX_BUDGET_PER_RUN=0.50
MAX_RUN_SECONDS=900
MAX_REVISIONS=3

SEARCH_FANOUT_QUERIES=4
MAX_SEARCH_WORKERS=8

# Use the current prices from your DeepSeek dashboard.
# These values are only used for budget accounting.
LLM_INPUT_PRICE_PER_MTOK=0.28
LLM_OUTPUT_PRICE_PER_MTOK=1.10

CORS_ORIGINS=https://your-app.vercel.app
HUMAN_APPROVAL=false
```

Keep your existing `EXA_API_KEY`, `LANGSMITH_*`, `LOG_LEVEL`, and recovery
budgets. `MAX_BUDGET_PER_RUN` is now a hard server-side cap, so set it to the
most you are willing to spend on one run. Requests can ask for less, never more.

Lock the file down:

```bash
chmod 600 .env.prod
```

---

## 4. Rebuild and restart

```bash
cd /opt/multi-agent
docker compose -f docker-compose.prod.yml up -d --build
```

The first build after this change can take several minutes because the image
includes TeX Live. The `.dockerignore` added in this release keeps `frontend/`,
`tests/`, `.env`, and other dev files out of the build context.

Check status and logs:

```bash
docker compose -f docker-compose.prod.yml ps
docker compose -f docker-compose.prod.yml logs --tail=200 agent
curl -s http://127.0.0.1:8000/health
```

`/health` should return:

```json
{"status":"ok","model":"deepseek-chat","human_approval":false,...}
```

If it still says Mistral, the old container is running:

```bash
docker compose -f docker-compose.prod.yml up -d --build --force-recreate agent
```

---

## 5. Verify with a real request

Run a small request on the VM:

```bash
curl -N --max-time 300 -X POST http://127.0.0.1:8000/research/run/stream \
  -H 'Content-Type: application/json' \
  -d '{"topic":"parameter-efficient fine-tuning","max_budget":0.02,"max_revisions":0}'
```

Look for a `"type":"complete"` event. A `status` of `budget_exhausted` is still a
successful, clean stop; a `5xx` or an `"type":"error"` event is not.

Then check through nginx:

```bash
curl -s https://YOUR_DOMAIN/health
```

Finally open the Vercel frontend and run a short topic. If the browser reports
CORS, fix `CORS_ORIGINS` and recreate the agent container.

---

## 6. Frontend

No frontend code change is required. In Vercel:

- `VITE_API_URL` must point at the API origin, for example
  `https://YOUR_DOMAIN`, or be empty if the frontend and API share an origin.
- Redeploy after changing `VITE_API_URL`.

If you serve the frontend from the VM instead:

```bash
cd /opt/multi-agent/frontend
npm ci
npm run build
# copy dist/ to the nginx web root, then:
sudo nginx -t && sudo systemctl reload nginx
```

---

## 7. Rollback

Keep the previous commit hash and image until the smoke test passes.

```bash
cd /opt/multi-agent
docker compose -f docker-compose.prod.yml down
git checkout <previous-good-commit>
docker compose -f docker-compose.prod.yml up -d --build
```

If the problem is configuration only, restore the env backup and restart.
Restore the SQL dump only if data was corrupted; it overwrites current data:

```bash
BACKUP_DIR="$HOME/backups/multiagent-YYYY-MM-DD-HHMM"

cp "$BACKUP_DIR/env.prod.bak" .env.prod
chmod 600 .env.prod

docker compose -f docker-compose.prod.yml stop agent
cat "$BACKUP_DIR/db.sql" | \
  docker compose -f docker-compose.prod.yml exec -T db \
  psql -U agent -d agent_checkpoints
docker compose -f docker-compose.prod.yml start agent
```

Keep backups outside the repository so a broad `git add` can never commit
secrets or user data.

---

## 8. nginx / SSE settings

SSE must not be buffered, and the read timeout must exceed `MAX_RUN_SECONDS`:

```nginx
location /research/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 1000s;
    proxy_send_timeout 1000s;
}
```

The API now also sends `X-Accel-Buffering: no` and `Cache-Control: no-cache`.

---

## 9. Oracle Cloud hardening checklist

- **Security Lists / NSGs:** allow `22` only from your IP, `80`/`443` from the
  internet. Do not expose `8000` publicly.
- **Port binding:** once nginx is confirmed working, bind the API to localhost
  in `docker-compose.prod.yml`:
  `"127.0.0.1:8000:8000"`.
- **TLS:** keep certbot renewal active, or move TLS to an OCI Load Balancer.
- **Secrets:** `.env.prod` stays `chmod 600`; move it to OCI Vault and instance
  principal when you can.
- **Postgres:** change the default `agent` password in a separate, planned
  migration; back up and update `DATABASE_URL` at the same time.
- **Disk:** the TeX Live image is large. Check `df -h` and `docker system df`;
  remove old images after a successful deploy, but keep one for rollback.
- **Memory:** check `free -h` and `docker stats`. A 1 GB VM is tight once
  pdflatex, the API, and Postgres run together.
- **Egress:** the VM needs HTTPS access to `api.deepseek.com`, `arxiv.org`,
  `export.arxiv.org`, `api.openalex.org`, `api.exa.ai` (if used), and
  `smith.langchain.com` (if tracing).
- **Backups:** schedule `pg_dump` to OCI Object Storage and keep boot-volume
  backups.
- **Monitoring:** install the OCI monitoring agent and alert on health, CPU,
  memory, disk, and 5xx rate.
- **CI/CD:** build the image in GitHub Actions and push it to OCIR, then pull it
  on the VM. This avoids rebuilding TeX Live on a small instance every deploy.

---

## 10. Troubleshooting

| Symptom | Check |
|---------|-------|
| `/health` returns 502 | `docker compose ... ps` and `logs agent` |
| `model` still Mistral | force-recreate the agent container after rebuild |
| DeepSeek `401` | key is missing, has whitespace, or belongs to another project |
| DeepSeek `402` | account has no balance or the plan does not include the model |
| CORS error in browser | `CORS_ORIGINS` must match the exact Vercel origin, no trailing slash |
| SSE stalls or arrives all at once | nginx buffering/timeouts, or a proxy in front of nginx |
| Run ends with `no_sources` | search providers blocked, rate-limited, or the topic was too narrow |
| Run ends with `budget_exhausted` | raise `MAX_BUDGET_PER_RUN` or the request budget |
| Build fails with no space | `df -h`, `docker system prune`, expand the boot volume |
| Container killed | `docker stats`, `dmesg`, increase VM memory or reduce workers |

Test DeepSeek directly inside the container without printing the key:

```bash
docker compose -f docker-compose.prod.yml exec agent python - <<'PY'
from langchain_core.messages import HumanMessage
from app.llm import get_llm
print(get_llm(0).invoke([HumanMessage(content="Reply with exactly: OK")]).content)
PY
```
