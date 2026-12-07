import json
import logging
import os
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.database import get_history, get_run, init_db, save_run
from app.graph import build_graph
from app.state import (
    AgentResult,
    AgentReview,
    ClaimFinding,
    Handoff,
    ResearchState,
    ReviewIssue,
    Source,
)
from app.tools.latex import compile_latex_pdf

logger = logging.getLogger("app.main")

# LangGraph checkpoints Pydantic values with msgpack. Custom types must be
# explicitly allowlisted so a future strict default cannot silently drop them.
_CHECKPOINT_TYPES = [
    ResearchState,
    Source,
    ReviewIssue,
    AgentReview,
    Handoff,
    AgentResult,
    ClaimFinding,
]


def _checkpoint_serde() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=settings.log_level)

    if settings.human_approval and not settings.checkpointing_enabled:
        raise RuntimeError(
            "HUMAN_APPROVAL=true requires CHECKPOINTING_ENABLED=true; "
            "a paused run cannot be resumed without a checkpointer."
        )

    if settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    await init_db()

    graph_builder = build_graph()
    checkpoint_stack = AsyncExitStack()
    checkpointer = None

    if settings.checkpointing_enabled:
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            pool = AsyncConnectionPool(
                conninfo=settings.database_url,
                min_size=1,
                max_size=settings.checkpoint_pool_max_size,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
                open=False,
            )
            await checkpoint_stack.enter_async_context(pool)
            checkpointer = AsyncPostgresSaver(pool, serde=_checkpoint_serde())
            await checkpointer.setup()
            logger.info("Postgres checkpointer ready")
        except Exception:
            logger.exception(
                "Postgres checkpointer unavailable; falling back to in-memory checkpoints"
            )
            await checkpoint_stack.aclose()
            checkpoint_stack = AsyncExitStack()
            from langgraph.checkpoint.memory import InMemorySaver

            if settings.human_approval:
                logger.warning(
                    "Human approval enabled with in-memory checkpoints; "
                    "paused runs will not survive a restart"
                )
            checkpointer = InMemorySaver(serde=_checkpoint_serde())

    app.graph = graph_builder.compile(checkpointer=checkpointer)
    app.state.checkpoint_stack = checkpoint_stack

    try:
        yield
    finally:
        await checkpoint_stack.aclose()


app = FastAPI(title="Multi-Agent Research System", lifespan=lifespan)

origins = [s.strip() for s in settings.cors_origins.split(",") if s.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": settings.deepseek_model,
        "human_approval": settings.human_approval,
        "max_budget_per_run": settings.max_budget_per_run,
        "max_run_seconds": settings.max_run_seconds,
    }


class ResearchRequest(BaseModel):
    topic: str
    max_budget: float = settings.max_budget_per_run
    max_revisions: int = settings.max_revisions


class ResearchResponse(BaseModel):
    thread_id: str
    topic: str
    status: str
    latex_content: str
    review_score: int
    review_feedback: str
    sources: list[dict]
    errors: list[str]
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    stop_reason: str = ""


def _sources_payload(sources: list[Source]) -> list[dict]:
    return [source.model_dump() for source in sources]


def _initial_state(req: ResearchRequest) -> ResearchState:
    # The request may lower the run budget but never raise or disable the
    # server-side caps, so a public caller cannot turn off cost enforcement.
    budget = req.max_budget if req.max_budget > 0 else settings.max_budget_per_run
    if settings.max_budget_per_run > 0:
        budget = min(budget, settings.max_budget_per_run)

    return ResearchState(
        topic=req.topic,
        max_budget=budget,
        max_revisions=max(0, min(req.max_revisions, settings.max_revisions)),
        max_search_rounds=settings.max_search_rounds,
        max_analyst_rounds=settings.max_analyst_rounds,
    )


def _coerce_state(result) -> ResearchState:
    if isinstance(result, dict):
        return ResearchState(**{
            key: value for key, value in result.items() if key != "__interrupt__"
        })
    return result


def _to_response(thread_id: str, state: ResearchState) -> ResearchResponse:
    return ResearchResponse(
        thread_id=thread_id,
        topic=state.topic,
        status=state.status,
        latex_content=state.latex_content,
        review_score=state.review_score,
        review_feedback=state.review_feedback,
        sources=_sources_payload(state.sources),
        errors=state.errors,
        total_cost=state.total_cost,
        total_latency_ms=state.total_latency_ms,
        stop_reason=state.stop_reason,
    )


async def _persist_state(thread_id: str, state: ResearchState) -> None:
    await save_run(
        thread_id=thread_id,
        topic=state.topic,
        status=state.status,
        latex_content=state.latex_content,
        review_score=state.review_score,
        review_feedback=state.review_feedback,
        sources=_sources_payload(state.sources),
        errors=state.errors or [],
    )


@app.post("/research/run", response_model=ResearchResponse)
async def run_research(req: ResearchRequest):
    thread_id = str(uuid.uuid4())[:8]

    config = {
        "configurable": {"thread_id": thread_id},
    }

    initial = _initial_state(req)

    result = await app.graph.ainvoke(initial, config)

    if isinstance(result, dict):
        interrupted = "__interrupt__" in result
    else:
        interrupted = False

    result = _coerce_state(result)

    if interrupted:
        result.status = "awaiting_approval"

    await _persist_state(thread_id, result)
    return _to_response(thread_id, result)


def _interrupt_payload(step: dict) -> dict:
    interrupts = step.get("__interrupt__") or ()
    if not interrupts:
        return {}
    value = getattr(interrupts[0], "value", None)
    return value if isinstance(value, dict) else {}


@app.post("/research/run/stream")
async def run_research_stream(req: ResearchRequest):
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    initial = _initial_state(req)

    def _sse(event_type: str, data: dict) -> str:
        return f"data: {json.dumps({'type': event_type, **data})}\n\n"

    async def event_generator():
        try:
            yield _sse("status", {"message": "Pipeline started — planning..."})

            accumulated = initial.model_dump()
            seen = {"planner": False, "searcher": False, "writer": 0, "reviewer": 0}

            async for step in app.graph.astream(initial, config, stream_mode="updates"):
                if "__interrupt__" in step:
                    payload = _interrupt_payload(step)
                    accumulated["status"] = "awaiting_approval"

                    # The checkpoint exists as soon as the interrupt is raised,
                    # so the run is resumable even if the client disconnects.
                    try:
                        await save_run(
                            thread_id=thread_id,
                            topic=req.topic,
                            status="awaiting_approval",
                            latex_content="",
                            review_score=0,
                            review_feedback="",
                            sources=[],
                            errors=accumulated.get("errors", []),
                        )
                    except Exception:
                        logger.exception("Failed to persist paused run %s", thread_id)

                    yield _sse("approval_required", {
                        "thread_id": thread_id,
                        "topic": payload.get("topic", req.topic),
                        "queries": payload.get("queries", []),
                        "direction": payload.get("direction", ""),
                        "message": payload.get(
                            "message", "Approve the search plan to continue."
                        ),
                    })
                    return

                for node_name, output in step.items():
                    accumulated.update(output)

                    if node_name == "approval_gate":
                        if output.get("human_approved") is False:
                            yield _sse("status", {"message": "Approval gate: plan rejected — stopping"})
                        else:
                            yield _sse("status", {"message": "Approval gate: plan approved — starting search"})

                    elif node_name == "planner" and not seen["planner"]:
                        seen["planner"] = True
                        queries = output.get("search_plan", [])
                        yield _sse("plan", {"queries": queries})
                        yield _sse("status", {"message": f"Planner: {len(queries)} search queries generated"})

                    elif node_name == "searcher":
                        sources_raw = output.get("sources", [])
                        sources = _sources_payload(sources_raw)
                        if not seen["searcher"]:
                            seen["searcher"] = True
                            yield _sse("sources", {"sources": sources})
                            yield _sse("status", {"message": f"Searcher: {len(sources)} sources found"})
                        else:
                            yield _sse("status", {
                                "message": f"Searcher: repair round complete — {len(sources)} total sources"
                            })

                    elif node_name == "analyst":
                        claims = output.get("claims", [])
                        yield _sse("status", {
                            "message": f"Analyst: {len(claims)} claims checked against sources"
                        })

                    elif node_name == "writer":
                        seen["writer"] += 1
                        attempt = seen["writer"]
                        label = "Writing paper" if attempt == 1 else f"Revising (attempt {attempt})"
                        yield _sse("status", {"message": f"Writer: {label}"})

                    elif node_name == "reviewer":
                        seen["reviewer"] += 1
                        score = output.get("review_score", 0)
                        status = output.get("status", "")
                        yield _sse("review", {"score": score, "feedback": output.get("review_feedback", "")})
                        yield _sse("status", {"message": f"Reviewer: scored {score}/100 — {status}"})

                    elif node_name == "supervisor":
                        action = output.get("next_action", "")
                        detail = (output.get("agent_trace") or [{}])[0].get("detail", action)
                        yield _sse("status", {"message": f"Supervisor: {detail}"})

            sources = accumulated.get("sources", [])
            sources_dict = _sources_payload(sources)

            # Persist before emitting "complete". If the client closes the
            # stream immediately, the run still lands in history.
            try:
                await save_run(
                    thread_id=thread_id,
                    topic=req.topic,
                    status=accumulated.get("status", "completed"),
                    latex_content=accumulated.get("latex_content", ""),
                    review_score=accumulated.get("review_score", 0),
                    review_feedback=accumulated.get("review_feedback", ""),
                    sources=sources_dict,
                    errors=accumulated.get("errors", []),
                )
            except Exception:
                logger.exception("Failed to persist research run %s", thread_id)

            yield _sse("complete", {
                "result": {
                    "review_score": accumulated.get("review_score", 0),
                    "review_feedback": accumulated.get("review_feedback", ""),
                    "status": accumulated.get("status", ""),
                    "latex_content": accumulated.get("latex_content", ""),
                    "sources": sources_dict,
                    "errors": accumulated.get("errors", []),
                    "total_cost": accumulated.get("total_cost", 0.0),
                    "total_latency_ms": accumulated.get("total_latency_ms", 0.0),
                    "stop_reason": accumulated.get("stop_reason", ""),
                }
            })

        except Exception as e:
            await save_run(thread_id=thread_id, topic=req.topic, status="error", errors=[str(e)[:1000]])
            yield _sse("error", {"message": f"{type(e).__name__}: {str(e)[:1000]}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


class ApprovalRequest(BaseModel):
    approved: bool
    feedback: str = ""
    queries: list[str] | None = None


@app.post("/research/approve/{thread_id}", response_model=ResearchResponse)
async def approve_research(thread_id: str, req: ApprovalRequest):
    """Resume a run paused at the approval gate (opt-in via HUMAN_APPROVAL)."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await app.graph.aget_state(config)

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="Research run not found")

    if "approval_gate" not in (snapshot.next or ()):
        raise HTTPException(
            status_code=409,
            detail="Research run is not awaiting approval",
        )

    decision = {"approved": req.approved, "feedback": req.feedback}
    if req.queries is not None:
        decision["queries"] = req.queries

    try:
        result = await app.graph.ainvoke(Command(resume=decision), config)
    except Exception as exc:
        logger.exception("Failed to resume run %s", thread_id)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to resume run: {type(exc).__name__}: {exc}",
        ) from exc

    if isinstance(result, dict):
        result = _coerce_state(result)

    await _persist_state(thread_id, result)
    return _to_response(thread_id, result)


class CompileRequest(BaseModel):
    latex: str
    filename: str = "paper"


@app.post("/compile")
async def compile_latex(req: CompileRequest):
    pdf_bytes, log = await run_in_threadpool(
        compile_latex_pdf,
        req.latex,
        req.filename,
    )

    if pdf_bytes is None:
        raise HTTPException(
            status_code=422,
            detail=f"LaTeX compilation failed:\n{log}",
        )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{req.filename}.pdf"'},
    )


class LatexDownloadRequest(BaseModel):
    latex: str
    filename: str = "paper"


@app.post("/research/download-latex")
async def download_latex(req: LatexDownloadRequest):
    return PlainTextResponse(
        content=req.latex,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{req.filename}.tex"'},
    )


@app.get("/research/history")
async def research_history():
    runs = await get_history()
    return {"runs": runs}


@app.get("/research/result/{thread_id}")
async def research_result(thread_id: str):
    run = await get_run(thread_id)
    if not run:
        raise HTTPException(status_code=404, detail="Research run not found")
    return run



