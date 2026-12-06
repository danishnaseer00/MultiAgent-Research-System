import json
import logging
import os
import uuid
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.graph import build_graph
from app.state import ResearchState
from app.database import init_db, save_run, get_history, get_run
from app.tools.latex import compile_latex_pdf

logger = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=settings.log_level)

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
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()
            logger.info("Postgres checkpointer ready")
        except Exception:
            logger.exception(
                "Postgres checkpointer unavailable; falling back to in-memory checkpoints"
            )
            await checkpoint_stack.aclose()
            checkpoint_stack = AsyncExitStack()
            from langgraph.checkpoint.memory import InMemorySaver

            checkpointer = InMemorySaver()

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
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.mistral_model}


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


@app.post("/research/run", response_model=ResearchResponse)
async def run_research(req: ResearchRequest):
    thread_id = str(uuid.uuid4())[:8]

    config = {
        "configurable": {"thread_id": thread_id},
    }

    initial = ResearchState(
        topic=req.topic,
        max_budget=req.max_budget,
        max_revisions=req.max_revisions,
    )

    result = await app.graph.ainvoke(initial, config)

    if isinstance(result, dict):
        result = ResearchState(**result)

    await save_run(
        thread_id=thread_id,
        topic=result.topic,
        status=result.status,
        latex_content=result.latex_content,
        review_score=result.review_score,
        review_feedback=result.review_feedback,
        sources=[s.model_dump() for s in result.sources] if result.sources else [],
        errors=result.errors or [],
    )

    return ResearchResponse(
        thread_id=thread_id,
        topic=result.topic,
        status=result.status,
        latex_content=result.latex_content,
        review_score=result.review_score,
        review_feedback=result.review_feedback,
        sources=[s.model_dump() for s in result.sources],
        errors=result.errors,
    )


@app.post("/research/run/stream")
async def run_research_stream(req: ResearchRequest):
    thread_id = str(uuid.uuid4())[:8]
    config = {"configurable": {"thread_id": thread_id}}
    initial = ResearchState(
        topic=req.topic,
        max_budget=req.max_budget,
        max_revisions=req.max_revisions,
    )

    def _sse(event_type: str, data: dict) -> str:
        return f"data: {json.dumps({'type': event_type, **data})}\n\n"

    async def event_generator():
        try:
            yield _sse("status", {"message": "Pipeline started — planning..."})

            accumulated = initial.model_dump()
            seen = {"planner": False, "searcher": False, "writer": 0, "reviewer": 0}

            async for step in app.graph.astream(initial, config, stream_mode="updates"):
                for node_name, output in step.items():
                    accumulated.update(output)

                    if node_name == "planner" and not seen["planner"]:
                        seen["planner"] = True
                        queries = output.get("search_plan", [])
                        yield _sse("plan", {"queries": queries})
                        yield _sse("status", {"message": f"Planner: {len(queries)} search queries generated"})

                    elif node_name == "searcher" and not seen["searcher"]:
                        seen["searcher"] = True
                        sources_raw = output.get("sources", [])
                        sources = [s.model_dump() if hasattr(s, "model_dump") else s for s in sources_raw]
                        yield _sse("sources", {"sources": sources})
                        yield _sse("status", {"message": f"Searcher: {len(sources)} sources found"})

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

            sources = accumulated.get("sources", [])
            sources_dict = [s.model_dump() if hasattr(s, "model_dump") else s for s in sources]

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
                }
            })

        except Exception as e:
            await save_run(thread_id=thread_id, topic=req.topic, status="error", errors=[str(e)[:1000]])
            yield _sse("error", {"message": f"{type(e).__name__}: {str(e)[:1000]}"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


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



