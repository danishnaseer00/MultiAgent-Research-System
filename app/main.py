import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import settings
from app.graph import build_graph
from app.state import ResearchState


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    graph_builder = build_graph()
    app.graph = graph_builder.compile()
    yield


app = FastAPI(title="Multi-Agent Research System", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.mistral_model}


class ResearchRequest(BaseModel):
    topic: str
    max_budget: float = 0.50
    max_revisions: int = 3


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


class CompileRequest(BaseModel):
    latex: str
    filename: str = "paper"


@app.post("/compile")
async def compile_latex(req: CompileRequest):
    with tempfile.TemporaryDirectory() as tmpdir:
        tex_path = Path(tmpdir) / f"{req.filename}.tex"
        tex_path.write_text(req.latex, encoding="utf-8")

        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", f"{req.filename}.tex"],
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode != 0:
            raise HTTPException(
                status_code=422,
                detail=f"LaTeX compilation failed:\n{result.stderr[-2000:]}",
            )

        pdf_path = Path(tmpdir) / f"{req.filename}.pdf"
        if not pdf_path.exists():
            raise HTTPException(status_code=422, detail="PDF was not generated")

        return FileResponse(
            pdf_path,
            media_type="application/pdf",
            filename=f"{req.filename}.pdf",
        )



