import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, Text, DateTime, JSON, select, desc
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


class ResearchRun(Base):
    __tablename__ = "research_runs"

    id = Column(String, primary_key=True)
    topic = Column(String, nullable=False)
    status = Column(String, nullable=False, default="started")
    latex_content = Column(Text, default="")
    review_score = Column(Integer, default=0)
    review_feedback = Column(Text, default="")
    sources = Column(JSON, default=list)
    errors = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


_db_url = settings.database_url.replace("postgresql://", "postgresql+asyncpg://")
engine = create_async_engine(_db_url)
async_session = async_sessionmaker(engine, expire_on_commit=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def save_run(
    thread_id: str,
    topic: str,
    status: str,
    latex_content: str = "",
    review_score: int = 0,
    review_feedback: str = "",
    sources: list | None = None,
    errors: list | None = None,
):
    async with async_session() as session:
        existing = await session.get(ResearchRun, thread_id)
        if existing:
            existing.status = status
            existing.latex_content = latex_content
            existing.review_score = review_score
            existing.review_feedback = review_feedback
            existing.sources = sources or []
            existing.errors = errors or []
        else:
            run = ResearchRun(
                id=thread_id,
                topic=topic,
                status=status,
                latex_content=latex_content,
                review_score=review_score,
                review_feedback=review_feedback,
                sources=sources or [],
                errors=errors or [],
            )
            session.add(run)
        await session.commit()


async def get_history(limit: int = 20) -> list[dict]:
    async with async_session() as session:
        stmt = select(ResearchRun).order_by(desc(ResearchRun.created_at)).limit(limit)
        rows = (await session.execute(stmt)).scalars().all()
        return [
            {
                "id": r.id,
                "topic": r.topic,
                "status": r.status,
                "review_score": r.review_score,
                "created_at": r.created_at.isoformat() if r.created_at else "",
            }
            for r in rows
        ]


async def get_run(thread_id: str) -> dict | None:
    async with async_session() as session:
        r = await session.get(ResearchRun, thread_id)
        if not r:
            return None
        return {
            "id": r.id,
            "topic": r.topic,
            "status": r.status,
            "latex_content": r.latex_content,
            "review_score": r.review_score,
            "review_feedback": r.review_feedback,
            "sources": r.sources if r.sources else [],
            "errors": r.errors if r.errors else [],
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
