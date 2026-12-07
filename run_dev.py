"""Windows-safe development server for the FastAPI app.

psycopg's async connection pool cannot run on Windows' default
ProactorEventLoop, so LangGraph silently falls back to in-memory checkpoints
when the app is started with the stock ``uvicorn`` command.

Run this module instead on Windows:

    python run_dev.py --port 8000
"""

import argparse
import asyncio
import sys

import uvicorn

from app.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the research API in development.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    config = uvicorn.Config(
        "app.main:app",
        host=args.host,
        port=args.port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)

    if sys.platform == "win32":
        # SelectorEventLoop is required by psycopg; the Proactor loop refuses
        # async connections. This is the Windows dev equivalent of uvicorn.run.
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        server.run()


if __name__ == "__main__":
    main()
