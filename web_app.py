"""FastAPI web layer for the Deep Research Agent.

Serves the single-page frontend and streams live research progress to the
browser over Server-Sent Events (SSE). Long research runs execute in a
background thread so the streaming HTTP response stays alive throughout.
"""

import asyncio
import json
import os
import queue
import threading

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from deep_research_agent import initiate_deep_research, set_progress_hook

# Let .env win over any stale keys exported in the shell environment. The agent
# reads GEMINI_API_KEY / GEMINI_API_KEY1 / GEMINI_API_KEY2 ... and rotates
# between them automatically when a key hits its quota.
load_dotenv(override=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(title="Deep Research Agent")


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/research")
async def research(request: Request, question: str, depth: int = 2, breadth: int = 3):
    """Run a research job and stream progress + final report as SSE."""
    depth = max(0, min(depth, 3))
    breadth = max(1, min(breadth, 5))
    events: "queue.Queue" = queue.Queue()

    def worker():
        set_progress_hook(lambda message, kind: events.put({"type": kind, "message": message}))
        try:
            report = initiate_deep_research(question, depth=depth, breadth=breadth)
            events.put({"type": "report", "message": report})
        except Exception as exc:  # surface failures to the UI
            import traceback
            traceback.print_exc()
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    async def event_stream():
        loop = asyncio.get_event_loop()
        yield _sse({"type": "start", "message": f"Starting research: {question}"})
        while True:
            if await request.is_disconnected():
                break
            try:
                # Block up to 10s; on timeout send a heartbeat so proxies (Render,
                # Cloudflare, ...) don't close the connection during long model calls.
                item = await loop.run_in_executor(None, events.get, True, 10)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is None:
                yield _sse({"type": "end", "message": "done"})
                break
            yield _sse(item)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("web_app:app", host="0.0.0.0", port=port)
