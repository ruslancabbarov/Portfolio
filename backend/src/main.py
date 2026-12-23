"""FastAPI application for the portfolio API."""

import json
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Ruslan Portfolio RAG API")

origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]

origins.extend([
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://127.0.0.1:8000",
    "http://localhost:8000"
])

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=600)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=300)
    history: list[Turn] = Field(default_factory=list, max_length=8)


def get_rag_service(request: Request):
    import rag

    env = request.scope.get("env")
    if env is None:
        return rag

    openai_api_key = getattr(env, "OPENAI_API_KEY", None)
    supabase_url = getattr(env, "SUPABASE_URL", None)
    supabase_key = getattr(env, "SUPABASE_SECRET_KEY", None)
    if not openai_api_key or not supabase_url or not supabase_key:
        raise HTTPException(
            status_code=503,
            detail="Required OpenAI or Supabase bindings are missing.",
        )

    from supabase_db import configure_worker_bindings

    rag.configure_worker_client(str(openai_api_key))
    configure_worker_bindings(str(supabase_url), str(supabase_key))
    return rag


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    rag = get_rag_service(request)
    history = [t.model_dump() for t in req.history]

    def gen():
        for ev in rag.chat_events(req.message.strip(), history):
            yield json.dumps(ev, ensure_ascii=False) + "\n"

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    rag = get_rag_service(request)
    history = [t.model_dump() for t in req.history]
    answer, sources = "", []
    for ev in rag.chat_events(req.message.strip(), history):
        if "t" in ev:
            answer += ev["t"]
        if ev.get("done"):
            sources = ev.get("sources", [])
    return {"answer": answer, "sources": sources}

# Diaqnostika: yalnız Render-də DEBUG_TOKEN təyin edilsə işləyir
@app.get("/debug")
def debug(request: Request, token: str = ""):
    env = request.scope.get("env")
    expected = getattr(env, "DEBUG_TOKEN", None) or os.getenv("DEBUG_TOKEN")
    if not expected or token != expected:
        raise HTTPException(status_code=404)

    import rag

    return {
        "status": "ok",
        "provider": rag.PROVIDER,
        "model_in_use": rag.MODEL,
        "embedding_model": rag.EMBEDDING_MODEL,
        "embedding_dimensions": rag.EMBEDDING_DIMENSIONS,
        "last_error": rag.LAST_ERROR,
    }
