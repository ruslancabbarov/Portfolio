import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import rag

app = FastAPI(title="Ruslan Portfolio RAG API")

origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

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


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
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
def chat(req: ChatRequest):
    history = [t.model_dump() for t in req.history]
    answer, sources = "", []
    for ev in rag.chat_events(req.message.strip(), history):
        if "t" in ev:
            answer += ev["t"]
        if ev.get("done"):
            sources = ev.get("sources", [])
    return {"answer": answer, "sources": sources}


# Diaqnostika: yalnız Render-də DEBUG_TOKEN təyin etsən və ?token=... göndərsən işləyir
@app.get("/debug")
def debug(token: str = ""):
    expected = os.getenv("DEBUG_TOKEN")
    if not expected or token != expected:
        raise HTTPException(status_code=404)
    docs, _, _ = rag.current_index()
    return {
        "provider": rag.PROVIDER,
        "model_in_use": rag.MODEL,
        "candidates": rag.CANDIDATES,
        "dead_models": sorted(rag.DEAD),
        "discovery": rag.DISCOVERY,
        "documents_total": len(docs),
        "github_documents": len(rag._gh["docs"]),
        "last_error": rag.LAST_ERROR,
    }