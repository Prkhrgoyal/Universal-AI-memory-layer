import json
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session as DbSession
from sse_starlette.sse import EventSourceResponse

from app.database import SessionLocal, get_db, init_db
from app.llm_router import LLMRouter
from app.models import Message, Session, Setting, utc_now
from app.schemas import (
    ChatMessage,
    ChatRequest,
    MessageRead,
    SessionCreate,
    SessionEndRequest,
    SessionRead,
    SessionSummary,
    SettingsPayload,
)
from app.vector_store import EmbeddingProvider, vector_store


app = FastAPI(title="Universal AI Memory Layer")
router = LLMRouter()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/settings", response_model=SettingsPayload)
def read_settings(db: DbSession = Depends(get_db)) -> SettingsPayload:
    rows = db.query(Setting).all()
    values = {row.key: row.value for row in rows}
    return SettingsPayload(**values)


@app.put("/api/settings", response_model=SettingsPayload)
def write_settings(
    payload: SettingsPayload,
    db: DbSession = Depends(get_db),
) -> SettingsPayload:
    for key, value in payload.model_dump().items():
        row = db.get(Setting, key)
        if row is None:
            row = Setting(key=key, value=value)
            db.add(row)
        else:
            row.value = value
            row.updated_at = utc_now()
    db.commit()
    return payload


@app.get("/api/sessions", response_model=list[SessionRead])
def list_sessions(db: DbSession = Depends(get_db)) -> list[Session]:
    return db.query(Session).order_by(Session.updated_at.desc()).all()


@app.post("/api/sessions", response_model=SessionRead)
def create_session(
    payload: SessionCreate,
    db: DbSession = Depends(get_db),
) -> Session:
    session = Session(title=payload.title or "New chat")
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@app.get("/api/sessions/{session_id}/messages", response_model=list[MessageRead])
def list_messages(session_id: str, db: DbSession = Depends(get_db)) -> list[Message]:
    session = db.get(Session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session.messages


@app.post("/api/sessions/{session_id}/end", status_code=202)
async def end_session(
    session_id: str,
    payload: SessionEndRequest,
    background_tasks: BackgroundTasks,
    db: DbSession = Depends(get_db),
) -> dict[str, str]:
    """Queue a summary when the user leaves a chat; the HTTP response is immediate."""
    session = db.get(Session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if len(session.messages) < 2:
        return {"status": "skipped"}

    background_tasks.add_task(_summarize_session, session_id, payload.model, payload.api_key)
    return {"status": "queued"}


@app.post("/api/chat")
async def chat(payload: ChatRequest, db: DbSession = Depends(get_db)) -> EventSourceResponse:
    session = _get_or_create_session(db, payload)
    user_message = payload.messages[-1]
    if user_message.role != "user":
        raise HTTPException(status_code=400, detail="Last message must be from the user.")

    db.add(
        Message(
            session_id=session.id,
            role="user",
            model=payload.model,
            content=user_message.content,
        )
    )
    session.updated_at = utc_now()
    if session.title == "New chat":
        session.title = user_message.content.strip()[:80] or "New chat"
    db.commit()

    request_messages = await _with_retrieved_context(payload, db)

    async def event_generator():
        assistant_parts: list[str] = []
        yield _sse("session", {"session_id": session.id, "title": session.title})
        try:
            async for token in router.stream(payload.model, payload.api_key, request_messages):
                assistant_parts.append(token)
                yield _sse("token", {"content": token})

            content = "".join(assistant_parts)
            db.add(
                Message(
                    session_id=session.id,
                    role="assistant",
                    model=payload.model,
                    content=content,
                )
            )
            session.updated_at = utc_now()
            db.commit()
            yield _sse("done", {"session_id": session.id})
        except Exception as exc:
            db.rollback()
            if router.is_authentication_error(exc):
                # This remains a valid SSE response, so the client can recover
                # without treating a bad BYOK key as a network failure.
                yield _sse(
                    "error",
                    {
                        "code": "AUTH_ERROR",
                        "message": "[AUTH_ERROR] The provided API key is invalid. Check your settings and try again.",
                    },
                )
                return
            yield _sse("error", {"message": str(exc)})

    return EventSourceResponse(event_generator())


def _get_or_create_session(db: DbSession, payload: ChatRequest) -> Session:
    if payload.session_id:
        session = db.get(Session, payload.session_id)
        if session:
            return session

    session = Session()
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


async def _summarize_session(session_id: str, active_model: str, api_key: str) -> None:
    """Generate and persist a valid structured local memory without blocking chat."""
    db = SessionLocal()
    try:
        session = db.get(Session, session_id)
        if session is None:
            return
        messages = list(session.messages)
        if not messages:
            return

        try:
            prompt = (
                "Summarize this conversation as JSON only. Use exactly this schema: "
                '{"topics": ["..."], "concepts": ["..."], "gaps": ["..."]}. '
                "topics are broad discussion areas; concepts are concrete facts, decisions, "
                "or entities; gaps are unresolved questions. Use empty arrays when needed.\n\n"
                + "\n".join(f"{message.role}: {message.content}" for message in messages)
            )
            parts: list[str] = []
            async for token in router.stream(
                router.summary_model_for(active_model), api_key, [ChatMessage(role="user", content=prompt)]
            ):
                parts.append(token)
            session.summary = _parse_summary("".join(parts)).model_dump_json()
            session.updated_at = utc_now()
            db.commit()
        except Exception:
            # A malformed or unavailable summarizer is independent of local
            # semantic search; retain the completed session and still index it.
            db.rollback()

        try:
            await _index_session(session, active_model, api_key, db)
        except Exception:
            pass
    except Exception:
        # Summaries enrich local history, but a provider outage must never make a
        # completed chat unusable. The user can still replay every message.
        db.rollback()
    finally:
        db.close()


def _parse_summary(raw: str) -> SessionSummary:
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Summary model did not return JSON")
    return SessionSummary.model_validate(json.loads(cleaned[start : end + 1]))


async def _index_session(session: Session, active_model: str, api_key: str, db: DbSession) -> None:
    """Chunk a completed local session and upsert it into persistent Chroma."""
    credentials = _embedding_credentials(active_model, api_key, db)
    if credentials is None:
        return
    provider, embedding_key = credentials
    text = "\n\n".join(f"{message.role}: {message.content}" for message in session.messages)
    if not text.strip():
        return
    topic = ""
    if session.summary:
        try:
            topic = ", ".join(SessionSummary.model_validate_json(session.summary).topics[:3])
        except (ValueError, json.JSONDecodeError):
            pass
    await vector_store.upsert_session(
        session_id=session.id,
        text=text,
        model=active_model,
        topic=topic,
        timestamp=session.updated_at.isoformat(),
        provider=provider,
        api_key=embedding_key,
    )


async def _with_retrieved_context(payload: ChatRequest, db: DbSession) -> list[ChatMessage]:
    """Enrich the LLM request with relevant local memory, never block chat on failure."""
    credentials = _embedding_credentials(payload.model, payload.api_key, db)
    if credentials is None or not payload.messages:
        return payload.messages
    try:
        provider, embedding_key = credentials
        matches = await vector_store.search(payload.messages[-1].content, provider, embedding_key)
    except Exception:
        return payload.messages
    if not matches:
        return payload.messages
    excerpts = "\n\n".join(
        f"[Past session: {metadata.get('session_id', 'unknown')}; topic: {metadata.get('topic', '')}]\n{text}"
        for text, metadata in matches
    )
    context_message = ChatMessage(
        role="system",
        content=(
            "Relevant background from the user's past local conversations follows. "
            "Use it only when it helps answer the current request; do not claim it was said in this chat.\n\n"
            + excerpts
        ),
    )
    return [context_message, *payload.messages]


def _embedding_credentials(
    active_model: str,
    active_key: str,
    db: DbSession,
) -> tuple[EmbeddingProvider, str] | None:
    """Choose a BYOK embedding API compatible with the active provider when possible."""
    active_provider = router.provider_for(active_model)
    if active_provider in {"openai", "gemini"} and active_key.strip():
        return active_provider, active_key.strip()

    # Anthropic, Groq and Ollama have no cloud embedding endpoint configured in
    # this app. Reuse an explicitly saved OpenAI or Gemini BYOK key if present.
    values = {setting.key: setting.value.strip() for setting in db.query(Setting).all()}
    if values.get("openai_api_key"):
        return "openai", values["openai_api_key"]
    if values.get("gemini_api_key"):
        return "gemini", values["gemini_api_key"]
    return None


def _sse(event: str, data: dict[str, str]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data)}


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str):
        index_file = FRONTEND_DIST / "index.html"
        requested = FRONTEND_DIST / full_path
        if full_path and requested.is_file():
            return FileResponse(requested)
        return FileResponse(index_file)
