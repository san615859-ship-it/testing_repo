import json
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    create_engine, ForeignKey, String, Text, DateTime, Integer, select, func, delete,
)
from sqlalchemy.orm import (
    DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker,
)

DB_URL = "sqlite:///chats.db"

# check_same_thread=False: the voice loop (background thread) and Streamlit both use the DB
engine = create_engine(DB_URL, connect_args={"check_same_thread": False}, future=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class ChatSession(Base):
    __tablename__ = "sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    messages: Mapped[list["Message"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    tool_calls: Mapped[list["ToolCall"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    events: Mapped[list["Event"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), index=True)
    role: Mapped[str] = mapped_column(String(20))            # 'user' | 'assistant'
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    session: Mapped[ChatSession] = relationship(back_populates="messages")


class ToolCall(Base):
    __tablename__ = "tool_calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), index=True)
    call_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # Gemini's fc.id
    name: Mapped[str] = mapped_column(String(100))
    args: Mapped[Optional[str]] = mapped_column(Text, nullable=True)            # JSON
    result: Mapped[Optional[str]] = mapped_column(Text, nullable=True)          # JSON
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    session: Mapped[ChatSession] = relationship(back_populates="tool_calls")


class Event(Base):
    """Everything else worth keeping: interruptions, errors, start/stop, raw notes."""
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), index=True)
    kind: Mapped[str] = mapped_column(String(50))
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    session: Mapped[ChatSession] = relationship(back_populates="events")


def init_db():
    Base.metadata.create_all(engine)


# ---------- writing ----------
def start_session(model: str | None = None) -> int:
    with SessionLocal() as s:
        cs = ChatSession(model=model)
        s.add(cs)
        s.commit()
        return cs.id


def end_session(session_id: int):
    with SessionLocal() as s:
        cs = s.get(ChatSession, session_id)
        if cs:
            cs.ended_at = datetime.now()
            s.commit()


def add_message(session_id: int, role: str, text: str, created_at: datetime | None = None):
    text = (text or "").strip()
    if not text:
        return
    with SessionLocal() as s:
        s.add(Message(session_id=session_id, role=role, text=text,
                      created_at=created_at or datetime.now()))
        s.commit()


def add_tool_call(session_id: int, name: str, args: dict, result: dict,
                  call_id: str | None = None, duration_ms: int | None = None,
                  created_at: datetime | None = None):
    with SessionLocal() as s:
        s.add(ToolCall(
            session_id=session_id, name=name, call_id=call_id,
            args=json.dumps(args, default=str, ensure_ascii=False),
            result=json.dumps(result, default=str, ensure_ascii=False),
            duration_ms=duration_ms, created_at=created_at or datetime.now(),
        ))
        s.commit()


def add_event(session_id: int, kind: str, detail: str | None = None):
    with SessionLocal() as s:
        s.add(Event(session_id=session_id, kind=kind, detail=detail))
        s.commit()


def delete_session(session_id: int):
    with SessionLocal() as s:
        cs = s.get(ChatSession, session_id)
        if cs:
            s.delete(cs)
            s.commit()


# ---------- reading ----------
def list_sessions() -> list[dict]:
    with SessionLocal() as s:
        n_msgs = (select(func.count(Message.id))
                  .where(Message.session_id == ChatSession.id).scalar_subquery())
        rows = s.execute(
            select(ChatSession, n_msgs.label("n_messages")).order_by(ChatSession.id.desc())
        ).all()
        return [
            {"id": cs.id, "started_at": cs.started_at, "ended_at": cs.ended_at,
             "model": cs.model, "n_messages": n}
            for cs, n in rows
        ]


def get_session_log(session_id: int, include_events: bool = False) -> list[dict]:
    """Messages, tool calls (and optionally events) merged in time order."""
    with SessionLocal() as s:
        log = []
        for m in s.scalars(select(Message).where(Message.session_id == session_id)):
            log.append({"kind": "message", "id": m.id, "role": m.role,
                        "text": m.text, "created_at": m.created_at})
        for t in s.scalars(select(ToolCall).where(ToolCall.session_id == session_id)):
            log.append({"kind": "tool", "id": t.id, "name": t.name, "call_id": t.call_id,
                        "args": json.loads(t.args or "{}"), "result": json.loads(t.result or "{}"),
                        "duration_ms": t.duration_ms, "created_at": t.created_at})
        if include_events:
            for e in s.scalars(select(Event).where(Event.session_id == session_id)):
                log.append({"kind": "event", "id": e.id, "event": e.kind,
                            "detail": e.detail, "created_at": e.created_at})
    return sorted(log, key=lambda r: (r["created_at"], r["kind"], r["id"]))


def export_text(session_id: int, include_tools: bool = False) -> str:
    """Plain-text transcript. Default is just USER / AI lines."""
    with SessionLocal() as s:
        cs = s.get(ChatSession, session_id)
        if not cs:
            return ""
        header = f"Chat #{cs.id}  |  started {cs.started_at:%Y-%m-%d %H:%M:%S}"
        if cs.ended_at:
            header += f"  |  ended {cs.ended_at:%H:%M:%S}"
    lines = [header, "=" * len(header), ""]
    for r in get_session_log(session_id):
        ts = f"{r['created_at']:%H:%M:%S}"
        if r["kind"] == "message":
            who = "USER" if r["role"] == "user" else "AI"
            lines.append(f"[{ts}] {who}: {r['text']}")
            lines.append("")
        elif r["kind"] == "tool" and include_tools:
            lines.append(f"[{ts}] TOOL CALL: {r['name']}({json.dumps(r['args'], ensure_ascii=False)})")
            lines.append(f"[{ts}] TOOL RESULT: {json.dumps(r['result'], ensure_ascii=False)}")
            lines.append("")
    return "\n".join(lines)