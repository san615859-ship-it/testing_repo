import asyncio
import queue
import threading

import streamlit as st
import streamlit.components.v1 as components

import db
from live import run_live
from browser_bridge import BrowserBridge, mic_html, MIC_HEIGHT

db.init_db()
st.set_page_config(page_title="Gemini Voice Agent", page_icon="🎙️", layout="wide")

# ---------- styling ----------
st.markdown(
    """
<style>
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero { margin-bottom: 0.5rem; }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em; }
.hero p  { margin: 0.25rem 0 0; opacity: 0.65; font-size: 1rem; }

.pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px;
        border-radius: 999px; font-size: 0.82rem; font-weight: 700; color: #fff; }
.pill .dot { width: 8px; height: 8px; border-radius: 50%; background: #fff; }
.pill.live .dot { animation: pulse 1.4s infinite; }
@keyframes pulse {
  0%   { box-shadow: 0 0 0 0 rgba(255,255,255,.75); }
  100% { box-shadow: 0 0 0 8px rgba(255,255,255,0); }
}

.step { display: flex; gap: 12px; align-items: flex-start; margin: 0 0 12px; }
.step .num { min-width: 26px; height: 26px; border-radius: 50%; display: flex;
             align-items: center; justify-content: center; font-weight: 700; font-size: .85rem;
             background: rgba(99,102,241,.18); color: #6366f1; }
.step .txt { font-size: .93rem; line-height: 1.4; opacity: .9; padding-top: 2px; }

.empty { text-align: center; opacity: .55; padding: 90px 0; }
.empty .big { font-size: 2.6rem; }

.stButton > button { border-radius: 10px; height: 3rem; font-weight: 600; }
button[data-baseweb="tab"] { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- background voice loop (browser audio only) ----------
def start_agent():
    q = queue.Queue()
    holder = {}

    def worker():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop = asyncio.Event()
        holder["loop"], holder["stop"] = loop, stop
        try:
            loop.run_until_complete(
                run_live(stop, on_event=lambda k, v: q.put((k, v)), bridge=BrowserBridge())
            )
        except Exception as e:
            q.put(("error", str(e)))
        finally:
            q.put(("stopped", None))
            loop.close()

    threading.Thread(target=worker, daemon=True).start()
    st.session_state.q, st.session_state.holder = q, holder
    st.session_state.running = True
    st.session_state.live_log = []


def stop_agent():
    h = st.session_state.get("holder", {})
    if h.get("loop") and h.get("stop"):
        h["loop"].call_soon_threadsafe(h["stop"].set)   # thread-safe stop


st.session_state.setdefault("running", False)
st.session_state.setdefault("live_log", [])

PILLS = {
    "idle":       ("Idle",          "#6b7280"),
    "connecting": ("Connecting…",   "#d97706"),
    "live":       ("Live",          "#16a34a"),
    "error":      ("Error",         "#dc2626"),
}


def current_state() -> str:
    log = st.session_state.live_log
    if st.session_state.running:
        return "live" if any(k == "status" for k, _ in log) else "connecting"
    if log and log[-1][0] == "error":
        return "error"
    return "idle"


def pill(state: str) -> str:
    label, color = PILLS[state]
    return (f'<span class="pill {state}" style="background:{color}">'
            f'<span class="dot"></span>{label}</span>')


# ---------- header ----------
st.markdown(
    '<div class="hero"><h1>🎙️ Gemini Voice Agent</h1>'
    "<p>Talk to your agent in real time using your browser microphone.</p></div>",
    unsafe_allow_html=True,
)
tab_live, tab_history = st.tabs(["🎧 Live", "🗂️ Chat history"])


# ---------- live conversation: a fragment so only this part refreshes ----------
# (a full-page rerun each second would reload the mic component and drop the connection)
@st.fragment(run_every=1 if st.session_state.running else None)
def live_panel():
    stopped = False
    if st.session_state.running:
        q = st.session_state.q
        while not q.empty():
            kind, val = q.get()
            log = st.session_state.live_log
            if kind == "stopped":
                st.session_state.running = False
                stopped = True
            elif kind in ("heard", "said") and log and log[-1][0] == kind:
                log[-1] = (kind, log[-1][1] + val)        # append to the current line
            else:
                log.append((kind, val))

    head_l, head_r = st.columns([3, 1])
    head_l.markdown("##### Conversation")
    head_r.markdown(f'<div style="text-align:right">{pill(current_state())}</div>',
                    unsafe_allow_html=True)

    with st.container(height=520, border=True):
        shown = [(k, v) for k, v in st.session_state.live_log if k != "session"]
        if not shown:
            st.markdown(
                '<div class="empty"><div class="big">💬</div>'
                "<div>Your conversation will appear here.</div></div>",
                unsafe_allow_html=True,
            )
        for kind, val in shown:
            if kind == "status":
                st.caption(f"● {val}")
            elif kind == "heard":
                with st.chat_message("user"):
                    st.write(val)
            elif kind == "said":
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(val)
            elif kind == "tool":
                with st.expander(f"🔧 Tool call · {val['name']}"):
                    st.json(val)
            elif kind == "error":
                st.error(val)

    if stopped:
        st.rerun()      # full rerun so the Start/Stop buttons update


# ---------- Live tab ----------
with tab_live:
    left, right = st.columns([2, 3], gap="large")

    with left:
        st.markdown("##### Controls")
        st.markdown(
            '<div class="step"><div class="num">1</div>'
            '<div class="txt">Click <b>Enable browser mic</b> and allow the permission.</div></div>'
            '<div class="step"><div class="num">2</div>'
            '<div class="txt">Press <b>Start</b> to connect to the agent.</div></div>'
            '<div class="step"><div class="num">3</div>'
            '<div class="txt">Speak naturally. You can interrupt the agent at any time.</div></div>',
            unsafe_allow_html=True,
        )

        components.html(mic_html(), height=MIC_HEIGHT)

        c1, c2 = st.columns(2)
        c1.button("▶  Start", on_click=start_agent, type="primary",
                  disabled=st.session_state.running, use_container_width=True)
        c2.button("⏹  Stop", on_click=stop_agent,
                  disabled=not st.session_state.running, use_container_width=True)

        st.caption("Audio is captured in your browser with echo cancellation. "
                   "Open this app on the same machine that runs Streamlit.")

    with right:
        live_panel()

# ---------- History tab ----------
with tab_history:
    sessions = db.list_sessions()
    if not sessions:
        st.info("No saved chats yet. Start a conversation in the Live tab.")
    else:
        pick = st.selectbox(
            "Session",
            sessions,
            format_func=lambda s: f"#{s['id']} · {s['started_at']:%d %b %Y, %H:%M} · {s['n_messages']} messages",
        )
        sid = pick["id"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Session", f"#{sid}")
        m2.metric("Started", f"{pick['started_at']:%d %b, %H:%M}")
        m3.metric("Messages", pick["n_messages"])

        o1, o2 = st.columns(2)
        include_tools = o1.toggle("Include tool calls in text / download", value=False)
        show_events = o2.toggle("Show events (interruptions, errors)", value=False)

        full_text = db.export_text(sid, include_tools=include_tools)

        a, b, _ = st.columns([1, 1, 3])
        a.download_button("⬇ Download .txt", data=full_text, file_name=f"chat_{sid}.txt",
                          mime="text/plain", use_container_width=True)
        if b.button("🗑 Delete", use_container_width=True, key=f"del_{sid}"):
            db.delete_session(sid)
            st.rerun()

        st.markdown("##### Conversation")
        with st.container(height=520, border=True):
            for row in db.get_session_log(sid, include_events=show_events):
                ts = f"{row['created_at']:%H:%M:%S}"
                if row["kind"] == "message":
                    is_user = row["role"] == "user"
                    with st.chat_message("user" if is_user else "assistant",
                                         avatar=None if is_user else "🤖"):
                        st.write(row["text"])
                        st.caption(ts)
                elif row["kind"] == "tool":
                    with st.expander(f"🔧 {row['name']} · {ts}"):
                        st.json({"args": row["args"], "result": row["result"],
                                 "duration_ms": row["duration_ms"], "call_id": row["call_id"]})
                elif row["kind"] == "event":
                    st.caption(f"⚙ {ts} · {row['event']} {row['detail'] or ''}")

        with st.expander("📋 Full transcript (copy)"):
            st.code(full_text, language=None)   # st.code has a built-in copy button