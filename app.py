import streamlit as st
from dotenv import load_dotenv
import os
import json
import uuid
from datetime import datetime, timezone, timedelta
from html import escape
from tavily_api import synthesize_from_top_n, generate_chat_title

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

load_dotenv()
from tavily_api import synthesize_from_top_n

st.set_page_config(page_title="NovaQ — Chat", layout="wide")
SESSIONS_PATH = os.getenv("CHAT_SESSIONS_PATH", "chat_sessions.json")
IST_ZONE = "Asia/Kolkata"

def utcnow_iso():
    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()

def _to_ist(dt_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(dt_iso.replace("Z", "+00:00"))
    except Exception:
        try:
            dt = datetime.fromisoformat(dt_iso).replace(tzinfo=timezone.utc)
        except Exception:
            return dt_iso
    if ZoneInfo is not None:
        ist = dt.astimezone(ZoneInfo(IST_ZONE))
    else:
        ist = dt.astimezone(timezone(timedelta(hours=5, minutes=30)))
    return ist.strftime("%Y-%m-%d %H:%M:%S (IST)")

def load_sessions() -> list:
    if not os.path.exists(SESSIONS_PATH):
        return []
    try:
        with open(SESSIONS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        return []
    return []

def save_sessions(sessions: list) -> None:
    try:
        with open(SESSIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        st.error(f"Failed to save sessions: {e}")


def new_session() -> dict:
    return {
        "id": uuid.uuid4().hex,
        "title": "New chat",
        "created_at": utcnow_iso(),
        "messages": [],
    }

# ---------- Session State ----------
if "sessions" not in st.session_state:
    st.session_state.sessions = load_sessions()

if not st.session_state.sessions:
    s0 = new_session()
    s0["messages"].append({
        "role": "assistant",
        "text": "Welcome — ask me anything. The chat title becomes your first question.",
        "timestamp": utcnow_iso(),
        "synthesized_via": "system"
    })
    st.session_state.sessions = [s0]
    save_sessions(st.session_state.sessions)

if "selected_session_id" not in st.session_state:
    st.session_state.selected_session_id = st.session_state.sessions[-1]["id"]

def get_session_by_id(sid: str):
    for s in st.session_state.sessions:
        if s["id"] == sid:
            return s
    return None

# ---------- Sidebar ----------
st.sidebar.title("Chats")

options = []
label_map = {}
for s in st.session_state.sessions:
    display_title = s.get("title") or "New chat"
    label_map[s["id"]] = display_title
    options.append(s["id"])
options = list(reversed(options))

if st.session_state.selected_session_id not in options:
    st.session_state.selected_session_id = options[0] if options else None

try:
    default_index = options.index(st.session_state.selected_session_id) if st.session_state.selected_session_id in options else 0
except Exception:
    default_index = 0

selected_id = st.sidebar.selectbox(
    "Select chat",
    options,
    index=default_index,
    format_func=lambda sid: label_map.get(sid, sid),
)
if selected_id and selected_id != st.session_state.selected_session_id:
    st.session_state.selected_session_id = selected_id

if st.sidebar.button("➕ New chat"):
    s = new_session()
    st.session_state.sessions.append(s)
    st.session_state.selected_session_id = s["id"]
    save_sessions(st.session_state.sessions)
    st.rerun()

sel = get_session_by_id(st.session_state.selected_session_id)
if sel and st.sidebar.button("🗑️ Delete chat"):
    if len(st.session_state.sessions) <= 1:
        st.sidebar.warning("Cannot delete the last chat.")
    else:
        st.session_state.sessions = [s for s in st.session_state.sessions if s["id"] != sel["id"]]
        if st.session_state.sessions:
            st.session_state.selected_session_id = st.session_state.sessions[-1]["id"]
        save_sessions(st.session_state.sessions)
        st.rerun()

# ---------- Main ----------
st.title("NovaQ — AI Powered Search & Chat")

current_session = get_session_by_id(st.session_state.selected_session_id)
if current_session is None:
    s = new_session()
    st.session_state.sessions = [s]
    st.session_state.selected_session_id = s["id"]
    current_session = s
    save_sessions(st.session_state.sessions)

st.subheader(current_session.get("title") or "New chat")

conv = st.container()
with conv:
    msgs = current_session.get("messages", [])
    if not msgs:
        st.info("No messages yet. Start by typing your question below.")
    else:
        for msg in msgs:
            role = msg.get("role")
            text = msg.get("text", "")
            ts_iso = msg.get("timestamp", "")
            ts_display = _to_ist(ts_iso) if ts_iso else ""

            if role == "user":
                safe = escape(text).replace("\n", "<br/>")
                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:flex-end; margin: 8px 0;">
                      <div style="background:#e6f7ff; padding:10px 14px; border-radius:12px; max-width:80%;">
                        <div style="font-size:0.95rem;">{safe}</div>
                        <div style="font-size:0.75rem; color:#666; text-align:right; margin-top:6px;">{ts_display}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                # Assistant (may contain numbered bullets across lines)
                safe = escape(text).replace("\n", "<br/>")
                synth_via = msg.get("synthesized_via", "")
                badge = ""
                if synth_via == "local_llama":
                    badge = '<span style="font-size:0.75rem; color:#0b6efd; margin-left:8px;">(Generated by Llama)</span>'
                elif synth_via.startswith("paraphrase"):
                    badge = '<span style="font-size:0.75rem; color:#0b6efd; margin-left:8px;">(Paraphrased by Llama)</span>'
                elif synth_via.startswith("fallback"):
                    badge = '<span style="font-size:0.75rem; color:#999; margin-left:8px;">(Fallback)</span>'

                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:flex-start; margin: 8px 0;">
                      <div style="background:#f5f5f5; padding:10px 14px; border-radius:12px; max-width:80%;">
                        <div style="font-size:0.95rem;">{safe}</div>
                        <div style="font-size:0.75rem; color:#666; margin-top:6px;">{ts_display} {badge}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

st.markdown("---")

if "user_input" not in st.session_state:
    st.session_state["user_input"] = ""

def _set_title_if_first_question(session: dict, user_text: str):
    cur_title = session.get("title") or ""
    is_placeholder = (
        cur_title in ("New chat", "Welcome", "") or
        not session.get("messages") or
        (len(session.get("messages", [])) == 1 and session["messages"][0].get("synthesized_via") == "system")
    )
    if is_placeholder:
        session["title"] = generate_chat_title(user_text)

def send_message():
    user_text = st.session_state.get("user_input", "").strip()
    if not user_text:
        return

    current = get_session_by_id(st.session_state.selected_session_id)
    if not current:
        return

    user_msg = {"role": "user", "text": user_text, "timestamp": utcnow_iso()}
    current["messages"].append(user_msg)

    _set_title_if_first_question(current, user_text)
    save_sessions(st.session_state.sessions)

    try:
        with st.spinner("Thinking..."):
            out = synthesize_from_top_n(user_text, prefer_local_llama=True)
            assistant_text = out.get("summary", "")
            synthesized_via = out.get("history_entry", {}).get("synthesized_via") if out.get("history_entry") else None
    except Exception as e:
        assistant_text = f"Error producing reply: {e}"
        synthesized_via = "fallback"

    assistant_msg = {"role": "assistant", "text": assistant_text, "timestamp": utcnow_iso(), "synthesized_via": synthesized_via}
    current["messages"].append(assistant_msg)
    save_sessions(st.session_state.sessions)

    # Clear input
    st.session_state["user_input"] = ""

st.text_area("Your message", key="user_input", height=120)
st.button("Send", on_click=send_message)


