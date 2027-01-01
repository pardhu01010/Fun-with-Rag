from __future__ import annotations

import os
import uuid
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="FUN-RAG Document Chatbot",
    page_icon="💬",
    layout="wide",
)


def api_get(path: str, timeout: float = 15.0) -> Any:
    resp = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, json_data: dict | None = None, files=None, params=None, timeout: float = 180.0) -> Any:
    resp = requests.post(
        f"{API_BASE_URL}{path}",
        json=json_data,
        files=files,
        params=params,
        timeout=timeout,
    )
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(detail)
    return resp.json()


def api_delete(path: str, timeout: float = 30.0) -> Any:
    resp = requests.delete(f"{API_BASE_URL}{path}", timeout=timeout)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(detail)
    return resp.json()


def load_session_messages(session_id: str) -> list[dict]:
    try:
        data = api_get(f"/history/{session_id}")
        return data.get("messages", [])
    except Exception:
        return []


def init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_sources" not in st.session_state:
        st.session_state.selected_sources = []


init_state()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("FUN-RAG Controls")

    api_ok = False
    try:
        health = api_get("/health", timeout=5.0)
        api_ok = True
        st.success(
            f"API Connected | {health['vector_store'].upper()} "
            f"({health['document_count']} docs, {health['chunk_count']} chunks)"
        )
        if not health.get("groq_configured"):
            st.warning("`GROQ_API_KEY` is missing on the server.")
    except Exception as exc:
        st.error(f"API unreachable at `{API_BASE_URL}`\n\nStart it with:\n`uvicorn main:app --reload`")
        st.caption(str(exc))

    st.divider()
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Upload & Index", disabled=not (api_ok and uploaded_files), use_container_width=True):
        for uploaded in uploaded_files:
            with st.spinner(f"Indexing {uploaded.name}..."):
                try:
                    mime = uploaded.type or (
                        "application/pdf" if uploaded.name.lower().endswith(".pdf") else "text/plain"
                    )
                    res = api_post(
                        "/upload",
                        files={"file": (uploaded.name, uploaded.getvalue(), mime)},
                        params={"replace": True},
                    )
                    st.success(res["message"])
                except Exception as exc:
                    st.error(f"{uploaded.name}: {exc}")
        st.rerun()

    st.divider()
    st.subheader("Indexed Documents")
    documents: list[dict] = []
    if api_ok:
        try:
            documents = api_get("/documents")
        except Exception as exc:
            st.warning(f"Could not fetch documents: {exc}")

    selected_docs: list[str] = []
    if not documents:
        st.caption("No documents indexed yet.")
    else:
        for doc in documents:
            sid = doc["source_id"]
            col_check, col_del = st.columns([4, 1])
            with col_check:
                checked = st.checkbox(
                    f"{sid} ({doc['chunk_count']} chunks)",
                    value=False,
                    key=f"filter_{sid}",
                )
                if checked:
                    selected_docs.append(sid)
            with col_del:
                if st.button("🗑️", key=f"del_{sid}", help=f"Delete {sid}"):
                    try:
                        api_delete(f"/documents/{sid}")
                        st.toast(f"Deleted {sid}")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    st.caption(
        "Tip: Leave all checkboxes unchecked to search across all indexed documents."
    )

    st.divider()
    st.subheader("Retrieval Settings")
    top_k = st.slider("Top-K chunks to retrieve", min_value=1, max_value=20, value=5)

    st.divider()
    st.subheader("Chat History")
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    if api_ok:
        try:
            sessions = api_get("/sessions")
        except Exception:
            sessions = []

        for sess in sessions[:15]:
            sid = sess["session_id"]
            label = f"{'▸ ' if sid == st.session_state.session_id else ''}{sess['title']}"
            col_open, col_rm = st.columns([4, 1])
            with col_open:
                if st.button(label, key=f"sess_{sid}", use_container_width=True):
                    st.session_state.session_id = sid
                    st.session_state.messages = load_session_messages(sid)
                    st.rerun()
            with col_rm:
                if st.button("×", key=f"rm_sess_{sid}", help="Delete conversation"):
                    try:
                        api_delete(f"/history/{sid}")
                        if sid == st.session_state.session_id:
                            st.session_state.session_id = str(uuid.uuid4())
                            st.session_state.messages = []
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

# ---------- Main Chat Pane ----------
st.title("💬 Document RAG Chatbot")
st.caption(
    "Upload PDF or TXT documents in the sidebar and ask follow-up questions with persistent memory."
)

if selected_docs:
    st.info(f"Filtering answers to: {', '.join(selected_docs)}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("standalone_query") and msg["standalone_query"] != msg.get("raw_question"):
            st.caption(f"🔎 Searched as: *{msg['standalone_query']}*")
        contexts = msg.get("contexts") or []
        sources = msg.get("sources") or []
        if contexts:
            with st.expander(f"Sources ({len(contexts)} chunks from {', '.join(sources)})"):
                for i, ctx in enumerate(contexts, start=1):
                    page_str = f", page {ctx['page']}" if ctx.get("page") is not None else ""
                    st.markdown(
                        f"**{i}. {ctx['source']}{page_str}** — similarity `{ctx['score']:.2f}`"
                    )
                    st.write(ctx["text"])
        elif sources:
            st.caption("Sources: " + ", ".join(sources))

prompt = st.chat_input("Ask a question about your uploaded documents...")
if prompt:
    if not api_ok:
        st.error("FastAPI backend is not running. Start it with `uvicorn main:app --reload`.")
        st.stop()

    user_entry = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_entry)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                payload = {
                    "question": prompt,
                    "session_id": st.session_state.session_id,
                    "top_k": top_k,
                    "source_ids": selected_docs or None,
                }
                result = api_post("/chat", json_data=payload)
            except Exception as exc:
                st.error(f"Error: {exc}")
                st.session_state.messages.pop()
                st.stop()

        answer = result.get("answer", "")
        sources = result.get("sources", [])
        contexts = result.get("contexts", [])
        standalone_query = result.get("standalone_query", prompt)
        st.session_state.session_id = result.get("session_id", st.session_state.session_id)

        st.markdown(answer)
        if standalone_query and standalone_query != prompt:
            st.caption(f"🔎 Searched as: *{standalone_query}*")
        if contexts:
            with st.expander(f"Sources ({len(contexts)} chunks from {', '.join(sources)})"):
                for i, ctx in enumerate(contexts, start=1):
                    page_str = f", page {ctx['page']}" if ctx.get("page") is not None else ""
                    st.markdown(
                        f"**{i}. {ctx['source']}{page_str}** — similarity `{ctx['score']:.2f}`"
                    )
                    st.write(ctx["text"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "contexts": contexts,
                "standalone_query": standalone_query,
                "raw_question": prompt,
            }
        )
