"""Start with python -m streamlit run kbai/app/gui.py (from the repository root)."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st

from kbai.app.runtime import create_application, create_benchmark_application
from kbai.contracts import default_settings
from kbai.evaluation import ComparisonEvaluator, summarize
from kbai.evaluation.benchmark import prepare_benchmark


PAGES = {
    "Chat": None,
    "Knowledge Base": "Upload, index, and manage the documents Serchny can search.",
    "Sources": "Inspect the passages cited in your latest answer.",
    "Agent Activity": "Follow each agent call and see how long it took.",
    "Retrieval Settings": "Choose how Serchny searches and splits documents.",
    "Evaluation": "Compare results across the three retrieval workflows.",
}
CHUNK_REFERENCE = re.compile(r"\[[0-9a-f]{64}:(?:None|[0-9]+):[0-9]+\]")


def display_citations(text):
    """Shorten Member 4 chunk markers for display, in first-citation order."""
    numbers = dict.fromkeys(CHUNK_REFERENCE.findall(text))
    labels = {marker: f"[{number}]" for number, marker in enumerate(numbers, start=1)}
    return CHUNK_REFERENCE.sub(lambda match: labels[match[0]], text)


def open_library():
    st.session_state.navigation = "Knowledge Base"


def upload_documents(app, settings, location):
    uploads = st.file_uploader("Upload documents", type=["txt", "pdf"], accept_multiple_files=True,
                               key=f"upload_{location}", label_visibility="collapsed")
    if st.button("Index files", type="primary", disabled=not uploads, key=f"index_{location}"):
        with st.spinner("Indexing documents…"):
            indexed = 0
            for upload in uploads:
                try:
                    app.index.ingest(upload.name, upload.getvalue(), settings)
                    indexed += 1
                except Exception as error:
                    st.error(f"{upload.name}: {error}")
            if indexed:
                st.success(f"{indexed} {'file' if indexed == 1 else 'files'} ready to search.")


def knowledge(app, settings):
    upload_documents(app, settings, "library")
    docs = app.index.documents()
    total, indexed = st.columns(2)
    total.metric("Documents", len(docs), border=True)
    indexed.metric("Indexed passages", sum(d["chunk_count"] for d in docs), border=True)
    if docs:
        st.dataframe(docs, hide_index=True, column_order=["source_name", "chunk_count", "status"],
                     column_config={"source_name": "Document", "chunk_count": "Passages",
                                    "status": "Status"})
        names = {d["doc_id"]: f"{d['source_name']} · {d['doc_id'][:8]}" for d in docs}
        selected = st.selectbox("Document", list(names), format_func=names.get)
        if st.button("Remove selected document"):
            app.index.remove(selected)
            st.rerun()
    if st.button("Rebuild index", disabled=not docs):
        with st.spinner("Rebuilding…"):
            app.index.rebuild(settings)
        st.success("Index rebuilt.")


def conversation_panel(app, settings):
    state = st.session_state
    with st.container(key="serchny_chat_toolbar"):
        heading, new_session, clear_history = st.columns([3, 2, 2], vertical_alignment="center")
        heading.subheader("Conversation")
        if new_session.button("New session"):
            state.session_id = uuid4().hex
            state.reply = None
        if clear_history.button("Clear history"):
            app.memory.clear(state.session_id)
            state.reply = None
    history = app.memory.history(state.session_id)
    if history:
        with st.container(height=340, key="serchny_transcript"):
            for index, turn in enumerate(history):
                text = display_citations(turn["text"]) if turn["role"] == "assistant" else turn["text"]
                with st.container(key=f"turn_{turn['role']}_{index}"):
                    st.chat_message(turn["role"]).text(text)
    else:
        st.html("""
            <div class="serchny-welcome">
                <strong>What would you like to find?</strong>
                <p>Ask a question about an indexed document.</p>
            </div>
        """)
    if state.reply:
        label = {
            "document": "Document answer",
            "general": "General answer",
            "clarification": "Clarification needed",
            "insufficient_evidence": "Insufficient evidence",
            "failed": "Request failed",
        }
        st.caption(label[state.reply["kind"] or state.reply["outcome"]])
    question = st.chat_input("Ask a question", key="serchny_question")
    if question:
        with st.spinner("Processing your question…"):
            state.reply = app.chat.ask(state.session_id, question, settings)
        st.rerun()


def chat(app, settings):
    conversation, documents = st.columns([7, 4], gap="medium")
    with conversation:
        with st.container(key="serchny_conversation", border=True):
            conversation_panel(app, settings)
    with documents:
        with st.container(key="serchny_documents", border=True):
            st.subheader("Documents")
            upload_documents(app, settings, "chat")
            indexed = app.index.documents()
            st.caption(f"{len(indexed)} indexed")
            for document in indexed[:3]:
                st.text(document["source_name"])
            st.button("Manage documents", on_click=open_library)
        reply = st.session_state.reply
        if reply and reply["sources"]:
            with st.expander("Sources for the latest answer", expanded=True):
                for number, chunk in enumerate(reply["sources"], start=1):
                    page = f" · Page {chunk['page']}" if chunk["page"] is not None else ""
                    st.text(f"[{number}] {chunk['source_name']}{page}")
                st.button("View source passages",
                          on_click=lambda: st.session_state.update(navigation="Sources"))


def sources(reply):
    passages = reply["sources"] if reply else []
    if not passages:
        st.info("No cited passages for the current turn.")
    for number, chunk in enumerate(passages, start=1):
        st.subheader(chunk["source_name"])
        page = f" · Page {chunk['page']}" if chunk["page"] is not None else ""
        st.caption(f"Reference [{number}]{page}")
        st.text(chunk["text"])


def activity(reply):
    if reply:
        st.caption(reply["outcome"])
        st.dataframe(reply["events"], hide_index=True)
    else:
        st.info("Ask a question to see its execution history.")


def retrieval_settings(app, settings):
    with st.form("retrieval_settings_form"):
        modes = ["keyword", "semantic", "hybrid"]
        mode = st.selectbox("Retrieval mode", modes, index=modes.index(settings["retrieval_mode"]),
                            key="edit_mode")
        k = st.number_input("Top-K", min_value=1, value=settings["top_k"], key="edit_top_k")
        size = st.number_input("Chunk size (words)", min_value=1, value=settings["chunk_size"],
                               key="edit_chunk_size")
        overlap = st.number_input("Overlap (words)", min_value=0, value=settings["overlap"],
                                  key="edit_overlap")
        if st.form_submit_button("Apply settings", type="primary"):
            with st.spinner("Applying settings…"):
                st.session_state.settings = app.change_settings(
                    settings, retrieval_mode=mode, top_k=k, chunk_size=size, overlap=overlap)
            st.success("Settings applied.")


def evaluation(app, settings):
    if app.evaluator is None:
        st.info("The Member 8 evaluator has not been connected.")
    upload = st.file_uploader("Evaluation cases (JSON)", type=["json"])
    if st.button("Run comparison", disabled=app.evaluator is None or upload is None):
        with st.spinner("Evaluating three modes…"):
            st.session_state.rows = app.evaluate(json.loads(upload.getvalue()), settings)
    if isinstance(app.evaluator, ComparisonEvaluator) and st.button("Run built-in benchmark"):
        with st.spinner("Indexing the benchmark and evaluating three modes…"), TemporaryDirectory() as folder:
            benchmark = create_benchmark_application(Path(folder) / "benchmark.sqlite3")
            benchmark_settings = dict(settings, chunk_size=default_settings()["chunk_size"])
            benchmark_settings["overlap"] = min(settings["overlap"], benchmark_settings["chunk_size"] - 1)
            cases = prepare_benchmark(benchmark.index, benchmark_settings)
            st.session_state.rows = benchmark.evaluate(cases, benchmark_settings)
    rows = st.session_state.get("rows", [])
    if rows:
        st.dataframe(summarize(rows), hide_index=True)
        failures = st.checkbox("Failed cases only")
        for row in rows:
            if failures and row["correct"]:
                continue
            with st.expander(f"{row['case_id']} · {row['mode']}"):
                st.text(row["output"])
                st.text(row["notes"])
                st.caption(row["outcome"])


def render(factory=create_application):
    st.set_page_config(page_title="Serchny", page_icon="🔎", layout="wide")
    st.html(Path(__file__).with_name("serchny.css"))
    state = st.session_state
    try:
        if "app" not in state:
            state.app = factory()
            state.settings = default_settings()
            state.session_id = uuid4().hex
            state.reply = None
        with st.sidebar:
            st.html('<div class="serchny-brand"><span class="serchny-mark" aria-hidden="true">S</span>Serchny</div>')
            view = st.radio("Workspace", list(PAGES), key="navigation", label_visibility="collapsed")
        with st.container(key="serchny_page"):
            st.title("Document chat" if view == "Chat" else view)
            st.caption(PAGES[view] or "Upload, index, and ask questions in one place.")
        if view == "Knowledge Base":
            knowledge(state.app, state.settings)
        elif view == "Chat":
            chat(state.app, state.settings)
        elif view == "Sources":
            sources(state.reply)
        elif view == "Agent Activity":
            activity(state.reply)
        elif view == "Retrieval Settings":
            retrieval_settings(state.app, state.settings)
        else:
            evaluation(state.app, state.settings)
    except Exception as error:
        st.error(str(error) or type(error).__name__)


if __name__ == "__main__":
    render()
