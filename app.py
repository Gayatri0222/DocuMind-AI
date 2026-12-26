"""DocuMind AI - Streamlit user interface. Start with: streamlit run app.py"""
import html
import os
import re
import threading
import time
from urllib.parse import urlparse

import streamlit as st

# Settings saved in Streamlit "Secrets" must be loaded before config.py is imported.
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except FileNotFoundError:
    pass  # no secrets file: normal on your own computer

import api_client as api
from styles import CSS

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def start_backend():
    """Run the FastAPI backend inside this process, unless one is already running."""
    address = urlparse(api.API_URL)
    if address.hostname not in ("127.0.0.1", "localhost"):
        return  # API_URL points to a backend hosted somewhere else
    try:
        api.health()
        return  # already running
    except api.APIError:
        pass
    import uvicorn

    from backend import app as backend_app

    server = uvicorn.Server(uvicorn.Config(backend_app, host="127.0.0.1", port=address.port or 8000))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while thread.is_alive() and not server.started:
        time.sleep(0.1)


start_backend()

state = st.session_state
state.setdefault("chat_history", [])
state.setdefault("pending_question", None)
state.setdefault("notices", [])
state.setdefault("uploader_key", 0)

BUSY = ("pending", "running")


def escape(value):
    return html.escape(str(value))


def markdown_safe(text):
    """Model text is shown as Markdown; stop '$' being read as maths."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def chips(items, colour=""):
    st.markdown("".join(f'<span class="chip {colour}">{escape(i)}</span>' for i in items) or "None found.",
                unsafe_allow_html=True)


def bullets(items, empty="None found in this document."):
    st.markdown(markdown_safe("\n".join(f"- {i}" for i in items)) if items else empty)


def show_sources(sources):
    cited = sum(s["cited"] for s in sources)
    label = f"🔎 Sources ({cited} cited, {len(sources)} retrieved)"
    with st.expander(label):
        for source in sources:
            page = f"Page {source['page']}" if source["page"] else "Text file (no page numbers)"
            mark = " · ✓ cited" if source["cited"] else ""
            st.markdown(
                f'<div class="source"><div class="head">[{source["number"]}] {escape(source["document_name"])}'
                f' · {page}{mark}</div><div class="text">{escape(source["excerpt"])}</div>'
                f'<small>Relevance {source["score"]:.2f} (meaning {source["semantic_score"]:.2f}, '
                f'keywords {source["keyword_score"]:.2f})</small></div>',
                unsafe_allow_html=True)


def process_uploads(files):
    try:
        with st.status("Processing documents...", expanded=True) as status:
            st.write("Uploading files")
            results = api.upload(files)
            notices, ids, indexed = [], [], 0
            for result in results:
                if not result["accepted"]:
                    notices.append(("error", f"{result['filename']}: {result['message']}"))
                elif result["document"]["status"] == "ready":
                    notices.append(("info", f"{result['filename']}: already indexed."))
                else:
                    ids.append(result["document"]["id"])
            if ids:
                st.write("Reading and indexing text")
                for document in api.process(ids):
                    if document["status"] == "failed":
                        notices.append(("error", f"{document['name']}: {document['error']}"))
                    else:
                        indexed += 1
            if indexed:
                notices.append(("success", f"{indexed} document(s) indexed."))
            status.update(label="Done", state="complete")
        state.notices = notices
        state.uploader_key += 1  # clear the uploader
    except api.APIError as error:
        state.notices = [("error", str(error))]
    st.rerun()


# ---------------- DATA FROM BACKEND ----------------
try:
    health = api.health()
    documents = api.documents()
except api.APIError as error:
    st.error(str(error))
    st.button("Try again")
    st.stop()

ready = [d for d in documents if d["status"] == "ready"]

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("📚 Document Library")
    files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True,
                             key=f"uploader_{state.uploader_key}")
    if st.button("✨ Process Documents", type="primary", use_container_width=True):
        if files:
            process_uploads(files)
        else:
            state.notices = [("warning", "Please choose at least one file first.")]

    for kind, message in state.notices:
        getattr(st, kind)(message)

    if documents:
        st.subheader("Indexed Documents")
    for document in documents:
        name_column, button_column = st.columns([5, 1], vertical_alignment="center")
        detail = (f"{document['pages']} page(s) · {document['chunks']} chunks" if document["status"] == "ready"
                  else document["error"] or "Waiting to be processed")
        name_column.markdown(f'<div class="file">📄 {escape(document["name"])}<small>{escape(detail)}</small></div>',
                             unsafe_allow_html=True)
        if button_column.button("", icon=":material/delete:", key=f"delete_{document['id']}",
                                help="Remove this document"):
            try:
                api.delete(document["id"])
                state.chat_history = []  # old answers may quote the removed file
                state.notices = []
            except api.APIError as error:
                state.notices = [("error", str(error))]
            st.rerun()

    waiting = [d["id"] for d in documents if d["status"] == "uploaded"]
    if waiting and st.button("Process waiting files", use_container_width=True):
        try:
            api.process(waiting)
        except api.APIError as error:
            state.notices = [("error", str(error))]
        st.rerun()

    if documents:
        if st.button("🧹 Clear Chat", use_container_width=True):
            state.chat_history, state.pending_question = [], None
            st.rerun()
        with st.popover("♻️ Reset Documents", use_container_width=True):
            st.write("Remove all documents and the chat?")
            if st.button("Yes, reset everything"):
                try:
                    api.reset()
                    state.chat_history, state.pending_question, state.notices = [], None, []
                except api.APIError as error:
                    state.notices = [("error", str(error))]
                st.rerun()

# ---------------- HEADER ----------------
if not health["ollama_running"]:
    model_state = "🔴 Ollama is not running"
elif not health["model_available"]:
    model_state = "🟠 Model not downloaded"
else:
    model_state = f"🟢 {health['model']}"

st.markdown(f'<div class="hero"><div><div class="title">📄 DocuMind <span>AI</span></div>'
            f'<div class="sub">Intelligent Document Assistant: summaries and cited answers from your own files.</div>'
            f'</div><div class="pill">{escape(model_state)}</div></div>', unsafe_allow_html=True)

if not health["ollama_running"]:
    st.markdown('<div class="notice">Start the Ollama app to get summaries and answers. '
                'You can still upload and index documents.</div>', unsafe_allow_html=True)
elif not health["model_available"]:
    st.markdown(f'<div class="notice">Download the model once: <code>ollama pull {escape(health["model"])}</code></div>',
                unsafe_allow_html=True)

if not ready:
    st.markdown('<div class="cards">'
                '<div class="card"><b>1. Upload</b>Add PDF or TXT files from the sidebar.</div>'
                '<div class="card"><b>2. Process</b>Click Process Documents to index and summarise them.</div>'
                '<div class="card"><b>3. Ask</b>Type a question and check the page sources.</div></div>',
                unsafe_allow_html=True)
    st.stop()

stats = [(len(ready), "documents"), (sum(d["pages"] for d in ready), "pages"),
         (sum(d["chunks"] for d in ready), "text chunks"), (f"{sum(d['words'] for d in ready):,}", "words")]
st.markdown('<div class="stats">' + "".join(f'<div class="stat"><b>{v}</b><span>{k}</span></div>' for v, k in stats)
            + "</div>", unsafe_allow_html=True)

chat_column, summary_column = st.columns([1.2, 1], gap="medium")

# ---------------- SUMMARY ----------------
with summary_column:
    st.markdown("#### ✨ Document summary")
    names = {d["id"]: d["name"] for d in ready}
    selected = st.selectbox("Document", list(names), format_func=names.get, label_visibility="collapsed")
    current = next(d for d in ready if d["id"] == selected)

    @st.fragment(run_every=3 if current["summary_status"] in BUSY else None)
    def summary_panel(document_id, was_busy):
        try:
            result = api.summary(document_id)
        except api.APIError as error:
            st.error(str(error))
            return
        if was_busy and result["status"] not in BUSY:
            st.rerun()  # finished: stop polling

        with st.container(height=430):
            if result["status"] in BUSY:
                st.info(f"Summarising: {result['progress'] or 'starting'}. Long documents take a few minutes.")
                return
            if result["status"] != "ready":
                st.warning(result["error"] or "No summary yet.")
                if st.button("Retry summary", key=f"retry_{document_id}"):
                    try:
                        api.process([document_id])
                    except api.APIError as error:
                        st.error(str(error))
                    else:
                        st.rerun()
                return

            data = result["summary"]
            chips([data["category"]], "peach")
            if data.get("warning"):
                st.caption("⚠️ " + data["warning"])
            overview, detail, topics, facts = st.tabs(["Overview", "Detailed", "Topics", "Takeaways & facts"])
            with overview:
                st.markdown(markdown_safe(data["overview"]))
            with detail:
                st.markdown(markdown_safe(data["detailed_summary"]))
            with topics:
                st.markdown("**Key topics**")
                chips(data["key_topics"])
                st.markdown("**Important concepts**")
                chips(data["important_concepts"], "pink")
            with facts:
                st.markdown("**Key takeaways**")
                bullets(data["key_takeaways"])
                st.markdown("**Dates and facts**")
                bullets(data["dates_and_facts"])

    summary_panel(selected, current["summary_status"] in BUSY)

# ---------------- CHAT ----------------
with chat_column:
    st.markdown("#### 💬 Chat with your documents")
    scope = st.multiselect("Search in", list(names), format_func=names.get,
                           placeholder="All documents", label_visibility="collapsed")
    messages = st.container(height=380)
    question = st.chat_input("Ask a question about your documents...", max_chars=2000,
                             disabled=state.pending_question is not None)
    if question and question.strip():
        state.pending_question = question.strip()
        st.rerun()

    with messages:
        if not state.chat_history and not state.pending_question:
            st.caption("Try: “What is this document about?” or “What are the important dates?”")
        for message in state.chat_history:
            with st.chat_message(message["role"]):
                if message.get("error"):
                    st.error(message["content"])
                else:
                    st.markdown(markdown_safe(message["content"]))
                if message.get("warning"):
                    st.caption("⚠️ " + message["warning"])
                if message.get("sources"):
                    show_sources(message["sources"])

        if state.pending_question:
            asked = state.pending_question
            with st.chat_message("user"):
                st.markdown(markdown_safe(asked))
            history = [{"role": m["role"], "content": m["content"][:8000]}
                       for m in state.chat_history if not m.get("error")][-8:]
            with st.chat_message("assistant"), st.spinner("Searching documents and writing the answer..."):
                try:
                    reply = api.chat(asked, history, [i for i in scope if i in names])
                    answer = {"role": "assistant", "content": reply["answer"],
                              "sources": reply["sources"], "warning": reply["warning"]}
                    state.chat_history.append({"role": "user", "content": asked})
                except api.APIError as error:
                    answer = {"role": "assistant", "content": str(error), "error": True}
                    state.chat_history.append({"role": "user", "content": asked, "error": True})
            state.chat_history.append(answer)
            state.pending_question = None
            st.rerun()
