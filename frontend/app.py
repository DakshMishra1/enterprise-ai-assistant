import os
from html import escape

import httpx
import streamlit as st
from dotenv import dotenv_values

file_config = dotenv_values(".env")
API = os.getenv("EA_API_URL", file_config.get("EA_API_URL") or "http://127.0.0.1:8000").rstrip("/")
st.set_page_config(
    page_title="Enterprise AI | Knowledge & Operations", page_icon="◈", layout="wide"
)
st.markdown(
    """<style>
.block-container {padding-top:2rem; max-width:1280px;}
h1 {letter-spacing:-.04em;}
[data-testid="stSidebar"] {border-right:1px solid #334155;}
.eyebrow {color:#38bdf8; font-size:.9rem; letter-spacing:.12em; font-weight:600;}
</style>""",
    unsafe_allow_html=True,
)


def request(method, path, **kwargs):
    try:
        response = httpx.request(method, API + path, timeout=180, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", "Request failed.")
        except (AttributeError, ValueError):
            detail = "Request failed."
        st.error(str(detail))
    except (httpx.RequestError, httpx.InvalidURL):
        st.error("Backend unavailable. Start the API with: uv run enterprise-ai serve")
    except ValueError:
        st.error("Backend returned an unreadable response.")
    return None


def show_evidence(text):
    st.html(f'<div style="white-space: pre-wrap; overflow-wrap: anywhere;">{escape(text)}</div>')


def source_label(text):
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def show_answer(result):
    if result["abstained"]:
        st.info(result["answer"])
    else:
        show_evidence(result["answer"])
    for warning in result.get("warnings", []):
        st.warning(warning)
    if result.get("sql"):
        sql = result["sql"]
        with st.expander("Structured data provenance", expanded=True):
            st.code(sql["query"], language="sql")
            st.dataframe(
                [dict(zip(sql["columns"], row, strict=True)) for row in sql["rows"]],
                use_container_width=True,
            )
            st.caption(f"Source: {sql['evidence_id']} · Truncated: {sql['truncated']}")
    for i, citation in enumerate(result.get("citations", []), 1):
        location = (
            f"page {citation['page']}" if citation["page"] else citation.get("section") or "text"
        )
        with st.expander(source_label(f"[{i}] {citation['source']} · {location}")):
            show_evidence(citation["quote"])
            st.caption("Chunk " + citation["chunk_id"])
    if result.get("passages"):
        with st.expander("Retrieved source passages"):
            for hit in result["passages"]:
                st.caption(
                    source_label(hit["chunk"]["source"])
                    + f" · {hit['method']} score {hit['score']:.3f}"
                )
                show_evidence(hit["chunk"]["text"])


with st.sidebar:
    st.markdown("### Knowledge workspace")
    st.caption("LOCAL · SINGLE USER")
    health = request("GET", "/health")
    if health:
        st.success("Backend connected")
        if health["generation_enabled"]:
            generation = request("GET", "/generation/status")
            if generation and generation["ready"]:
                st.success("Local LLM ready: " + health["llm_model"])
            elif generation:
                st.warning(generation["detail"])
        else:
            st.caption("Generation disabled. Retrieval and document management are available.")
    uploaded = st.file_uploader(
        "Add enterprise documents", type=["pdf", "txt", "md"], accept_multiple_files=True
    )
    if st.button("Upload documents", disabled=not uploaded, use_container_width=True):
        with st.spinner("Validating and storing documents…"):
            for item in uploaded:
                result = request("POST", "/documents", files={"file": (item.name, item.getvalue())})
                if result:
                    st.success(
                        source_label(item.name)
                        + (": stored" if result["created"] else ": already exists")
                    )
    if st.button("Reconcile search index", use_container_width=True):
        with st.spinner("Embedding missing passages on CPU…"):
            if request("POST", "/index/reconcile"):
                st.success("Index reconciled")
    if st.button("Check index status", use_container_width=True):
        status = request("GET", "/index/status")
        if status:
            st.json(status)
    st.divider()
    documents = request("GET", "/documents") or []
    st.caption(f"{len(documents)} DOCUMENTS")
    for doc in documents:
        with st.expander(source_label(doc["name"])):
            st.caption(f"{doc['chunks']} passages · {doc['index_status']}")
            confirm = st.checkbox("Confirm deletion", key="confirm-" + doc["id"])
            if st.button(
                "Delete document", key="delete-" + doc["id"], disabled=not confirm
            ) and request("DELETE", "/documents/" + doc["id"]):
                st.rerun()

st.markdown('<div class="eyebrow">ENTERPRISE AI</div>', unsafe_allow_html=True)
st.title("Knowledge, backed by evidence.")
st.write("Find source passages, ask grounded questions, and inspect controlled operations data.")
left, middle, right = st.columns(3)
with left:
    mode = st.selectbox("Workspace", ["Documents", "Operations"])
with middle:
    method = st.selectbox("Retrieval", ["dense", "bm25"])
with right:
    top_k = st.slider("Passages to retrieve", 1, 10, 5)
tab_chat, tab_search = st.tabs(["Ask with citations", "Inspect retrieval"])
with tab_chat:
    st.caption("Answers quote source evidence. A configured LLM is required for document answers.")
    if "history" not in st.session_state:
        st.session_state.history = []
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                show_answer(message["result"])
            else:
                show_evidence(message["content"])
    question = st.chat_input("Ask about policy, procedures, incidents, or service metrics…")
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            show_evidence(question)
        with st.chat_message("assistant"), st.spinner("Checking evidence…"):
            result = request(
                "POST",
                "/ask",
                json={"question": question, "method": method, "top_k": top_k, "mode": mode.lower()},
            )
            if result:
                show_answer(result)
                st.session_state.history.append({"role": "assistant", "result": result})
with tab_search:
    with st.form("search"):
        query = st.text_input("Search enterprise evidence")
        submitted = st.form_submit_button("Retrieve passages")
    if submitted and query.strip():
        with st.spinner("Searching…"):
            hits = request(
                "POST", "/retrieve", json={"question": query, "method": method, "top_k": top_k}
            )
        if hits is not None:
            if not hits:
                st.info("No passages found. Upload documents and reconcile the index.")
            for hit in hits:
                with st.expander(source_label(hit["chunk"]["source"])):
                    st.caption(f"{hit['method']} · score {hit['score']:.3f}")
                    show_evidence(hit["chunk"]["text"])
