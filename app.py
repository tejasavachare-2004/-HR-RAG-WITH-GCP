"""23 · app.py - local Streamlit HR assistant."""

import uuid
import time

import streamlit as st

from hr_assistant.logging_config import configure_logging
from hr_assistant.pipeline import (
    INPUT_BLOCKED_MESSAGE,
    OUTPUT_BLOCKED_MESSAGE,
    ask,
    build_hr_assistant,
)
from hr_assistant.llm import ProviderConfigurationError, validate_provider
configure_logging()
st.set_page_config(page_title="HR Policy Assistant", page_icon="🤖")
st.title("🤖 HR Policy Assistant")
st.caption("Ask me anything about company HR policy — leave, WFH, notice period, and more.")

from hr_assistant import config
from hr_assistant.ingestion import (
    delete_document,
    ingest_uploaded_file,
    list_documents,
    reingest_document,
)
from hr_assistant.vector_store import collection_exists


@st.cache_resource(show_spinner="Setting up the assistant (only happens once)...")
def get_agent():
    return build_hr_assistant()


@st.cache_data(ttl=10, show_spinner=False)
def get_provider_status():
    try:
        return validate_provider(), None
    except ProviderConfigurationError as exc:
        return None, str(exc)


st.sidebar.caption(f"🛡️ Safety guardrail: {config.GUARDRAIL_PROVIDER}")
provider_info, provider_error = get_provider_status()
if config.LLM_PROVIDER == "ollama":
    st.sidebar.caption(f"🏠 Local model: Ollama — {config.OLLAMA_MODEL}")
elif config.LLM_PROVIDER == "gemini":
    st.sidebar.caption(f"☁️ Cloud model: Gemini — {config.GEMINI_MODEL}")
else:
    st.sidebar.caption(f"🔴 Unsupported LLM provider: {config.LLM_PROVIDER}")
if provider_error:
    st.sidebar.error(provider_error)
else:
    st.sidebar.success(f"Provider ready: {provider_info['model']}")
st.sidebar.caption(
    "🟢 Local vector database ready"
    if collection_exists(config.QDRANT_COLLECTION_NAME)
    else "⚪ Local vector database has no documents"
)

with st.sidebar.expander("Documents", expanded=True):
    uploaded = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD",
        type=["pdf", "docx", "txt", "md"],
    )
    if uploaded is not None:
        try:
            result = ingest_uploaded_file(uploaded)
            if result["duplicate"]:
                st.info(f"{result['name']} is already ingested.")
            else:
                st.success(f"Ingested {result['name']}.")
                get_agent.clear()
                st.rerun()
        except Exception as exc:
            st.error(str(exc))

    for document in list_documents():
        columns = st.columns([3, 1, 1])
        columns[0].caption(
            f"{document['name']} · {document.get('status', 'unknown')}"
            f" · {document.get('pages', 1)} page(s)"
        )
        if document.get("status") != "indexed" and columns[1].button(
            "Retry",
            key=f"retry-{document.get('sha256', document['document_id'])}",
        ):
            try:
                reingest_document(document["name"])
                get_agent.clear()
                st.success("Document re-ingested.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if columns[2].button("Delete", key=f"delete-{document.get('sha256', document['document_id'])}"):
            delete_document(document["name"])
            get_agent.clear()
            st.rerun()


try:
    assistant = get_agent() if provider_error is None else None
except Exception as exc:
    agent, cache = None, None
    st.error(str(exc))
else:
    if assistant is None:
        agent, cache = None, None
    else:
        agent, cache = assistant

if "thread_id" not in st.session_state:
    # One thread_id per browser session — keeps this conversation's memory
    # separate from any other visitor's, and separate from a page refresh
    # if you want a clean slate (see the "New conversation" button below).
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("New conversation"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Ask a question about HR policy...",
    disabled=agent is None,
)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        started = time.perf_counter()
        with st.spinner("Thinking..."):
            answer = ask(agent, cache, question, thread_id=st.session_state.thread_id)
        elapsed = time.perf_counter() - started
        if answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
            st.warning(answer)
        else:
            st.markdown(answer)
        with st.expander("Response diagnostics"):
            st.caption(
                f"Provider: {config.LLM_PROVIDER} · Total response time: {elapsed:.2f} seconds"
            )

    # Keep the visible transcript in step with the agent's own memory:
    #  - input block  -> ask() kept the prompt out of memory entirely; keep
    #    it out of the transcript too (just the ephemeral warning above).
    #  - output block -> ask() recorded [question, blocked notice] in memory;
    #    mirror that here.
    #  - normal answer / cache hit -> recorded in memory; mirror it here.
    if answer != INPUT_BLOCKED_MESSAGE:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer})
