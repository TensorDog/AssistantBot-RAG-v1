import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings

import chromadb

chromadb.api.client.SharedSystemClient.clear_system_cache()
from dotenv import load_dotenv

load_dotenv()

APP_NAME = "AssistantBot-RAG-v1"
PERSIST_DIR = Path(".chroma")
SAMPLE_PDF_DIR = Path("data/pdfs")

st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');

:root {
  --bg: #0b0f14;
  --bg-2: #0a121a;
  --panel: #0f1722;
  --panel-2: #111b28;
  --panel-3: #131f2d;
  --border: #1e2a36;
  --border-strong: #2a3b4f;
  --text: #e6edf3;
  --muted: #9aa8b6;
  --accent: #6ddcff;
  --accent-2: #8ae3b4;
  --shadow: 0 18px 36px rgba(0,0,0,0.35);
}

html, body, [class*="stApp"] {
  font-family: "IBM Plex Sans", system-ui, -apple-system, sans-serif;
  color: var(--text);
  background:
    radial-gradient(1200px 600px at 10% -15%, rgba(46, 72, 102, 0.38) 0%, rgba(11, 15, 20, 0) 60%),
    radial-gradient(900px 520px at 90% 5%, rgba(38, 32, 62, 0.35) 0%, rgba(11, 15, 20, 0) 55%),
    radial-gradient(760px 420px at 70% 80%, rgba(20, 44, 58, 0.35) 0%, rgba(11, 15, 20, 0) 62%),
    var(--bg);
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  background-image: linear-gradient(transparent 0%, rgba(255,255,255,0.025) 100%);
  pointer-events: none;
  mix-blend-mode: screen;
  opacity: 0.8;
}

#MainMenu, footer { visibility: hidden; }

.block-container {
  max-width: 980px;
  padding-top: 2.75rem;
  padding-bottom: 7rem;
  margin-left: 2.6rem;
  margin-right: auto;
}

h1, h2, h3, h4, h5 {
  font-family: "IBM Plex Serif", serif;
  color: var(--text);
  letter-spacing: 0.01em;
}

h1 {
  font-size: clamp(2rem, 3vw, 2.8rem);
}

.stCaption, [data-testid="stCaptionContainer"], small {
  color: var(--muted);
}

.chat-hero {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  margin-bottom: 1.2rem;
}

.chat-hero__title {
  font-family: "IBM Plex Serif", serif;
  font-size: clamp(1.8rem, 2.6vw, 2.6rem);
  letter-spacing: 0.02em;
}

.chat-hero__subtitle {
  color: var(--muted);
  font-size: 0.95rem;
}

[data-testid="stTextInput"] > div,
[data-testid="stSelectbox"] > div,
[data-testid="stNumberInput"] > div,
[data-testid="stTextArea"] > div {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 14px;
  box-shadow: var(--shadow);
}

[data-testid="stSelectbox"] label,
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label,
[data-testid="stTextArea"] label {
  color: var(--muted);
  letter-spacing: 0.02em;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] div[role="combobox"] {
  color: var(--text);
}

[data-testid="stNumberInput"] button,
[data-testid="stFileUploader"] button {
  background: rgba(14, 22, 32, 0.9);
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  box-shadow: var(--shadow);
}

[data-testid="stSelectbox"] div[role="combobox"] {
  background: transparent;
}

[data-testid="stFileUploader"] section {
  background: var(--panel-2);
  border: 1px dashed var(--border-strong);
  border-radius: 14px;
  padding: 0.6rem 0.8rem;
  box-shadow: var(--shadow);
}

[data-testid="stFileUploader"] small {
  color: var(--muted);
}

div.stButton > button {
  background: linear-gradient(135deg, rgba(65, 130, 180, 0.35), rgba(17, 27, 38, 0.95));
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  padding: 0.45rem 0.95rem;
  box-shadow: var(--shadow);
  transition: transform 160ms ease, border 160ms ease, box-shadow 160ms ease;
}

div.stButton > button:hover {
  transform: translateY(-1px);
  border-color: rgba(109, 220, 255, 0.5);
  box-shadow: 0 20px 34px rgba(0,0,0,0.45);
}

[data-testid="stChatMessage"] {
  padding: 0.35rem 0;
}

[data-testid="stChatMessageAvatar"] {
  display: none;
}

[data-testid="stChatMessage"] > div {
  border-radius: 16px;
  padding: 0.9rem 1.1rem;
  max-width: 100%;
  margin-left: 0 !important;
  margin-right: 0 !important;
  line-height: 1.6;
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  background: var(--panel);
}

[data-testid="stChatMessage"].stChatMessage--user > div {
  background: linear-gradient(140deg, rgba(39, 72, 98, 0.88), rgba(21, 32, 44, 0.95));
  border-color: #2b3b4f;
}

[data-testid="stChatMessage"].stChatMessage--assistant > div {
  background: linear-gradient(140deg, rgba(19, 27, 38, 0.95), rgba(16, 20, 29, 0.98));
}

[data-testid="stChatInput"] > div {
  background: rgba(15, 20, 27, 0.95);
  border: 1px solid var(--border);
  border-radius: 18px;
  box-shadow: var(--shadow);
}

[data-testid="stChatInput"] textarea {
  color: var(--text);
  font-size: 1rem;
}

[data-testid="stChatInput"] textarea::placeholder {
  color: var(--muted);
}

[data-testid="stExpander"] {
  background: rgba(16, 22, 30, 0.8);
  border: 1px solid var(--border);
  border-radius: 12px;
}

.stAlert {
  background: rgba(15, 20, 27, 0.92);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  box-shadow: var(--shadow);
}
</style>
"""

NAV_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

:root {
  --nav-bg: var(--panel-2);
  --nav-border: var(--border);
  --nav-text: var(--muted);
  --nav-active-text: var(--text);
  --nav-active-bg: linear-gradient(135deg, rgba(36, 62, 82, 0.9), rgba(18, 28, 38, 0.95));
  --nav-shadow: 0 12px 24px rgba(0,0,0,0.28);
  --nav-focus: rgba(109, 220, 255, 0.6);
}

section[data-testid="stSidebar"] > div {
  background: linear-gradient(180deg, rgba(14, 20, 28, 0.98), rgba(10, 14, 20, 0.98));
  border-right: 1px solid var(--nav-border);
}

.sidebar-brand {
  font-family: "IBM Plex Serif", serif;
  font-size: 1.2rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--nav-active-text);
  margin: 0.2rem 0 0.75rem;
}

.sidebar-subtitle {
  color: var(--nav-text);
  font-size: 0.8rem;
  margin-bottom: 1.4rem;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] > div {
  width: 100%;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}

section[data-testid="stSidebar"] label {
  margin: 0 !important;
  font-family: "IBM Plex Sans", system-ui, -apple-system, sans-serif;
}

section[data-testid="stSidebar"] label > div {
  border-radius: 14px;
  padding: 0.55rem 0.85rem;
  color: var(--nav-text);
  font-size: 0.9rem;
  font-weight: 500;
  letter-spacing: 0.01em;
  background: rgba(17, 23, 34, 0.75);
  border: 1px solid rgba(30, 42, 54, 0.65);
  box-shadow: var(--nav-shadow);
  transition: all 160ms ease;
}

section[data-testid="stSidebar"] input:checked + div {
  background: var(--nav-active-bg);
  color: var(--nav-active-text);
  border-color: rgba(109, 220, 255, 0.35);
}

section[data-testid="stSidebar"] input:focus + div {
  outline: 2px solid var(--nav-focus);
  outline-offset: 2px;
}
</style>
"""

if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
if "base_url" not in st.session_state:
    st.session_state.base_url = os.getenv("OPENAI_BASE_URL", "")
if "session_id" not in st.session_state:
    st.session_state.session_id = "default_session"
if "top_k" not in st.session_state:
    st.session_state.top_k = 6
if "model" not in st.session_state:
    st.session_state.model = "gpt-4o"
if "store" not in st.session_state:
    st.session_state.store = {}
if "chat_ui" not in st.session_state:
    st.session_state.chat_ui = []
if "page" not in st.session_state:
    st.session_state.page = "User"

st.markdown(APP_CSS, unsafe_allow_html=True)
st.markdown(NAV_CSS, unsafe_allow_html=True)
st.sidebar.markdown(f"<div class='sidebar-brand'>{APP_NAME}</div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='sidebar-subtitle'>Console navigation</div>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Page",
    ["User", "Management"],
    label_visibility="collapsed",
    index=["User", "Management"].index(st.session_state.page),
)
st.session_state.page = page

if page == "Management":
    st.title(APP_NAME)
    st.caption("Demo: PDF → chunk → embed (text-embedding-3-large) → vector DB (Chroma) → RAG Q&A with citations.")
    st.subheader("Management")
    api_key = st.text_input(
        "OpenAI API key",
        type="password",
        value=st.session_state.api_key,
        help="Stored only in this Streamlit session. If set, `OPENAI_API_KEY` is used as the default.",
    )
    base_url = st.text_input(
        "OpenAI Base URL (optional)",
        value=st.session_state.base_url,
        help="For proxy/relay services, e.g. https://your-proxy.example.com/v1",
    )
    top_k = st.number_input("Top-K", min_value=1, max_value=20, value=int(st.session_state.top_k), step=1)
    st.session_state.api_key = api_key
    st.session_state.base_url = base_url
    st.session_state.top_k = top_k

    if not api_key:
        st.info("Enter an API key to enable indexing.")
    else:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            api_key=api_key,
            base_url=base_url or None,
        )

        if st.button("Reset index (local Chroma)"):
            if PERSIST_DIR.exists():
                shutil.rmtree(PERSIST_DIR)
            st.session_state.pop("vectorstore_ready", None)
            st.session_state.pop("retriever", None)
            st.session_state.pop("chunk_count", None)
            st.success("Index cleared.")

        def _load_pdf_docs(pdf_path: Path):
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            for d in docs:
                d.metadata["filename"] = pdf_path.name
                if "source" in d.metadata:
                    d.metadata["source"] = pdf_path.name
            return docs

        def _index_documents(documents):
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=400)
            splits = text_splitter.split_documents(documents)

            client = chromadb.PersistentClient(path=str(PERSIST_DIR))
            collection_name = f"assistantbotrag_{st.session_state.session_id}"
            vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                client=client,
                collection_name=collection_name,
            )
            retriever = vectorstore.as_retriever(search_kwargs={"k": int(st.session_state.top_k)})
            st.session_state.vectorstore_ready = True
            st.session_state.retriever = retriever
            st.session_state.chunk_count = len(splits)
            return len(splits)

        if SAMPLE_PDF_DIR.exists():
            if st.button("Index bundled sample PDFs"):
                pdf_paths = sorted([p for p in SAMPLE_PDF_DIR.rglob("*.pdf") if p.is_file()])
                if not pdf_paths:
                    st.warning(f"No PDFs found in {SAMPLE_PDF_DIR}.")
                else:
                    documents = []
                    for pdf_path in pdf_paths:
                        documents.extend(_load_pdf_docs(pdf_path))
                    chunk_count = _index_documents(documents)
                    st.success(f"Indexed {len(pdf_paths)} PDF(s) → {chunk_count} chunks into local Chroma at {PERSIST_DIR}.")

        uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

        if uploaded_files:
            documents = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                for d in docs:
                    d.metadata["filename"] = uploaded_file.name
                    if "source" in d.metadata:
                        d.metadata["source"] = uploaded_file.name
                documents.extend(docs)

                os.unlink(tmp_path)

            chunk_count = _index_documents(documents)
            st.success(f"Indexed {len(uploaded_files)} PDF(s) → {chunk_count} chunks into local Chroma at {PERSIST_DIR}.")

else:
    st.markdown(
        """
        <div class="chat-hero">
          <div class="chat-hero__title">AssistantBot-RAG-v1</div>
          <div class="chat-hero__subtitle">Conversational RAG workspace for your indexed PDFs.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Chat")
    model = st.selectbox(
        "Select the chat model",
        ["gpt-4o", "gpt-4o-mini", "o1", "o1-mini"],
        index=["gpt-4o", "gpt-4o-mini", "o1", "o1-mini"].index(st.session_state.model),
    )
    st.session_state.model = model

    session_id = st.text_input("Session ID", value=st.session_state.session_id)
    st.session_state.session_id = session_id

    api_key = st.session_state.api_key
    base_url = st.session_state.base_url
    rag_ready = bool(api_key) and st.session_state.get("retriever") is not None

    if rag_ready:
        retriever = st.session_state.retriever
        retriever.search_kwargs["k"] = int(st.session_state.top_k)
        llm = ChatOpenAI(model=model, api_key=api_key, base_url=base_url or None)

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise."
            "\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    for message in st.session_state.chat_ui:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Sources"):
                    for i, doc in enumerate(message["sources"], start=1):
                        filename = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown.pdf"
                        page = doc.metadata.get("page")
                        page_label = f"p.{page + 1}" if isinstance(page, int) else "p.?"
                        st.markdown(f"{i}. **{filename}** ({page_label})")
                        st.write(doc.page_content)

    user_input = st.chat_input(
        "Ask a question about the indexed PDFs",
        disabled=not rag_ready,
    )
    if user_input and rag_ready:
        st.session_state.chat_ui.append({"role": "user", "content": user_input})
        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )
        answer = response["answer"]
        sources = response.get("context", []) or []
        st.session_state.chat_ui.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
