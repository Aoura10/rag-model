import os
import uuid
import tempfile
import time

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="PDF RAG Chatbot", layout="wide")
st.title("📄 PDF RAG Chatbot")


# --- API key (environment variable locally, or .streamlit/secrets.toml, or Streamlit Cloud Secrets) ---
def get_api_key():
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        return None


api_key = get_api_key()
if not api_key:
    st.error("Missing GOOGLE_API_KEY. Add it to .streamlit/secrets.toml or your environment.")
    st.stop()

# --- Per-user session state ---
# Each visitor gets a unique Chroma collection so users never see each other's PDFs.
if "collection_name" not in st.session_state:
    st.session_state.collection_name = f"session_{uuid.uuid4().hex}"
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key,
)
MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"]
llms = [
    ChatGoogleGenerativeAI(model=m, google_api_key=api_key, timeout=60, max_retries=1)
    for m in MODELS
]
# If the first model fails (for example, a 503 from high demand), try the next one
llm = llms[0].with_fallbacks(llms[1:])

# --- Sidebar: upload and process PDFs ---
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    # Only offer processing for files that haven't been loaded yet
    if uploaded_file is not None and uploaded_file.name not in st.session_state.loaded_files:
        if st.button("Process PDF"):
            with st.spinner("Chunking and embedding document..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                try:
                    docs = PyPDFLoader(tmp_path).load()
                    # Store the real file name instead of the temp path
                    for d in docs:
                        d.metadata["source"] = uploaded_file.name

                    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                    chunks = splitter.split_documents(docs)

                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = Chroma.from_documents(
                            documents=chunks,
                            embedding=embeddings,
                            collection_name=st.session_state.collection_name,
                        )
                    else:
                        st.session_state.vectorstore.add_documents(chunks)

                    st.session_state.loaded_files.append(uploaded_file.name)
                    st.success(f"Processed {len(chunks)} chunks from {uploaded_file.name}!")
                except Exception as e:
                    st.error(f"Could not process the PDF: {e}")
                finally:
                    os.remove(tmp_path)

    if st.session_state.loaded_files:
        st.subheader("Loaded documents")
        for name in st.session_state.loaded_files:
            st.write(f"• {name}")

# --- RAG logic ---
PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant for question-answering tasks.
Use the following retrieved context to answer the user's question.
If you don't know the answer, just say that you don't know.

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs):
    return "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')}, page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


def answer_question(question: str):
    last_error = None
    for attempt in range(3):
        try:
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
            docs = retriever.invoke(question)
            answer = (PROMPT | llm | StrOutputParser()).invoke(
                {"context": format_docs(docs), "question": question}
            )
            break
        except Exception as e:
            last_error = e
            # Retry only for busy or rate-limit errors; stop immediately for anything else
            if "503" not in str(e) and "429" not in str(e):
                return f"Error from Gemini: {e}", []
            time.sleep(5 * (attempt + 1))  # wait 5s, then 10s
    else:
        return f"Gemini is still busy after several retries. Try again in a few minutes. ({last_error})", []

    # Unique (file, page) pairs for citations
    sources = sorted({
        (d.metadata.get("source", "unknown"), d.metadata.get("page", 0) + 1)
        for d in docs
    })
    return answer, sources


# --- Chat UI ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(f"{f} (p. {p})" for f, p in message["sources"]))

if user_input := st.chat_input("Ask a question about your PDF..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            reply, sources = "Please upload and process a PDF first.", []
        else:
            with st.spinner("Thinking..."):
                reply, sources = answer_question(user_input)
        st.markdown(reply)
        if sources:
            st.caption("Sources: " + ", ".join(f"{f} (p. {p})" for f, p in sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )