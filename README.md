# PDF RAG Chatbot

A web-based RAG application that lets users upload PDFs and chat with them, with source citations. Built with LangChain LCEL, ChromaDB, Google Gemini, and Streamlit, deployed on Streamlit Community Cloud.

## 🚀 Features
* **Live Demo:** https://rag-model-ganpkpwwhzdgk9duwfteb2.streamlit.app/
* **Modern LangChain Architecture:** Utilizes LangChain Expression Language (LCEL) for a clean, modular, and highly readable retrieval and generation pipeline.
* **Interactive Web Interface:** Provides a responsive chatbot UI built with Streamlit.
* **Per-Session Vector Retrieval:** Chunks and embeds uploaded PDFs into an in-memory ChromaDB collection that is isolated to each user session.
* **Source Citations:** Every answer shows the file name and page numbers it came from.
* **Retry Handling:** Automatically retries when the model is temporarily busy, and shows clear error messages otherwise.

> **Privacy note:** Uploaded PDF text is sent to Google's Gemini API for embedding and answering. Uploaded documents are not stored after the session ends. Do not upload sensitive documents to the public demo.

## 🛠️ Tech Stack
* **Language:** Python
* **Framework:** LangChain (LCEL), Streamlit
* **Vector Database:** ChromaDB (in-memory, per session)
* **LLM:** Google Gemini 3.8 Flash (with fallback to 3.7 and 3.6 Flash)
* **Embedding Model:** Google `gemini-embedding-001`

## 📥 Installation & Setup

1. **Clone the repository**
```bash
git clone https://github.com/Aoura10/rag-model.git
cd rag-model
```

2. **Set up a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Add your Google API key**

Get a free key from [Google AI Studio](https://aistudio.google.com/), then create `.streamlit/secrets.toml` in the project folder:
```toml
GOOGLE_API_KEY = "AIza-your-key-here"
```

## 🚀 Usage

Launch the web app:
```bash
streamlit run webapp.py
```

Then upload a PDF in the sidebar, click **Process PDF**, and ask a question in the chat box. Each answer lists the file names and page numbers it used.

## 🔧 Troubleshooting

* **"Gemini is still busy" or 503 errors:** Google's free-tier models are sometimes overloaded. Wait a few minutes and try again.
* **429 or quota errors:** You've reached the free-tier rate limit. Wait a minute, or try a smaller PDF.
* **"Missing GOOGLE_API_KEY":** Check that `.streamlit/secrets.toml` exists inside the project folder and contains your key.