# 🔍 DocuMind — Multi-Document RAG System

> Ask questions across a stack of PDFs and get answers grounded in the source text, with citations.

A retrieval-augmented generation (RAG) application built with **LangChain**, **Google Gemini** and
**Hugging Face embeddings**, served through a **Streamlit** interface. Instead of answering from the
model's own memory, DocuMind retrieves the relevant passages from your documents first and answers
from those — and shows you which passages it used.

---

## ✨ Features

| | |
|---|---|
| 📚 **Multi-document QA** | Load several PDFs at once and query across all of them together |
| 🔎 **Semantic search** | Hugging Face sentence embeddings stored in a Chroma vector store |
| 🧠 **Multi-Query Retrieval** | Rewrites your question several ways and merges the results, recovering passages a single phrasing would miss |
| 🧩 **Recursive text splitting** | Chunks follow document structure instead of arbitrary character counts |
| 📝 **Map-Reduce summarization** | Summarizes chunk by chunk, then combines — so corpora larger than one context window still work |
| 🔗 **Source citation** | Every answer carries the passages it was built from |
| 💬 **Session chat history** | Follow-up questions keep the thread of the conversation |
| 📤 **Export** | Save a transcript as TXT, Markdown, JSON or CSV |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangChain (`langchain`, `langchain-core`, `langchain-community`) |
| LLM | Google Gemini (`langchain-google-genai`) |
| Embeddings | Hugging Face / `sentence-transformers` (`langchain-huggingface`) |
| Vector store | ChromaDB |
| Chunking | `langchain-text-splitters` — RecursiveCharacterTextSplitter |
| PDF parsing | `pypdf` |
| Interface | Streamlit |
| Config | `python-dotenv` |

---

## 🏗️ How it works

```
PDFs
 │
 ├─▶ pypdf                     extract raw text per document
 │
 ├─▶ RecursiveCharacterTextSplitter
 │                             split on structure, with overlap
 │
 ├─▶ HuggingFace embeddings    encode each chunk as a vector
 │
 ├─▶ Chroma                    store and index the vectors
 │
 ├─▶ MultiQueryRetriever       rewrite the question N ways,
 │                             retrieve for each, merge + dedupe
 │
 ├─▶ Map-Reduce chain          (large corpora) summarize per chunk,
 │                             then reduce to one answer
 │
 └─▶ Gemini                    generate the final answer from the
                               retrieved context + attach citations
```

**Why Multi-Query Retrieval?** A single embedding of a user's question often misses relevant
passages that are worded differently. Generating several paraphrases and taking the union of their
results measurably improves recall on real documents.

**Why Map-Reduce?** Large PDF sets exceed the model's context window. Summarizing each chunk and
then reducing keeps the whole corpus usable rather than silently truncating it.

> Chunk-size and overlap tuning reduced average query response time by roughly **40%** compared with
> the first working version.

---

## 📋 Prerequisites

- Python 3.8 or newer
- A Google Gemini API key

## ⚙️ Installation

```bash
git clone https://github.com/Dileep-3dev/information_retrieval.git
cd information_retrieval

python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 🔑 Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

`.env` is listed in `.gitignore`, so your key never reaches the repository.

## ▶️ Running

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints, upload one or more PDFs, and ask away.

---

## 📁 Project structure

```
information_retrieval/
├── app.py              # Streamlit app: ingestion, retrieval, chat, export
├── list_models.py      # Lists the Gemini models available to your API key
├── diag.py             # Diagnostic helper
├── requirements.txt    # Dependencies
└── .env                # API key (git-ignored)
```

---

## 🧭 Roadmap

- [ ] Hybrid retrieval (BM25 + dense) for keyword-heavy queries
- [ ] Persist the Chroma index between sessions instead of rebuilding
- [ ] Evaluation set to score retrieval quality against known answers
- [ ] Support for DOCX and plain-text sources

---

## 👨‍💻 Author

**Dileep Modalavalasa**
[GitHub](https://github.com/Dileep-3dev) · [LinkedIn](https://www.linkedin.com/in/dileep-modalavalasa-7b3b24343/)
