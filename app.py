import streamlit as st

# The page header is drawn before the heavy imports below. Importing
# LangChain, Chroma and sentence-transformers takes 30-60 seconds on a cold
# start, and Streamlit cannot render anything until the script reaches its
# first command - so without this the page just looks blank and broken.
st.set_page_config(page_title="DocuMind Enterprise RAG", page_icon="🧠", layout="wide")
st.title("🧠 DocuMind Enterprise RAG")
st.markdown(
    "Advanced RAG architecture featuring **Multi-Query Retrieval** (Query Expansion) "
    "and **Map-Reduce Summarization**."
)
_boot_status = st.empty()
_boot_status.info("Loading language-model libraries - the first run takes 30-60 seconds...")
import os
import tempfile
import json
import csv
import io
import re
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

# LangChain imports with compatibility fallbacks (langchain_core vs langchain)
HAS_CHAIN_HELPERS = False
MultiQueryRetriever = None
try:
    # Prefer langchain_core (newer split) when available
    from langchain_core.chains import create_retrieval_chain, create_history_aware_retriever
    from langchain_core.chains.combine_documents import create_stuff_documents_chain
    from langchain_core.chains.summarize import load_summarize_chain
    from langchain.retrievers.multi_query import MultiQueryRetriever as _mqr
    MultiQueryRetriever = _mqr
    HAS_CHAIN_HELPERS = True
except Exception:
    try:
        # Fallback to older langchain layout
        from langchain.chains import create_retrieval_chain, create_history_aware_retriever
        from langchain.chains.combine_documents import create_stuff_documents_chain
        from langchain.chains.summarize import load_summarize_chain
        from langchain.retrievers.multi_query import MultiQueryRetriever as _mqr2
        MultiQueryRetriever = _mqr2
        HAS_CHAIN_HELPERS = True
    except Exception as e:
        # Do not raise here; we'll use fallback implementations instead.
        # Keep the UI quiet and switch to the local retrieval/summarization path.
        HAS_CHAIN_HELPERS = False

# Prompts / Messages come from langchain_core (should be present)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


# --- Helper utilities: safe LLM call and simple QA/summarization fallbacks ---
def _safe_call_llm(llm, messages_or_text):
    """Try common LangChain call patterns for chat models and return a string result.
    messages_or_text: either a list of `HumanMessage` or a plain string.
    """
    # Normalize to messages list
    if isinstance(messages_or_text, str):
        msgs = [HumanMessage(content=messages_or_text)]
    else:
        msgs = messages_or_text
    def _extract_text_from_result(res):
        if res is None:
            return None
        gens = getattr(res, "generations", None)
        if gens:
            try:
                return gens[0][0].text
            except Exception:
                try:
                    return gens[0][0].message.content
                except Exception:
                    pass
        if isinstance(res, dict):
            return res.get("output_text") or res.get("answer") or res.get("text")
        if hasattr(res, "choices"):
            try:
                return res.choices[0].text
            except Exception:
                pass
        if hasattr(res, "content"):
            return getattr(res, "content")
        return str(res)

    last_error = None

    # 1) Preferred: .generate
    if hasattr(llm, "generate"):
        try:
            res = llm.generate([msgs])
            txt = _extract_text_from_result(res)
            if txt:
                return txt
        except Exception as e:
            last_error = e
            logging.exception("llm.generate failed: %s", e)
            if _is_quota_error(e):
                raise e

    # 2) Try common alternate sync methods (predict_messages, predict, complete)
    for method_name in ("predict_messages", "predict", "complete", "call"):
        fn = getattr(llm, method_name, None)
        if callable(fn):
            try:
                # prefer message-style APIs when available
                arg = msgs if method_name.endswith("messages") or method_name == "call" else messages_or_text
                res = fn(arg)
                txt = _extract_text_from_result(res)
                if txt:
                    return txt
            except Exception as e:
                last_error = e
                logging.exception("llm.%s failed: %s", method_name, e)
                if _is_quota_error(e):
                    raise e

    # 3) If the object itself is callable (rare), try once more but handle failures gracefully
    if callable(llm):
        try:
            res = llm(msgs)
            txt = _extract_text_from_result(res)
            if txt:
                return txt
        except Exception as e:
            last_error = e
            logging.exception("Direct llm(...) call failed: %s", e)
            if _is_quota_error(e):
                raise e

    if last_error:
        raise last_error

    raise RuntimeError("LLM call failed: no compatible call method succeeded. Check logs for details.")

def _is_quota_error(exc):
    """Return True when an exception looks like a Gemini quota / rate limit error."""
    text = str(exc).lower()
    return (
        "resource_exhausted" in text
        or "quota exceeded" in text
        or "rate limit" in text
        or "429" in text
    )

def _tokenize_for_match(text):
    stop_words = {"what", "is", "the", "a", "an", "for", "of", "to", "in", "and", "or", "means", "meaning", "how", "why", "are", "do", "does", "did", "can", "could", "would", "should", "with", "on", "at", "by", "from", "about", "as", "into", "like", "through", "after", "over", "between", "out", "against", "during", "without", "before", "under", "around", "among", "that", "this", "these", "those", "it", "its", "they", "their"}
    return [token for token in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(token) > 1 and token not in stop_words]

def _extractive_answer_from_docs(question, docs, max_sentences=3):
    """Build a local answer from retrieved text without calling the LLM."""
    question_tokens = set(_tokenize_for_match(question))
    scored_sentences = []

    for doc in docs or []:
        meta = getattr(doc, "metadata", {}) or {}
        source_file = meta.get("source_file", "Unknown File")
        page = meta.get("page", "Unknown")
        text = getattr(doc, "page_content", "") or str(doc)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for i, sentence in enumerate(sentences):
            sentence_tokens = set(_tokenize_for_match(sentence))
            overlap = len(question_tokens & sentence_tokens)
            if overlap:
                # Add context (previous and next sentences if available)
                prev_s = sentences[i-1].strip() + " " if i > 0 else ""
                curr_s = sentence.strip()
                next_s = " " + sentences[i+1].strip() if i + 1 < len(sentences) else ""
                combined = f"{prev_s}**{curr_s}**{next_s}".strip()
                scored_sentences.append((overlap, combined, source_file, page))

    if not scored_sentences:
        fallback_sources = []
        for doc in (docs or [])[:max_sentences]:
            meta = getattr(doc, "metadata", {}) or {}
            source_file = meta.get("source_file", "Unknown File")
            page = meta.get("page", "Unknown")
            preview = (getattr(doc, "page_content", "") or str(doc))[:220].strip()
            fallback_sources.append(f"> {preview}...\n>\n> — *{source_file} (Page {page})*")
        if fallback_sources:
            return "### 📖 Local Extraction Results\nI couldn't find an exact match for your question. Here are the most relevant excerpts:\n\n" + "\n\n".join(fallback_sources)
        return "I couldn't find relevant text in the uploaded documents for that question."

    # Sort by overlap, break ties by keeping earlier found sentences
    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    
    # Deduplicate by content to avoid showing the exact same sentence multiple times
    seen_texts = set()
    top_results = []
    for overlap, combined, source_file, page in scored_sentences:
        if combined not in seen_texts:
            seen_texts.add(combined)
            top_results.append(f"> {combined}\n>\n> — *{source_file} (Page {page})*")
            if len(top_results) >= max_sentences:
                break
                
    return "### 📖 Local Extraction Results\nBased on your documents, here are the most relevant sections:\n\n" + "\n\n".join(top_results)

def _extractive_summary_from_docs(docs, max_chunks=6):
    """Build a simple local summary from the first relevant chunks without calling the LLM."""
    lines = []
    for doc in (docs or [])[:max_chunks]:
        meta = getattr(doc, "metadata", {}) or {}
        source_file = meta.get("source_file", "Unknown File")
        page = meta.get("page", "Unknown")
        preview = (getattr(doc, "page_content", "") or str(doc))[:260].strip()
        if preview:
            lines.append(f"> {preview}...\n>\n> — *{source_file} (Page {page})*")
    if not lines:
        return "Gemini quota is exhausted and no summary could be generated from the uploaded documents."
    return "### 📝 Local Extractive Summary\n*Gemini quota is exhausted, so here is a lightweight extractive summary from the uploaded documents:*\n\n" + "\n\n".join(lines)

def _simple_map_reduce_summarize(llm, docs, max_chunks=10):
    """Map-reduce summarization fallback: summarize chunks individually then combine."""
    summaries = []
    for i, d in enumerate(docs[:max_chunks]):
        prompt = (
            "Summarize the following document chunk in 2-4 concise sentences, focusing on key findings and actionable items:\n\n"
            + d.page_content
        )
        s = _safe_call_llm(llm, [HumanMessage(content=prompt)])
        summaries.append(s)

    combine_prompt = (
        "Combine the following chunk summaries into a single executive summary (4-6 sentences):\n\n" + "\n\n".join(summaries)
    )
    final = _safe_call_llm(llm, [HumanMessage(content=combine_prompt)])
    return final

def _expand_search_queries(llm, question, max_queries=4):
    """Generate short alternative search queries for broader retrieval coverage."""
    prompt = (
        "Generate " + str(max_queries - 1) + " short alternative search queries for this question. "
        "Return one query per line with no bullets, numbering, or extra text. Keep them concise and diverse.\n\n"
        f"Question: {question}"
    )
    try:
        raw = _safe_call_llm(llm, [HumanMessage(content=prompt)])
    except Exception:
        return [question]

    queries = [question]
    lower_queries = {question.lower()}
    for line in str(raw).splitlines():
        cleaned = line.strip().lstrip("-•0123456789. ").strip()
        if cleaned and cleaned.lower() not in lower_queries:
            queries.append(cleaned)
            lower_queries.add(cleaned.lower())
        if len(queries) >= max_queries:
            break
    return queries

def _dedupe_docs(docs):
    seen = set()
    unique = []
    for doc in docs:
        meta = getattr(doc, "metadata", {}) or {}
        key = (
            meta.get("source_file", ""),
            meta.get("page", ""),
            doc.page_content[:240] if hasattr(doc, "page_content") else str(doc)[:240],
        )
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique

def _sort_docs_for_display(docs):
    """Sort docs by source file, page, then chunk text so source lists look consistent."""
    def sort_key(doc):
        meta = getattr(doc, "metadata", {}) or {}
        source_file = str(meta.get("source_file", "Unknown File")).lower()
        page = meta.get("page", 10**9)
        try:
            page = int(page)
        except Exception:
            page = 10**9
        chunk_index = meta.get("chunk", meta.get("chunk_id", 10**9))
        try:
            chunk_index = int(chunk_index)
        except Exception:
            chunk_index = 10**9
        preview = (doc.page_content[:80] if hasattr(doc, "page_content") else str(doc)[:80]).lower()
        return (source_file, page, chunk_index, preview)

    return sorted(docs or [], key=sort_key)

def _group_docs_by_source(docs):
    """Group docs by source file so the source list stays readable and stable."""
    grouped = {}
    for doc in _sort_docs_for_display(docs):
        meta = getattr(doc, "metadata", {}) or {}
        source_file = meta.get("source_file", "Unknown File")
        grouped.setdefault(source_file, []).append(doc)
    return grouped

def _render_sources(expander_title, docs, preview_chars=260):
    """Render sources in a grouped, consistent layout."""
    if not docs:
        return

    grouped = _group_docs_by_source(docs)
    with st.expander(expander_title):
        for source_file, source_docs in grouped.items():
            st.markdown(f"**{source_file}**")
            for idx, doc in enumerate(source_docs, start=1):
                meta = getattr(doc, "metadata", {}) or {}
                page = meta.get("page", "Unknown")
                chunk_index = meta.get("chunk", meta.get("chunk_id", idx))
                st.caption(f"Page {page} | Chunk {chunk_index}")
                preview = doc.page_content[:preview_chars] if hasattr(doc, "page_content") else str(doc)[:preview_chars]
                st.caption(f'"{preview}..."')
            st.divider()

def _chat_history_export_payload(messages):
    """Return a normalized export payload that includes roles, content, and sources."""
    payload = []
    for msg in messages or []:
        payload.append({
            "role": msg.get("role", "assistant"),
            "content": msg.get("content", ""),
            "sources": [
                {
                    "source_file": (doc.metadata.get("source_file", "Unknown File") if hasattr(doc, "metadata") else "Unknown File"),
                    "page": (doc.metadata.get("page", "Unknown") if hasattr(doc, "metadata") else "Unknown"),
                    "preview": (doc.page_content[:220] if hasattr(doc, "page_content") else str(doc)[:220]),
                }
                for doc in (msg.get("sources") or [])
            ],
        })
    return payload

def _format_chat_export(messages, export_format):
    """Export chat in txt, md, json, or csv formats."""
    payload = _chat_history_export_payload(messages)
    export_format = (export_format or "txt").lower()

    if export_format == "json":
        return json.dumps(payload, indent=2, ensure_ascii=False)

    if export_format == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["role", "content", "sources"])
        for item in payload:
            sources_text = " | ".join(
                f"{src['source_file']} (Page {src['page']})" for src in item["sources"]
            )
            writer.writerow([item["role"], item["content"], sources_text])
        return buffer.getvalue()

    if export_format == "md":
        lines = ["# DocuMind Chat History", ""]
        for item in payload:
            speaker = "User" if item["role"] == "user" else "Assistant"
            lines.append(f"## {speaker}")
            lines.append(item["content"])
            if item["sources"]:
                lines.append("")
                lines.append("**Sources:**")
                for src in item["sources"]:
                    lines.append(f"- {src['source_file']} (Page {src['page']})")
                    lines.append(f"  - {src['preview']}...")
            lines.append("")
        return "\n".join(lines)

    lines = []
    for item in payload:
        speaker = "User" if item["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {item['content']}")
        if item["sources"]:
            lines.append("Sources:")
            for src in item["sources"]:
                lines.append(f"- {src['source_file']} (Page {src['page']})")
        lines.append("")
    return "\n".join(lines)

def _clear_chat_history():
    """Reset chat history and force Streamlit to refresh the visible UI."""
    st.session_state.chat_history = []
    st.session_state.display_messages = []
    st.rerun()

def _simple_qa_with_retriever(llm, vector_store, question, k=4):
    """Fallback QA: retrieve multiple related chunks across all PDFs, then ask the LLM with combined context."""
    docs = []
    lower_question = question.lower().strip()
    is_definition_question = (
        lower_question.startswith("what is ")
        or lower_question.startswith("what's ")
        or lower_question.startswith("what does ")
        or lower_question.endswith(" means")
        or lower_question.endswith(" meaning")
        or len(lower_question.split()) <= 4
    )
    wants_contextual_definition = is_definition_question and (
        lower_question.startswith("what is ")
        or lower_question.startswith("what's ")
        or lower_question.endswith(" means")
        or lower_question.endswith(" meaning")
    )

    queries = [question]
    if not is_definition_question:
        queries = _expand_search_queries(llm, question, max_queries=4)

    search_k = max(k * 3, 8)

    for q in queries:
        try:
            if hasattr(vector_store, "similarity_search"):
                docs.extend(vector_store.similarity_search(q, k=search_k))
        except Exception:
            pass

    if not docs:
        try:
            if hasattr(vector_store, "as_retriever"):
                retriever = vector_store.as_retriever(search_kwargs={"k": search_k})
                if hasattr(retriever, "get_relevant_documents"):
                    docs = retriever.get_relevant_documents(question)
        except Exception:
            docs = []

    docs = _dedupe_docs(docs)
    docs = docs[:search_k]

    context_parts = []
    for idx, d in enumerate(docs, start=1):
        meta = getattr(d, "metadata", {}) or {}
        source_file = meta.get("source_file", "Unknown File")
        page = meta.get("page", "Unknown")
        chunk_text = d.page_content if hasattr(d, "page_content") else str(d)
        context_parts.append(
            f"[Chunk {idx}] Source: {source_file} | Page: {page}\n{chunk_text}"
        )

    context = "\n\n---\n\n".join(context_parts)
    if not context:
        context = "No context was retrieved from the documents."

    system_prompt = (
        "You are an expert document analysis assistant. Answer using only the provided context. "
        "Do not invent facts, and do not add unrelated background knowledge. "
        "If the user asks a short definition question, give a direct definition first, then add one short sentence with relevant supporting context from the same or nearby chunks if available. "
        "If the evidence does not support the answer, say that the documents do not clearly state it. "
        "Keep the answer concise but informative, usually 2 to 4 sentences. Cite the relevant PDFs by name when possible.\n\nContext:\n" + context
    )
    if wants_contextual_definition:
        final_prompt = (
            system_prompt
            + "\n\nQuestion: "
            + question
            + "\n\nReturn: 1) the direct definition, 2) one short nearby supporting detail from the documents, and 3) the source file names if possible."
        )
    elif is_definition_question:
        final_prompt = system_prompt + "\n\nQuestion: " + question + "\n\nReturn a direct, evidence-based definition first."
    else:
        final_prompt = system_prompt + "\n\nQuestion: " + question + "\n\nSynthesize the answer from the most relevant chunks and include nearby context."
    answer = _safe_call_llm(llm, [HumanMessage(content=final_prompt)])
    return answer, docs


import logging
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

# Enable memory caching so identical questions are answered instantly (0 API calls)
set_llm_cache(InMemoryCache())

# Load environment variables
load_dotenv()

# Header was already drawn at the top of this file, before the slow imports.
_boot_status.empty()
# Check for API Key
if not os.environ.get("GOOGLE_API_KEY"):
    st.error("⚠️ GOOGLE_API_KEY is missing. Please add your Gemini API key to a `.env` file.")
    st.stop()

# --- Initialize Session States ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []
if "raw_docs" not in st.session_state:
    st.session_state.raw_docs = [] # Used for Map-Reduce Summarization
if "vector_db_info" not in st.session_state:
    st.session_state.vector_db_info = None
if "llm_quota_exhausted" not in st.session_state:
    st.session_state.llm_quota_exhausted = False

# --- Sidebar: Configuration & Upload ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    st.subheader("RAG Parameters")
    chunk_size = st.slider("Chunk Size", min_value=100, max_value=2000, value=800, step=100)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=500, value=150, step=50)
    k_retrieval = st.slider("Retrieval Count (k)", min_value=1, max_value=10, value=4)
    temperature = st.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    with st.expander("How these settings help"):
        st.caption("Chunk Size and Chunk Overlap change how the PDFs are split before indexing. Smaller chunks can improve precision; larger chunks keep more surrounding context.")
        st.caption("Retrieval Count (k) controls how many chunks are brought back for each question. Higher values usually improve coverage across multiple PDFs.")
        st.caption("LLM Temperature controls generation style. Lower values are more deterministic; higher values are more varied.")
    
    st.divider()
    
    st.header("📄 Document Upload")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

    if st.session_state.vector_db_info:
        st.subheader("Vector DB")
        st.caption(f"Type: {st.session_state.vector_db_info['type']}")
        st.caption(
            f"Files: {st.session_state.vector_db_info['files']} | Documents: {st.session_state.vector_db_info['documents']} | Chunks: {st.session_state.vector_db_info['chunks']}"
        )
    
    if uploaded_files and st.button("Process Documents"):
        with st.spinner("Processing documents (Extracting, Chunking, Embedding)..."):
            all_splits = []
            raw_docs = []
            
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                    temp_file.write(uploaded_file.read())
                    temp_file_path = temp_file.name
                
                try:
                    loader = PyPDFLoader(temp_file_path)
                    docs = loader.load()
                    
                    for doc in docs:
                        doc.metadata["source_file"] = uploaded_file.name
                        
                    raw_docs.extend(docs) # Store raw docs for summarization
                        
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap
                    )
                    splits = text_splitter.split_documents(docs)
                    all_splits.extend(splits)
                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {e}")
                finally:
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                        
            if all_splits:
                st.info(f"Extracted {len(all_splits)} chunks across {len(uploaded_files)} document(s).")
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                
                if st.session_state.vector_store:
                     st.session_state.vector_store = None
                     
                vector_store = Chroma.from_documents(documents=all_splits, embedding=embeddings)
                st.session_state.vector_store = vector_store
                st.session_state.raw_docs = raw_docs
                st.session_state.chat_history = []
                st.session_state.display_messages = []
                st.session_state.vector_db_info = {
                    "type": "Chroma",
                    "documents": len(raw_docs),
                    "chunks": len(all_splits),
                    "files": len(uploaded_files),
                }
                st.success("Documents processed and ready!")
            else:
                st.warning("No text could be extracted from the uploaded files.")

    st.divider()
    
    # Export Chat Feature
    st.subheader("💾 Chat Export")
    export_format = st.selectbox("Export format", ["txt", "md", "json", "csv"], index=0)
    export_ready = bool(st.session_state.display_messages)
    export_data = _format_chat_export(st.session_state.display_messages, export_format) if export_ready else ""
    export_mime = {
        "txt": "text/plain",
        "md": "text/markdown",
        "json": "application/json",
        "csv": "text/csv",
    }[export_format]
    export_name = f"documind_chat_history.{export_format}"

    st.download_button(
        label="💾 Export Chat History",
        data=export_data,
        file_name=export_name,
        mime=export_mime,
        disabled=not export_ready,
    )

    st.button(
        "🗑️ Clear Chat History",
        disabled=not export_ready,
        on_click=_clear_chat_history,
    )

# --- Main Interface ---
if st.session_state.vector_store:
    
    # Enterprise Feature: Map-Reduce Summarization
    with st.expander("Generate Executive Summary (Map-Reduce)"):
        st.write("This feature uses a **Map-Reduce chain** to summarize large documents that don't fit into the LLM's context window. It summarizes each chunk individually and then combines them.")
        if st.button("Generate Summary"):
            with st.spinner("Executing Map-Reduce Summarization... This may take a minute for large documents."):
                try:
                    summary_llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=0.2)
                    # Use a text splitter specifically for the summarization to avoid huge raw pages
                    summarize_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
                    summary_docs = summarize_splitter.split_documents(st.session_state.raw_docs)
                    
                    # For free tier API, limit to first 4 chunks to ensure fast response and avoid rate limits
                    if len(summary_docs) > 4:
                        st.warning("Optimized Mode: Summarizing the first 4 chunks to ensure high-speed generation and avoid API limits.")
                        summary_docs = summary_docs[:4]

                    if getattr(st.session_state, "llm_quota_exhausted", False):
                        summary_text = _extractive_summary_from_docs(summary_docs, max_chunks=10)
                    elif HAS_CHAIN_HELPERS:
                        try:
                            chain = load_summarize_chain(summary_llm, chain_type="map_reduce")
                            summary = chain.invoke({"input_documents": summary_docs})
                            summary_text = summary.get('output_text') if isinstance(summary, dict) else str(summary)
                        except Exception as e_chain:
                            if _is_quota_error(e_chain):
                                st.session_state.llm_quota_exhausted = True
                                st.warning("Gemini quota was hit. Falling back to local extractive summary for this request.")
                                summary_text = _extractive_summary_from_docs(summary_docs, max_chunks=4)
                            else:
                                raise
                    else:
                        # Fallback: simple map-reduce summarization implemented locally
                        summary_text = _simple_map_reduce_summarize(summary_llm, summary_docs, max_chunks=10)

                    st.success("Summary Generated Successfully!")
                    st.markdown(f"**Executive Summary:**\n\n{summary_text}")
                except Exception as e:
                    if _is_quota_error(e):
                        st.session_state.llm_quota_exhausted = True
                        st.warning("Gemini quota was hit. Falling back to local extractive summary for this request.")
                        summary_text = _extractive_summary_from_docs(summary_docs, max_chunks=4)
                        st.success("Summary Generated Successfully!")
                        st.markdown(f"**Executive Summary:**\n\n{summary_text}")
                    else:
                        st.error(f"Failed to generate summary: {e}")
                    
    st.divider()

    # Display existing chat history
    for message in st.session_state.display_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources"):
                    for i, doc in enumerate(message["sources"]):
                        source_file = doc.metadata.get('source_file', 'Unknown File')
                        page = doc.metadata.get('page', 'Unknown')
                        st.markdown(f"**Source {i+1}: {source_file} (Page {page})**")
                        st.caption(f'"{doc.page_content[:200]}..."')
    
    # Chat Input
    if user_question := st.chat_input("Ask a question about your documents..."):
        with st.chat_message("user"):
            st.markdown(user_question)
            
        st.session_state.display_messages.append({"role": "user", "content": user_question})
        
        with st.chat_message("assistant"):
            with st.spinner("Expanding Query & Searching (Multi-Query Retrieval)..."):
                try:
                    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", temperature=temperature)

                    if getattr(st.session_state, "llm_quota_exhausted", False):
                        fallback_docs = st.session_state.vector_store.similarity_search(user_question, k=max(k_retrieval * 3, 8))
                        answer = _extractive_answer_from_docs(user_question, fallback_docs)
                        sources = fallback_docs
                        st.session_state.display_messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                        st.session_state.chat_history.extend([
                            HumanMessage(content=user_question),
                            AIMessage(content=answer),
                        ])
                        st.markdown(answer)
                        st.warning("Gemini quota is exhausted, so the answer above came from document text without model generation.")
                        _render_sources("📚 View Sources (Quota Fallback)", fallback_docs)
                    elif HAS_CHAIN_HELPERS and MultiQueryRetriever is not None:
                        base_retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": k_retrieval})
                        answer = None
                        sources = None

                        try:
                            advanced_retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)

                            system_prompt = (
                                "You are an expert document analysis assistant. "
                                "Use the following pieces of retrieved context to answer "
                                "the user's question accurately. "
                                "If you don't know the answer, just say that you don't know. "
                                "Synthesize information from multiple sources if necessary.\n\n"
                                "Context:\n{context}"
                            )
                            qa_prompt = ChatPromptTemplate.from_messages([
                                ("system", system_prompt),
                                MessagesPlaceholder("chat_history"),
                                ("human", "{input}"),
                            ])

                            question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
                            rag_chain = create_retrieval_chain(advanced_retriever, question_answer_chain)

                            response = rag_chain.invoke({
                                "input": user_question,
                                "chat_history": st.session_state.chat_history,
                            })

                            if isinstance(response, dict):
                                answer = response.get("answer") or response.get("output_text") or str(response)
                                sources = response.get("context") or response.get("source_documents") or None
                            else:
                                answer = str(response)
                                sources = None

                        except Exception as e_mqr:
                            logging.exception("MultiQueryRetriever chain failed, falling back to simple retriever: %s", e_mqr)
                            if _is_quota_error(e_mqr):
                                st.session_state.llm_quota_exhausted = True
                                fallback_docs = st.session_state.vector_store.similarity_search(user_question, k=max(k_retrieval * 3, 8))
                                answer = _extractive_answer_from_docs(user_question, fallback_docs)
                                sources = fallback_docs
                            else:
                                try:
                                    answer, sources = _simple_qa_with_retriever(llm, st.session_state.vector_store, user_question, k=k_retrieval)
                                except Exception as e_simple:
                                    st.error("Advanced retrieval failed and fallback retrieval also errored. See logs for details.")
                                    answer = "I'm sorry — I couldn't retrieve relevant information from the documents right now."
                                    sources = []

                        st.session_state.chat_history.extend([
                            HumanMessage(content=user_question),
                            AIMessage(content=answer),
                        ])

                        st.markdown(answer)
                        _render_sources("📚 View Sources (Combined from Multi-Query)", sources)

                        st.session_state.display_messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    else:
                        # Fallback: simple retrieval + LLM generation
                        answer, sources = _simple_qa_with_retriever(llm, st.session_state.vector_store, user_question, k=k_retrieval)

                        st.session_state.chat_history.extend([
                            HumanMessage(content=user_question),
                            AIMessage(content=answer),
                        ])

                        st.markdown(answer)

                        _render_sources("📚 View Sources (Fallback)", sources)

                        st.session_state.display_messages.append({
                            "role": "assistant", 
                            "content": answer,
                            "sources": sources
                        })

                except Exception as e:
                    if _is_quota_error(e):
                        st.session_state.llm_quota_exhausted = True
                        fallback_docs = st.session_state.vector_store.similarity_search(user_question, k=max(k_retrieval * 3, 8))
                        answer = _extractive_answer_from_docs(user_question, fallback_docs)
                        sources = fallback_docs
                        st.session_state.chat_history.extend([
                            HumanMessage(content=user_question),
                            AIMessage(content=answer),
                        ])
                        st.markdown(answer)
                        st.warning("Gemini quota was hit during this request. The answer above came from document text without model generation.")
                        _render_sources("📚 View Sources (Quota Fallback)", sources)
                        st.session_state.display_messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    else:
                        st.error(f"Failed to generate answer: {e}")
else:
    st.info("👈 Please upload and process one or more PDF documents in the sidebar to start.")
    st.markdown("""
    ### Features included in this build:
    - **Multi-Query Retrieval:** The AI automatically writes 3 alternative versions of your question and searches the database for all of them, drastically improving retrieval accuracy.
    - **Map-Reduce Summarization:** Can process massive documents by summarizing them chunk-by-chunk and aggregating the results to bypass context window limits.
    - **Conversational Memory:** AI remembers chat history for follow-up questions.
    - **NotebookLM Citations:** Click 'View Sources' on any answer to see exact page numbers and quotes used.
    """)
