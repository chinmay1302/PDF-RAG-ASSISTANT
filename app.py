import os

import faiss
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

# Check the model name in your Groq console if this one stops working.
MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 1000   # characters per chunk
OVERLAP = 200       # characters shared between neighbouring chunks
TOP_K = 4           # how many chunks we send to the LLM

SYSTEM_PROMPT = (
    "You answer questions about a PDF document. Use only the context provided. "
    "If the answer is not in the context, say you could not find it in the document. "
    "Keep answers clear and concise."
)

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")


@st.cache_resource
def load_embedder():
    # Small local model. Downloads once, then runs offline and free.
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        st.error("GROQ_API_KEY is missing. Add it to a .env file and restart.")
        st.stop()
    return Groq(api_key=key)


def chunk_pdf(file_bytes):
    """Split each page into overlapping chunks and remember the page number."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text().strip()
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"text": piece, "page": page_num})
            start += CHUNK_SIZE - OVERLAP
    return chunks


def build_index(chunks, embedder):
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on normalized vectors
    index.add(np.array(vectors, dtype="float32"))
    return index


def retrieve(question, index, chunks, embedder):
    q = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.array(q, dtype="float32"), TOP_K)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def ask_llm(client, question, hits, history):
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c, _ in hits)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-6:]  # a little memory for follow-up questions
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    )
    resp = client.chat.completions.create(
        model=MODEL, messages=messages, temperature=0.2
    )
    return resp.choices[0].message.content


embedder = load_embedder()
client = load_client()

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    # Only re-index when a new file shows up.
    if st.session_state.get("file_name") != uploaded.name:
        with st.spinner("Reading and indexing your PDF..."):
            chunks = chunk_pdf(uploaded.getvalue())
            if not chunks:
                st.error("No text found. This PDF may be scanned images.")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.index = build_index(chunks, embedder)
            st.session_state.file_name = uploaded.name
            st.session_state.messages = []
        st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

    # Show past messages
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("Sources"):
                    for page, text in m["sources"]:
                        st.markdown(f"**Page {page}**")
                        st.caption(text[:400] + "...")

    question = st.chat_input("Ask something about the PDF")
    if question:
        with st.chat_message("user"):
            st.markdown(question)

        hits = retrieve(
            question, st.session_state.index, st.session_state.chunks, embedder
        )
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = ask_llm(client, question, hits, history)
                except Exception as e:
                    answer = f"Something went wrong calling the model: {e}"
            st.markdown(answer)
            sources = [(c["page"], c["text"]) for c, _ in hits]
            with st.expander("Sources"):
                for page, text in sources:
                    st.markdown(f"**Page {page}**")
                    st.caption(text[:400] + "...")

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
else:
    st.info("Upload a PDF to get started.")
