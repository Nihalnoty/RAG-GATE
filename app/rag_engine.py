"""Standalone lightweight RAG pipeline for the CloudScale API knowledge base."""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "app" / "knowledge_base.md"
ENV_PATH = PROJECT_ROOT / ".env"

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "openai/gpt-oss-20b"
TEMPERATURE = 0.2

SYSTEM_PROMPT = (
    "You are a helpful assistant for CloudScale API. "
    "Answer the user's question ONLY using the provided context. "
    "If the requested information is not explicitly stated in the context, "
    "clearly state that the documentation does not contain that information. "
    "Never guess, assume, or invent policies. "
    "Do NOT start with apologies like 'I'm sorry'. "
    "State facts and refusals directly and concisely."
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "this",
        "to",
        "up",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_client: OpenAI | None = None
_chunks_cache: list[str] | None = None


def _get_client() -> OpenAI:
    """Return a cached OpenAI-compatible Groq client configured from .env."""
    global _client
    if _client is not None:
        return _client

    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to .env or your environment."
        )

    _client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _client


def load_chunks(kb_path: Path = KNOWLEDGE_BASE_PATH) -> list[str]:
    """Split the markdown knowledge base into section-level chunks."""
    text = kb_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    # Split on level-2 markdown headings while preserving each heading with its body.
    sections = re.split(r"(?m)(?=^##\s+)", text)
    chunks = [section.strip() for section in sections if section.strip()]

    # Fallback to paragraph blocks if no ## headings are present.
    if len(chunks) <= 1:
        chunks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    return chunks


def _get_chunks() -> list[str]:
    global _chunks_cache
    if _chunks_cache is None:
        _chunks_cache = load_chunks()
    return _chunks_cache


def _tokenize(text: str) -> list[str]:
    """Tokenize text into normalized, stopword-filtered terms for TF-IDF."""
    # Remove commas inside numbers (e.g., "5,000" -> "5000") so numeric queries match.
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        # Light plural normalization so terms like "credits"/"credit" align.
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


def _compute_tfidf_vectors(docs: list[str]) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Build L2-normalized TF-IDF vectors and IDF weights for documents."""
    n_docs = len(docs)
    tokenized = [_tokenize(doc) for doc in docs]

    df: Counter[str] = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    idf = {
        term: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for term, freq in df.items()
    }

    vectors: list[dict[str, float]] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        total = len(tokens) or 1
        vec = {term: (count / total) * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm > 0:
            vec = {term: val / norm for term, val in vec.items()}
        vectors.append(vec)

    return vectors, idf


def retrieve(query: str, top_k: int = 2) -> list[str]:
    """Retrieve the top-k most relevant knowledge base chunks using TF-IDF cosine similarity."""
    if top_k <= 0:
        return []

    chunks = _get_chunks()
    if not chunks:
        return []

    doc_vectors, idf = _compute_tfidf_vectors(chunks)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return chunks[:top_k]

    query_tf = Counter(query_tokens)
    q_total = len(query_tokens)
    query_vec: dict[str, float] = {}
    for term, count in query_tf.items():
        if term in idf:
            query_vec[term] = (count / q_total) * idf[term]

    q_norm = math.sqrt(sum(val * val for val in query_vec.values()))
    if q_norm > 0:
        query_vec = {term: val / q_norm for term, val in query_vec.items()}

    scored: list[tuple[float, int, str]] = []
    query_token_set = set(query_tokens)
    for idx, (chunk, doc_vec) in enumerate(zip(chunks, doc_vectors)):
        cosine = sum(val * doc_vec.get(term, 0.0) for term, val in query_vec.items())
        # Tiny deterministic overlap tie-breaker for very short queries.
        doc_token_set = set(_tokenize(chunk))
        overlap = len(query_token_set & doc_token_set) / (len(query_token_set) or 1)
        score = cosine + 0.01 * overlap
        scored.append((score, -idx, chunk))

    scored.sort(reverse=True)
    return [chunk for _, _, chunk in scored[:top_k]]


def answer_question(question: str, top_k: int = 2) -> dict:
    """Answer a question using retrieved knowledge base context and Groq."""
    start = time.perf_counter()

    retrieval_context = retrieve(question, top_k=top_k)
    context_block = "\n\n---\n\n".join(retrieval_context)

    user_message = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}"
    )

    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer = (response.choices[0].message.content or "").strip()
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return {
        "answer": answer,
        "retrieval_context": retrieval_context,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    sample_q = "How much does the Pro plan cost per month?"
    result = answer_question(sample_q)
    print(f"Question: {sample_q}")
    print(f"Answer: {result['answer']}")
    print(f"Latency: {result['latency_ms']} ms")
    print(f"Retrieved chunks: {len(result['retrieval_context'])}")
