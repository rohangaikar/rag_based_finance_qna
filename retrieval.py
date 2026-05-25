from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document


REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """
Rewrite the user's question into a concise search query for retrieving relevant
financial filing/report passages.

Rules:
- Preserve company names, ticker symbols, years, fiscal periods, metrics, and accounting terms.
- Expand vague wording only when it helps retrieval.
- Do not answer the question.
- Return only the rewritten search query.

Question:
{question}
"""
)


RERANK_PROMPT = ChatPromptTemplate.from_template(
    """
You are ranking retrieved financial filing excerpts for relevance to a user question.

Return only the numbers of the most relevant excerpts, ordered from best to worst.
Use a comma-separated list like: 3, 1, 5

Question:
{question}

Excerpts:
{candidates}
"""
)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    rewritten_query: str
    docs: list[Document]


def rewrite_query(question: str, llm) -> str:
    response = llm.invoke(REWRITE_PROMPT.format_messages(question=question))
    rewritten = response.content.strip().strip('"')
    return rewritten or question


def format_docs_for_rerank(docs: Iterable[Document], max_chars: int = 900) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        content = " ".join(doc.page_content.split())
        formatted.append(f"{index}. Source: {source}\nExcerpt: {content[:max_chars]}")
    return "\n\n".join(formatted)


def parse_rerank_order(raw_order: str, doc_count: int) -> list[int]:
    ordered_indexes = []
    for token in raw_order.replace("\n", ",").split(","):
        token = token.strip()
        if not token.isdigit():
            continue
        index = int(token) - 1
        if 0 <= index < doc_count and index not in ordered_indexes:
            ordered_indexes.append(index)
    return ordered_indexes


def rerank_docs(question: str, docs: list[Document], llm, top_k: int) -> list[Document]:
    if not docs:
        return []

    response = llm.invoke(
        RERANK_PROMPT.format_messages(
            question=question,
            candidates=format_docs_for_rerank(docs),
        )
    )
    ordered_indexes = parse_rerank_order(response.content, len(docs))
    ordered_docs = [docs[index] for index in ordered_indexes]

    # Keep any unranked candidates in their original vector-search order.
    ordered_docs.extend(doc for index, doc in enumerate(docs) if index not in ordered_indexes)
    return ordered_docs[:top_k]


def retrieve_documents(
    question: str,
    vectorstore,
    llm,
    *,
    top_k: int = 5,
    candidate_k: int = 15,
    use_query_rewriting: bool = True,
    use_reranking: bool = False,
) -> RetrievalResult:
    rewritten_query = rewrite_query(question, llm) if use_query_rewriting else question
    candidate_count = max(candidate_k, top_k)
    candidates = vectorstore.similarity_search(rewritten_query, k=candidate_count)

    if use_reranking:
        docs = rerank_docs(question, candidates, llm, top_k)
    else:
        docs = candidates[:top_k]

    return RetrievalResult(
        query=question,
        rewritten_query=rewritten_query,
        docs=docs,
    )
