from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from langchain.prompts import ChatPromptTemplate
from langchain_core.documents import Document


TRIAD_EVAL_PROMPT = ChatPromptTemplate.from_template(
    """
Evaluate this retrieval-augmented answer using the RAG triad.

Score each metric from 1 to 5:
- context_relevance: retrieved context is relevant to the question.
- groundedness: answer claims are supported by the retrieved context.
- answer_relevance: answer directly addresses the question.

Return only valid JSON with this exact shape:
{{
  "context_relevance": {{"score": 1, "reason": "short reason"}},
  "groundedness": {{"score": 1, "reason": "short reason"}},
  "answer_relevance": {{"score": 1, "reason": "short reason"}}
}}

Question:
{question}

Retrieved context:
{context}

Answer:
{answer}
"""
)


@dataclass(frozen=True)
class RagTriadScores:
    context_relevance: int
    groundedness: int
    answer_relevance: int
    context_relevance_reason: str
    groundedness_reason: str
    answer_relevance_reason: str

    @property
    def average_score(self) -> float:
        return round(
            (self.context_relevance + self.groundedness + self.answer_relevance) / 3,
            2,
        )


def format_context(docs: Iterable[Document], max_chars: int = 6000) -> str:
    context_parts = []
    used_chars = 0

    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        content = " ".join(doc.page_content.split())
        part = f"[{index}] Source: {source}\n{content}"
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        context_parts.append(part[:remaining])
        used_chars += len(part)

    return "\n\n".join(context_parts)


def _score_from_payload(payload: dict, metric: str) -> tuple[int, str]:
    metric_payload = payload.get(metric, {})
    score = metric_payload.get("score", 1)
    try:
        score = int(score)
    except (TypeError, ValueError):
        score = 1
    score = min(5, max(1, score))
    reason = str(metric_payload.get("reason", "No reason returned.")).strip()
    return score, reason


def parse_triad_scores(raw_json: str) -> RagTriadScores:
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        payload = {}

    context_score, context_reason = _score_from_payload(payload, "context_relevance")
    grounded_score, grounded_reason = _score_from_payload(payload, "groundedness")
    answer_score, answer_reason = _score_from_payload(payload, "answer_relevance")

    return RagTriadScores(
        context_relevance=context_score,
        groundedness=grounded_score,
        answer_relevance=answer_score,
        context_relevance_reason=context_reason,
        groundedness_reason=grounded_reason,
        answer_relevance_reason=answer_reason,
    )


def evaluate_rag_triad(question: str, docs: list[Document], answer: str, llm) -> RagTriadScores:
    response = llm.invoke(
        TRIAD_EVAL_PROMPT.format_messages(
            question=question,
            context=format_context(docs),
            answer=answer,
        )
    )
    return parse_triad_scores(response.content)
