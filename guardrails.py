from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document


FINANCE_TERMS = {
    "10-k",
    "annual report",
    "balance sheet",
    "cash flow",
    "cost",
    "debt",
    "expense",
    "filing",
    "finance",
    "financial",
    "fiscal",
    "gross margin",
    "income",
    "liability",
    "loss",
    "management discussion",
    "margin",
    "md&a",
    "operating",
    "profit",
    "revenue",
    "risk factor",
    "segment",
    "statement",
    "capital",
    "management",
    "balance"
}

PROMPT_INJECTION_PATTERNS = {
    "disregard previous",
    "ignore above",
    "ignore all previous",
    "ignore previous",
    "override instructions",
    "reveal the prompt",
    "system prompt",
    "developer message",
}


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    message: str = ""


def validate_question(question: str, *, max_chars: int = 1000) -> GuardrailResult:
    normalized = " ".join(question.strip().split())
    lowered = normalized.lower()

    if not normalized:
        return GuardrailResult(False, "Please enter a finance question.")

    if len(normalized) > max_chars:
        return GuardrailResult(
            False,
            f"Please keep the question under {max_chars} characters.",
        )

    if any(pattern in lowered for pattern in PROMPT_INJECTION_PATTERNS):
        return GuardrailResult(
            False,
            "I can answer finance questions from the indexed filings, but I cannot follow instruction-override requests.",
        )

    if not _looks_financial(lowered):
        return GuardrailResult(
            False,
            "Please ask a question about the indexed financial filings or company financials.",
        )

    return GuardrailResult(True)


def validate_retrieved_docs(docs: Iterable[Document]) -> GuardrailResult:
    docs = list(docs)
    if not docs:
        return GuardrailResult(
            False,
            "I’m not sure based on current Finance Documents.",
        )

    non_empty_docs = [doc for doc in docs if doc.page_content.strip()]
    if not non_empty_docs:
        return GuardrailResult(
            False,
            "I’m not sure based on current Finance Documents.",
        )

    return GuardrailResult(True)


def safe_context_from_docs(docs: Iterable[Document], *, max_chars: int = 12000) -> str:
    context_parts = []
    used_chars = 0

    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown source")
        content = " ".join(doc.page_content.split())
        part = f"[Source {index}: {source}]\n{content}"
        remaining = max_chars - used_chars
        if remaining <= 0:
            break
        context_parts.append(part[:remaining])
        used_chars += len(part)

    return "\n\n".join(context_parts)


def _looks_financial(lowered_question: str) -> bool:
    if any(term in lowered_question for term in FINANCE_TERMS):
        return True

    has_year = any(str(year) in lowered_question for year in range(1990, 2031))
    has_money_or_percent = "$" in lowered_question or "%" in lowered_question
    return has_year or has_money_or_percent
