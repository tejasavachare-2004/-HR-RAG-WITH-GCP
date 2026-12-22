"""11 · tools — wrap retrieve (08) + re-rank (10) as one tool the agent calls.

Retriever-as-tool: wide retrieval -> re-rank -> narrow, cited result.

create_guarded_search_tool(): the default — plus the scope guardrail
(category allow-list + post-rerank relevance floor, see config's
HR_POLICY_CATEGORIES / RELEVANCE_THRESHOLD). Explicit leave and holiday
queries narrow to their policy categories; unclassified chunks are admitted
only when their text has a recognized HR policy section heading.
Every real path uses this.

create_search_tool(): the plain tool — no category filter, no relevance
gate. Kept only for the red-team plain baseline (build_plain_assistant).
"""

import re

from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from hr_assistant import config
from hr_assistant.reranker import rerank, rerank_with_scores
from hr_assistant.vector_store import get_retriever
from hr_assistant.ingestion import active_documents

NOT_FOUND_SENTINEL = "NOT_FOUND: no relevant HR policy content matched this question."

_LEAVE_QUERY = re.compile(
    r"\b(?:annual(?:\s+paid)?|paid\s+annual|sick|casual|unpaid)\s+leaves?\b"
    r"|\bleave\s+(?:days?|balance|entitlement|policy)\b",
    re.IGNORECASE,
)
_HOLIDAY_QUERY = re.compile(
    r"\b(?:public|floating|company|observed)\s+holidays?\b"
    r"|\bholidays?\s+(?:calendar|policy)\b"
    r"|\bholidays?\b",
    re.IGNORECASE,
)
_UNKNOWN_CATEGORY_HEADINGS = {
    "Leave": re.compile(
        r"^(?:annual(?:\s+paid)?\s+leaves?|paid\s+annual\s+leaves?|"
        r"sick\s+leave|casual\s+leave|unpaid\s+leave|leave\s+policy)$",
        re.IGNORECASE,
    ),
    "Holidays": re.compile(
        r"^(?:public\s+holidays?|floating\s+holidays?|holidays?\s+policy)$",
        re.IGNORECASE,
    ),
    "Work From Home": re.compile(
        r"^(?:work\s+from\s+home|wfh)(?:\s+policy)?$",
        re.IGNORECASE,
    ),
    "Probation": re.compile(r"^probation(?:\s+policy)?$", re.IGNORECASE),
    "Notice Period": re.compile(r"^notice\s+period(?:\s+policy)?$", re.IGNORECASE),
    "Reimbursement": re.compile(
        r"^(?:reimbursement|expense\s+reimbursement)(?:\s+policy)?$",
        re.IGNORECASE,
    ),
    "Code of Conduct": re.compile(
        r"^code\s+of\s+conduct(?:\s+policy)?$",
        re.IGNORECASE,
    ),
    "Maternity Paternity": re.compile(
        r"^(?:maternity|paternity|parental)\s+leave(?:\s+policy)?$",
        re.IGNORECASE,
    ),
    "Travel Expense": re.compile(
        r"^(?:travel|travel\s+expense)(?:\s+policy)?$",
        re.IGNORECASE,
    ),
    "Exit Process": re.compile(
        r"^(?:exit|exit\s+process|termination)(?:\s+policy)?$",
        re.IGNORECASE,
    ),
}


def _query_categories(question: str) -> set[str]:
    categories = set()
    if _LEAVE_QUERY.search(question):
        categories.add("Leave")
    if _HOLIDAY_QUERY.search(question):
        categories.add("Holidays")
    return categories or set(config.HR_POLICY_CATEGORIES)


def _unknown_document_categories(document: Document) -> set[str]:
    """Infer scope only from explicit policy headings in unclassified content."""
    for line in document.page_content.splitlines()[:8]:
        stripped = line.strip()
        if stripped.lower().startswith("policy category:"):
            category = stripped.split(":", 1)[1].strip()
            return {category} if category in config.HR_POLICY_CATEGORIES else set()

    categories = set()
    for line in document.page_content.splitlines():
        heading = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", line).strip(" \t:.-")
        for category, pattern in _UNKNOWN_CATEGORY_HEADINGS.items():
            if pattern.fullmatch(heading):
                categories.add(category)
    return categories


def _filter_unknown_category_candidates(
    candidates: list[Document],
    allowed_categories: set[str],
) -> list[Document]:
    filtered = []
    for candidate in candidates:
        category = candidate.metadata.get("policy_category", "Unknown")
        if category in allowed_categories:
            filtered.append(candidate)
        elif category == "Unknown" and (
            _unknown_document_categories(candidate) & allowed_categories
        ):
            filtered.append(candidate)
    return filtered


def create_search_tool(vector_store):
    """Return a @tool function that searches + re-ranks the HR policy corpus."""

    @tool
    def search_hr_policy(question: str, run_config: RunnableConfig) -> str:
        """Search the HR policy documents for information about leave, work from home,
        probation, notice period, reimbursement, code of conduct, holidays, maternity/
        paternity leave, travel expenses, or the exit process."""
        active_ids = [record["document_id"] for record in active_documents()]
        retriever = get_retriever(
            vector_store,
            k=config.RERANK_CANDIDATE_K,
            active_document_ids=active_ids,
        )
        query_embedding = (run_config.get("configurable") or {}).get("query_embedding")
        candidates = retriever.invoke(question, query_embedding=query_embedding)
        top_chunks = rerank(question, candidates, top_n=config.TOP_K_RESULTS)

        return "\n\n".join(
            f"[Source: {c.metadata['source']}]\n{c.page_content}" for c in top_chunks
        )

    return search_hr_policy


def create_guarded_search_tool(vector_store):
    """Guarded version of the search tool. Two-layer scope guardrail:

    1. Retrieval is hard-filtered to config.HR_POLICY_CATEGORIES — non-HR
       chunks (Finance/Sales/Operations/Business) can never be returned by
       this tool at all, regardless of embedding similarity.
    2. The reranked top result must clear config.RELEVANCE_THRESHOLD, or
       the tool reports NOT_FOUND instead of a weak, technically-in-scope
       match — this is what RELIABILITY_SYSTEM_PROMPT tells the agent to
       treat as "politely refuse," not "guess anyway."
    """

    @tool
    def search_hr_policy(question: str, run_config: RunnableConfig) -> str:
        """Search the HR policy documents for information about leave, work from home,
        probation, notice period, reimbursement, code of conduct, holidays, maternity/
        paternity leave, travel expenses, or the exit process. Do not use this for
        Finance, Sales, Operations, or Business questions — it will not find anything."""
        allowed_categories = _query_categories(question)
        retriever = get_retriever(
            vector_store,
            k=config.RERANK_CANDIDATE_K,
            filter_categories=allowed_categories | {"Unknown"},
            active_document_ids=[
                record["document_id"] for record in active_documents()
            ],
        )
        query_embedding = (run_config.get("configurable") or {}).get("query_embedding")
        candidates = retriever.invoke(question, query_embedding=query_embedding)
        candidates = _filter_unknown_category_candidates(
            candidates,
            allowed_categories,
        )
        if not candidates:
            return NOT_FOUND_SENTINEL

        ranked = rerank_with_scores(question, candidates, top_n=config.TOP_K_RESULTS)
        relevant = [item for item in ranked if item[1] >= config.RELEVANCE_THRESHOLD]
        if not relevant:
            return NOT_FOUND_SENTINEL

        return "\n\n".join(
            f"[Source: {c.metadata['source']}"
            f"{', page: ' + str(c.metadata['page']) if c.metadata.get('page') else ''}]"
            f" (relevance: {score:.2f})\n{c.page_content}"
            for c, score in relevant
        )

    return search_hr_policy
