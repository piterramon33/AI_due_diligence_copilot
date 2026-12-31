"""Endpoints behind the upload-and-ask screen: ask, reports, chunk lookup, status."""

from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.copilot.compare import Comparison, compare_filings
from app.copilot.demo_llm import QUANT_RE, DemoLLM
from app.demo import REPO_URL, comparison_questions, public_demo, sample_questions
from app.copilot.metric_answer import NAME as STATEMENTS, answer_from_statements
from app.copilot.plain_question import answer_plain_question, closest_passages_note, nothing_found_note, search_plan
from app.copilot.qa import Answer, answer_question
from app.copilot.retrieve import QUESTION_K, KeywordRetriever, get_retriever, pool_for_report
from app.copilot.spanish import to_english
from app.copilot.summary import add_company_lines, add_statements, read_headlines
from app.generation import LLMOutputError, OllamaLLM, LLMRefusal, Report, ReportGenerator, ReportKind, StructuredLLM, get_llm
from app.generation.types import ChunkLike, Citation
from app.models import Chunk
from app.storage import ChunkStore, get_store

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["copilot"])


class Source(BaseModel):
    """A retrieved chunk as the UI shows it."""

    citation: Citation
    text: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_ids: list[str] | None = None


class AskResponse(BaseModel):
    answer: Answer
    sources: list[Source]
    retrieval: str


class ReportRequest(BaseModel):
    kind: ReportKind
    document_ids: list[str] | None = None
    company: str | None = None


class ReportResponse(BaseModel):
    report: Report
    sources: list[Source]
    retrieval: str


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2, max_length=2)


_auto_provider: str | None = None


def _provider() -> str:
    """LLM_PROVIDER if set. Otherwise Gemini if a key is set (same rule as get_llm),
    then a local Ollama server if one is running, else the offline demo.
    No API key is needed by default.
    """
    global _auto_provider
    explicit = os.environ.get("LLM_PROVIDER", "").lower()
    if explicit and explicit != "auto":
        return explicit
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if _auto_provider is None:
        _auto_provider = "ollama" if OllamaLLM.available() else "demo"
        log.info("LLM provider (auto): %s", _auto_provider)
    return _auto_provider


def _llm_problem() -> str | None:
    provider = _provider()
    if provider == "gemini" and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        return "LLM_PROVIDER=gemini but no GEMINI_API_KEY is set."
    if provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        return "LLM_PROVIDER=anthropic but no ANTHROPIC_API_KEY is set."
    return None


_llm: StructuredLLM | None = None


def get_ui_llm() -> StructuredLLM:
    global _llm
    if _llm is None:
        problem = _llm_problem()
        if problem:
            raise HTTPException(503, problem)
        try:
            _llm = DemoLLM() if _provider() == "demo" else get_llm(_provider())
        except ImportError as exc:
            raise HTTPException(503, f"LLM SDK not installed: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
    return _llm


def _sources(chunks: list[ChunkLike]) -> list[Source]:
    return [Source(citation=Citation.from_chunk(c), text=c.text) for c in chunks]


def _run_llm(fn):
    try:
        return fn()
    except LLMRefusal as exc:
        raise HTTPException(502, f"The model declined: {exc}") from exc
    except LLMOutputError as exc:
        raise HTTPException(502, f"The model returned unusable output: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:  # provider SDK errors: bad key, quota, network
        log.exception("LLM call failed")
        raise HTTPException(502, f"LLM call failed: {type(exc).__name__}: {str(exc)[:300]}") from exc


def _company(store: ChunkStore, document_ids: list[str] | None, given: str | None) -> str:
    if given and given.strip():
        return given.strip()
    docs = [d for d in store.list_documents() if not document_ids or d.document_id in document_ids]
    names = list(dict.fromkeys(d.company for d in docs if d.company))
    if len(names) == 1:
        return names[0]
    if names:
        return ", ".join(names)
    return "the company in these documents"


@router.get("/status")
def status(store: ChunkStore = Depends(get_store)) -> dict:
    retriever = get_retriever(store)
    problem = _llm_problem()
    model = None
    if not problem:
        from app.generation.llm import DEFAULT_GEMINI_MODEL, DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL

        p = _provider()
        if p == "demo":
            model = DemoLLM.model
        elif p == "ollama":
            model = "local: " + os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        else:
            model = os.environ.get("GENERATION_MODEL") or {"gemini": DEFAULT_GEMINI_MODEL, "anthropic": DEFAULT_MODEL}.get(p)
    return {
        "retrieval": retriever.name,
        "llm_provider": _provider(),
        "llm_model": model,
        "llm_ready": problem is None,
        "llm_problem": problem,
        "documents": len(store.list_documents()),
        "sample_questions": sample_questions(store),
        "comparison_questions": comparison_questions(store),
        "repo_url": REPO_URL,
        "public_demo": public_demo(),
    }


@router.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    store: ChunkStore = Depends(get_store),
    llm: StructuredLLM = Depends(get_ui_llm),
) -> AskResponse:
    # "Which company grew faster?" needs the same figure from every filing, so read it instead of searching for it.
    # Same for the short questions about one company or its risks.
    from_statements = answer_from_statements(req.question, store, req.document_ids or None) or answer_plain_question(
        req.question, store, req.document_ids or None
    )
    if from_statements:
        answer, chunks = from_statements
        return AskResponse(answer=answer, sources=_sources(chunks), retrieval=STATEMENTS)
    retriever = get_retriever(store)
    retriever.prepare()
    plan = search_plan(req.question, store, req.document_ids or None)
    if isinstance(retriever, KeywordRetriever):
        chunks = retriever.search(plan.query, plan.document_ids, QUESTION_K)
    else:  # hybrid search does its own company routing
        chunks = retriever.search(to_english(req.question), req.document_ids or None, QUESTION_K)
    offline = isinstance(llm, DemoLLM)  # it matches words, so it needs the same ones as the search
    answer = _run_llm(lambda: answer_question(llm, plan.query if offline else req.question, chunks))
    answer.question = req.question
    # A single shared word is weak; for "how much" questions so is that plus any number in the sentence.
    weak = {"low", "medium"} if QUANT_RE.search(plan.query) else {"low"}
    if offline and all(c.rating in weak for c in answer.claims):
        answer.note = closest_passages_note(req.question) if answer.claims else nothing_found_note(req.question)
    return AskResponse(answer=answer, sources=_sources(chunks), retrieval=retriever.name)


@router.post("/reports", response_model=ReportResponse)
def report(
    req: ReportRequest,
    store: ChunkStore = Depends(get_store),
    llm: StructuredLLM = Depends(get_ui_llm),
) -> ReportResponse:
    retriever = get_retriever(store)
    retriever.prepare()
    chunks = pool_for_report(retriever, req.kind, req.document_ids or None)
    company = _company(store, req.document_ids, req.company)
    headlines = read_headlines(store, req.document_ids or None) if req.kind is ReportKind.SUMMARY else []
    offline = bool(headlines) and isinstance(llm, DemoLLM)
    if offline:
        llm = DemoLLM(headline_rows=False)  # the figures come from `headlines` instead
    chunks = add_statements(chunks, headlines)
    result = _run_llm(lambda: ReportGenerator(llm).generate(req.kind, company, chunks))
    if offline:
        result = add_company_lines(result, headlines, store)
        # The risks are read from the filings, not from the search results: list their passages too.
        listed = {c.chunk_id for c in chunks}
        cited = dict.fromkeys(ci.chunk_id for c in result.claims for ci in c.citations)
        chunks += [c for c in map(store.get_chunk, cited) if c and c.chunk_id not in listed]
    return ReportResponse(report=result, sources=_sources(chunks), retrieval=retriever.name)


@router.post("/compare", response_model=Comparison)
def compare(req: CompareRequest, store: ChunkStore = Depends(get_store)) -> Comparison:
    """Two filings side by side. Reads tables and quotes risk factors, so it needs no LLM."""
    if req.document_ids[0] == req.document_ids[1]:
        raise HTTPException(422, "Pick two different documents to compare.")
    filings = []
    for document_id in req.document_ids:
        document = store.get_document(document_id)
        if not document:
            raise HTTPException(404, "Document not found")
        filings.append((document, store.get_chunks(document_id)))
    return compare_filings(filings)


@router.get("/chunks/{chunk_id}", response_model=Chunk)
def get_chunk(chunk_id: str, store: ChunkStore = Depends(get_store)) -> Chunk:
    chunk = store.get_chunk(chunk_id)
    if not chunk:
        raise HTTPException(404, "Chunk not found")
    return chunk
