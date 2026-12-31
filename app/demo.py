"""Preload real public filings so a fresh install (or the hosted demo) has something to ask about.

The bundled files are the latest Form 10-Ks of Apple Inc. (fiscal year ended September 26, 2026) and
Microsoft Corporation (fiscal year ended June 30, 2026), NVIDIA Corporation (fiscal year ended January 25,
2026) and Tesla, Inc. (fiscal year ended December 31, 2025), downloaded unchanged from SEC EDGAR (public
record) and gzipped. Turn preloading off with DDC_DEMO_PRELOAD=0.

Parsing them takes a few CPU seconds, which is half a minute on a small hosted instance. The Docker build
runs `python -m app.demo` to store the parsed result (a snapshot) in the image, and startup loads that.
Without a usable snapshot the filings are parsed as usual.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.ingestion import ingest_bytes
from app.models import Chunk, DocType, Document
from app.storage import ChunkStore

log = logging.getLogger(__name__)

REPO_URL = "https://github.com/piterramon33/AI_due_diligence_copilot"
DEMO_DIR = Path(__file__).resolve().parent / "demo_data"
SNAPSHOT_PATH = DEMO_DIR / "snapshot.json"  # built into the Docker image, not committed


@dataclass(frozen=True)
class DemoFiling:
    path: Path
    filename: str
    company: str
    title: str
    source_url: str
    # One-click examples in the UI, asked against this filing only. Phrased the way the 10-K words things.
    sample_questions: tuple[str, ...] = ()


DEMO_FILINGS = [
    DemoFiling(
        path=DEMO_DIR / "aapl-20260926.htm.gz",
        filename="aapl-20260926.htm",
        company="Apple Inc.",
        title="Apple Inc. Form 10-K, fiscal 2026",
        source_url="https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm",
        sample_questions=(
            "What were total net sales and how did they change from last year?",
            "How much did Apple spend on research and development?",
            "What are the main supply chain risks?",
            "How dependent is Apple on manufacturing outside the U.S.?",
            "How much did the Company repurchase of its common stock during 2026?",
            "What share of revenue comes from Greater China?",
        ),
    ),
    DemoFiling(
        path=DEMO_DIR / "msft-20260630.htm.gz",
        filename="msft-20260630.htm",
        company="Microsoft Corporation",
        title="Microsoft Corporation Form 10-K, fiscal 2026",
        source_url="https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm",
        sample_questions=(
            "What was total revenue and how did it change from last year?",
            "How much did Azure and other cloud services revenue grow?",
            "How much were additions to property and equipment?",
            "How much did Microsoft gain or lose from its investments in OpenAI?",
            "What are the risks from competition in cloud-based services?",
            "What was net income?",
        ),
    ),
    DemoFiling(
        path=DEMO_DIR / "nvda-20260125.htm.gz",
        filename="nvda-20260125.htm",
        company="NVIDIA Corporation",
        title="NVIDIA Corporation Form 10-K, fiscal 2026",
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm",
        sample_questions=(
            "What was revenue for fiscal year 2026?",
            "How much revenue came from the Data Center segment?",
            "What was gross margin?",
            "How much did NVIDIA spend on research and development?",
            "What are the risks from export controls?",
            "What share of revenue came from customers outside the United States?",
        ),
    ),
    DemoFiling(
        path=DEMO_DIR / "tsla-20251231.htm.gz",
        filename="tsla-20251231.htm",
        company="Tesla, Inc.",
        title="Tesla, Inc. Form 10-K, fiscal 2025",
        source_url="https://www.sec.gov/Archives/edgar/data/1318605/000162828026003952/tsla-20251231.htm",
        sample_questions=(
            "What were total revenues and how did they change from last year?",
            "What was automotive revenue?",
            "How much revenue came from energy generation and storage?",
            "What was net income attributable to common stockholders?",
            "How much does Tesla expect to spend on capital expenditures in 2026?",
            "What are the risks from competition in electric vehicles?",
        ),
    ),
]


# Asked of all the preloaded filings at once; answered from the figures in them (app/copilot/metric_answer.py).
COMPARISON_QUESTIONS = (
    "Which company grew revenue fastest?",
    "Which company has the highest net margin?",
    "Did Apple or Microsoft earn more net income?",
    "Which company has the most employees?",
)


def comparison_questions(store: ChunkStore) -> list[dict]:
    """Example questions across every preloaded filing, or none when one of them is missing."""
    ids = {d.metadata.get("source_url"): d.document_id for d in store.list_documents()}
    if not all(f.source_url in ids for f in DEMO_FILINGS):
        return []
    return [{"question": q, "document_ids": [ids[f.source_url] for f in DEMO_FILINGS]} for q in COMPARISON_QUESTIONS]


def sample_questions(store: ChunkStore) -> list[dict]:
    """Example questions for the preloaded filings that are in the store, each tied to its document."""
    by_source = {d.metadata.get("source_url"): d for d in store.list_documents() if d.metadata.get("demo")}
    out = []
    for filing in DEMO_FILINGS:
        doc = by_source.get(filing.source_url)
        if doc:
            out += [{"question": q, "document_id": doc.document_id, "company": filing.company}
                    for q in filing.sample_questions]
    return out


def public_demo() -> bool:
    """DDC_PUBLIC_DEMO=1 on a shared hosted instance: uploads are capped and the sample can't be removed."""
    return os.environ.get("DDC_PUBLIC_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}


def max_uploads() -> int:
    """Uploaded (non-sample) documents kept in a public demo; the oldest are dropped first."""
    return int(os.environ.get("DDC_MAX_UPLOADS", "5"))


def enforce_upload_cap(store: ChunkStore) -> None:
    if not public_demo():
        return
    uploads = [d for d in store.list_documents() if not d.metadata.get("demo")]  # newest first
    for doc in uploads[max_uploads():]:
        store.delete(doc.document_id)


def preload_enabled() -> bool:
    return os.environ.get("DDC_DEMO_PRELOAD", "1").strip().lower() not in {"0", "false", "no", "off"}


class ParsedFiling(BaseModel):
    document: Document
    chunks: list[Chunk]


class Snapshot(BaseModel):
    key: str
    filings: list[ParsedFiling]


def _snapshot_key() -> str:
    """Changes when the bundled files, their labels or the chunking settings do. Parser changes need a rebuild."""
    settings = get_settings()
    parts = [settings.chunk_max_words, settings.chunk_overlap_words, settings.table_context]
    for f in DEMO_FILINGS:
        digest = hashlib.sha256(f.path.read_bytes()).hexdigest() if f.path.exists() else None
        parts += [f.filename, f.company, f.title, f.source_url, digest]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def _parse_filings() -> list[ParsedFiling]:
    parsed = []
    for filing in DEMO_FILINGS:
        if not filing.path.exists():
            log.warning("Demo filing missing: %s", filing.path)
            continue
        data = gzip.decompress(filing.path.read_bytes())
        document, chunks = ingest_bytes(data, filing.filename, DocType.filing, filing.company)
        document.title = filing.title
        document.metadata["demo"] = True
        document.metadata["source_url"] = filing.source_url
        for chunk in chunks:
            chunk.metadata["title"] = filing.title
        parsed.append(ParsedFiling(document=document, chunks=chunks))
    return parsed


def write_snapshot(path: Path = SNAPSHOT_PATH) -> None:
    path.write_text(Snapshot(key=_snapshot_key(), filings=_parse_filings()).model_dump_json(), encoding="utf-8")


def _load_snapshot(path: Path) -> list[ParsedFiling] | None:
    try:
        snapshot = Snapshot.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValidationError) as exc:
        log.warning("Ignoring unreadable demo snapshot %s: %s", path, exc)
        return None
    if snapshot.key != _snapshot_key():
        log.warning("Ignoring outdated demo snapshot %s", path)
        return None
    for filing in snapshot.filings:  # as if just ingested; one by one, so the listing order stays the same
        filing.document.ingested_at = datetime.now(timezone.utc)
    return snapshot.filings


def preload(store: ChunkStore, snapshot: Path = SNAPSHOT_PATH) -> list[str]:
    """Save the bundled filings that are not already in the store. Returns the new document ids."""
    added = []
    known = {d.document_id for d in store.list_documents()}
    filings = _load_snapshot(snapshot)
    if filings is None:
        filings = _parse_filings()
    for filing in filings:
        document, chunks = filing.document, filing.chunks
        if document.document_id in known:
            continue
        store.save(document, chunks)
        added.append(document.document_id)
        log.info("Preloaded demo filing %s (%d chunks)", document.filename, len(chunks))
    return added


if __name__ == "__main__":
    write_snapshot()
