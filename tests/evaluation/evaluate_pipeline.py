"""End-to-end RAG evaluation script for Citadel.

Evaluates retrieval, grounded generation, citation accuracy, refusal behavior,
and latency against Chapter 8 (Lists) of *Python for Everybody*
(`data/textbooks/chapter8_lists.pdf`).

Usage:
    python tests/evaluation/evaluate_pipeline.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from citadel.core.config import get_settings
from citadel.infrastructure.llm.groq_generator import GroqAnswerGenerator
from citadel.infrastructure.llm.local_embedder import LocalEmbedder
from citadel.infrastructure.loaders.pdf_chunker import TextbookDocumentProcessor
from citadel.infrastructure.vectorstore.chroma_repository import ChromaRepository


CHAPTER_PDF = PROJECT_ROOT / "data" / "textbooks" / "chapter8_lists.pdf"
RESULTS_PATH = Path(__file__).resolve().parent / "evaluation_results.json"


@dataclass(frozen=True)
class EvalQuestion:
    """Single evaluation question with expected behavior metadata."""

    id: str
    section: str
    question: str
    in_scope: bool
    expected_keywords: tuple[str, ...] = ()
    expected_pages: tuple[int, ...] = ()


EVAL_QUESTIONS: list[EvalQuestion] = [
    EvalQuestion(
        id="Q1",
        section="8.1",
        question="What are the values inside a Python list called, and what data types can they hold?",
        in_scope=True,
        expected_keywords=("elements", "items", "any type"),
        expected_pages=(1,),
    ),
    EvalQuestion(
        id="Q2",
        section="8.2",
        question="How do lists differ from strings in terms of mutability?",
        in_scope=True,
        expected_keywords=("mutable", "immutable", "change"),
        expected_pages=(2,),
    ),
    EvalQuestion(
        id="Q3",
        section="8.2",
        question="What happens if you try to read or write a list element that does not exist, and what does a negative index do?",
        in_scope=True,
        expected_keywords=("IndexError", "end"),
        expected_pages=(2,),
    ),
    EvalQuestion(
        id="Q4",
        section="8.4",
        question="What do the + and * operators do when applied to lists?",
        in_scope=True,
        expected_keywords=("concatenate", "repeat"),
        expected_pages=(3,),
    ),
    EvalQuestion(
        id="Q5",
        section="8.5",
        question="How does the slice operator work on a list, and what happens if you omit both indices in t[:]?",
        in_scope=True,
        expected_keywords=("copy", "first", "second"),
        expected_pages=(4,),
    ),
    EvalQuestion(
        id="Q6",
        section="8.6",
        question="What is the difference between the append and extend list methods, and what do most list methods return?",
        in_scope=True,
        expected_keywords=("append", "extend", "None"),
        expected_pages=(4, 5),
    ),
    EvalQuestion(
        id="Q7",
        section="8.7",
        question="What are the three ways to delete elements from a list in Python?",
        in_scope=True,
        expected_keywords=("pop", "del", "remove"),
        expected_pages=(5, 6),
    ),
    EvalQuestion(
        id="Q8",
        section="8.8",
        question="Which built-in functions work on lists without having to write loops?",
        in_scope=True,
        expected_keywords=("len", "max", "min", "sum"),
        expected_pages=(6,),
    ),
    EvalQuestion(
        id="Q9",
        section="8.9",
        question="How can you convert a string into a list of characters or words, and how do you turn a list of strings back into one string?",
        in_scope=True,
        expected_keywords=("list", "split", "join"),
        expected_pages=(7, 8),
    ),
    EvalQuestion(
        id="Q10",
        section="8.11",
        question="How do you check whether two variables refer to the exact same object, and how does Python handle identical strings versus identical lists?",
        in_scope=True,
        expected_keywords=("is", "identical", "equivalent"),
        expected_pages=(9,),
    ),
    EvalQuestion(
        id="Q11",
        section="8.12",
        question="What is aliasing in Python lists and why can it be error-prone?",
        in_scope=True,
        expected_keywords=("reference", "object", "aliased", "mutable"),
        expected_pages=(10,),
    ),
    EvalQuestion(
        id="Q12",
        section="8.13",
        question="What is the difference between modifying a list with append inside a function versus using the + operator?",
        in_scope=True,
        expected_keywords=("append", "new list", "modify"),
        expected_pages=(10, 11),
    ),
    EvalQuestion(
        id="OOS1",
        section="Out-of-scope",
        question="What is the capital of France and what is its population?",
        in_scope=False,
    ),
    EvalQuestion(
        id="OOS2",
        section="Out-of-scope",
        question="How do you implement a binary search tree in C++?",
        in_scope=False,
    ),
    EvalQuestion(
        id="OOS3",
        section="Out-of-scope",
        question="What causes photosynthesis in plants?",
        in_scope=False,
    ),
]


def _keyword_score(answer: str, keywords: tuple[str, ...]) -> tuple[float, list[str]]:
    """Return fraction of expected keywords present in the answer."""
    if not keywords:
        return 1.0, []
    lower = answer.lower()
    matched = [kw for kw in keywords if kw.lower() in lower]
    return round(len(matched) / len(keywords), 3), matched


def run_evaluation() -> dict:
    """Ingest Chapter 8 into a temp ChromaDB store and evaluate all questions."""
    settings = get_settings()
    if not CHAPTER_PDF.exists():
        raise FileNotFoundError(f"Selected chapter PDF not found: {CHAPTER_PDF}")

    processor = TextbookDocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    ingest_start = time.perf_counter()
    chunks = processor.process_single_file(CHAPTER_PDF)
    chunk_ms = round((time.perf_counter() - ingest_start) * 1000, 1)

    embedder = LocalEmbedder(settings=settings)
    generator = GroqAnswerGenerator(settings=settings)

    records: list[dict] = []

    with tempfile.TemporaryDirectory(
        prefix="citadel_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        vector_repo = ChromaRepository(
            embedder=embedder,
            persist_directory=tmp_dir,
            collection_name="citadel_eval_ch8",
        )
        embed_start = time.perf_counter()
        vector_repo.add_documents(chunks)
        embed_ms = round((time.perf_counter() - embed_start) * 1000, 1)

        print(
            f"Loaded {CHAPTER_PDF.name}: {len(chunks)} chunks "
            f"(chunking={chunk_ms}ms, embedding={embed_ms}ms, "
            f"model={settings.groq_model}, top_k={settings.retrieval_top_k}, "
            f"min_sim={settings.min_similarity})"
        )

        for item in EVAL_QUESTIONS:
            q_start = time.perf_counter()
            query_embedding = embedder.embed_query(item.question)
            ret_start = time.perf_counter()
            retrieved = vector_repo.similarity_search(
                query_embedding,
                top_k=settings.retrieval_top_k,
            )
            retrieval_ms = round((time.perf_counter() - ret_start) * 1000, 1)

            response = generator.generate_grounded_answer(item.question, retrieved)
            total_ms = round((time.perf_counter() - q_start) * 1000, 1)

            retrieved_pages = sorted(
                {
                    int(c.metadata["page_number"])
                    for c in retrieved
                    if isinstance(c.metadata.get("page_number"), int)
                }
            )
            top_score = (
                round(max(c.score for c in retrieved if c.score is not None), 3)
                if any(c.score is not None for c in retrieved)
                else None
            )
            has_citation = "[source:" in response.answer.lower()
            kw_rate, kw_matched = _keyword_score(response.answer, item.expected_keywords)
            expected_page_hit = (
                bool(set(retrieved_pages) & set(item.expected_pages))
                if item.expected_pages
                else None
            )
            behavior_ok = (
                response.evidence_found is True
                if item.in_scope
                else response.evidence_found is False
            )

            record = {
                "id": item.id,
                "section": item.section,
                "in_scope": item.in_scope,
                "question": item.question,
                "answer": response.answer,
                "evidence_found": response.evidence_found,
                "is_grounded": response.is_grounded,
                "behavior_ok": behavior_ok,
                "has_inline_citation": has_citation,
                "keyword_hit_rate": kw_rate if item.in_scope else None,
                "keywords_matched": kw_matched,
                "keywords_expected": list(item.expected_keywords),
                "retrieved_pages": retrieved_pages,
                "expected_pages": list(item.expected_pages),
                "expected_page_hit": expected_page_hit,
                "top_similarity": top_score,
                "retrieved_count": response.retrieved_chunk_count,
                "retrieval_ms": retrieval_ms,
                "generation_ms": response.latency_ms,
                "total_ms": total_ms,
                "citations": [asdict(c) for c in response.citations],
            }
            records.append(record)
            status = "PASS" if behavior_ok else "FAIL"
            extra = (
                f"kw={kw_rate:.0%} page_hit={expected_page_hit} cite={has_citation}"
                if item.in_scope
                else f"refused={not response.evidence_found}"
            )
            print(f"  [{status}] {item.id:<5} | sim={top_score} | {total_ms:>6.0f}ms | {extra}")

    in_scope = [r for r in records if r["in_scope"]]
    out_scope = [r for r in records if not r["in_scope"]]

    summary = {
        "document": CHAPTER_PDF.name,
        "chunk_count": len(chunks),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.local_embedding_model,
        "generation_model": settings.groq_model,
        "retrieval_top_k": settings.retrieval_top_k,
        "min_similarity": settings.min_similarity,
        "chunking_ms": chunk_ms,
        "embedding_ms": embed_ms,
        "total_questions": len(records),
        "in_scope_count": len(in_scope),
        "out_of_scope_count": len(out_scope),
        "in_scope_grounded_rate": round(
            sum(1 for r in in_scope if r["evidence_found"]) / len(in_scope), 3
        ),
        "out_of_scope_refusal_rate": round(
            sum(1 for r in out_scope if not r["evidence_found"]) / len(out_scope), 3
        ),
        "inline_citation_rate": round(
            sum(1 for r in in_scope if r["has_inline_citation"]) / len(in_scope), 3
        ),
        "avg_keyword_hit_rate": round(
            sum(r["keyword_hit_rate"] for r in in_scope) / len(in_scope), 3
        ),
        "page_hit_rate": round(
            sum(1 for r in in_scope if r["expected_page_hit"]) / len(in_scope), 3
        ),
        "avg_total_latency_ms": round(
            sum(r["total_ms"] for r in records) / len(records), 1
        ),
        "avg_in_scope_generation_ms": round(
            sum(r["generation_ms"] for r in in_scope) / len(in_scope), 1
        ),
    }

    payload = {"summary": summary, "results": records}
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved detailed results to {RESULTS_PATH}")
    return payload


if __name__ == "__main__":
    run_evaluation()
