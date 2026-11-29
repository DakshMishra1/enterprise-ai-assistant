"""Frozen-split retrieval benchmark. Generation is opt-in and can incur provider costs."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import Ingestor
from enterprise_ai.rag import RAG, SYSTEM_PROMPT, messages
from enterprise_ai.retrieval import Retriever
from enterprise_ai.storage import Store

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "datasets" / "questions.jsonl"


def corpus_paths(name: str) -> tuple[Path, Path]:
    if name == "baseline":
        return ROOT / "data" / "sample_documents", DATASET
    if name == "challenge":
        base = ROOT / "evaluation" / "corpora" / "challenge"
        return base / "documents", base / "questions.jsonl"
    raise ValueError("Unknown corpus.")


def reference_facts(question: dict) -> list[str]:
    return question.get("reference_all") or (
        [question["reference"]] if question["reference"] else []
    )


def normalize(text):
    return " ".join(text.lower().split())


def evidence_match(hit, evidence):
    return (
        hit.chunk.source == evidence["source"]
        and hit.chunk.section == evidence["section"]
        and normalize(evidence["quote"]) in normalize(hit.chunk.text)
    )


def percentile95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def aggregate(rows):
    answerable = [r for r in rows if not r["expected_abstain"]]
    valid = [r for r in answerable if not r.get("retrieval_error")]
    # Failed answerable queries remain in the denominator, with zero recall and reciprocal rank.
    summary = {
        f"recall@{k}": sum(r.get(f"recall@{k}", 0) for r in valid) / len(answerable)
        if answerable
        else None
        for k in [1, 3, 5]
    }
    summary["mrr"] = (
        sum(r.get("reciprocal_rank", 0) for r in valid) / len(answerable) if answerable else None
    )
    latencies = [r["retrieval_ms"] for r in rows]
    summary.update(
        {
            "questions": len(rows),
            "answerable": len(answerable),
            "retrieval_failures": sum(bool(r.get("retrieval_error")) for r in rows),
            "retrieval_median_ms": statistics.median(latencies) if latencies else None,
            "retrieval_p95_ms": percentile95(latencies),
        }
    )
    generated = [r for r in rows if r.get("generation_status") == "ok"]
    attempted = [r for r in rows if r.get("generation_status") != "not_run"]
    supported = [r for r in generated if not r["expected_abstain"]]
    unsupported = [r for r in generated if r["expected_abstain"]]
    citations = [c for r in generated for c in r.get("citation_checks", [])]
    durations = [r["generation_ms"] for r in attempted if "generation_ms" in r]
    summary.update(
        {
            "generation_attempted": sum(r["generation_status"] != "not_run" for r in rows),
            "generation_failures": sum(r["generation_status"] == "error" for r in rows),
            "generation_successes": len(generated),
            "answer_correctness_reference_proxy": sum(
                bool(r.get("reference_match")) and r["generation_status"] == "ok" for r in attempted
            )
            / len(attempted)
            if attempted
            else None,
            "answer_correctness_human_reviewed": None,
            "citation_validity": statistics.mean(c["valid_id"] for c in citations)
            if citations
            else None,
            "citation_support_reference_proxy": statistics.mean(
                c["reference_supported"] for c in citations
            )
            if citations
            else None,
            "citation_quotation_fidelity": statistics.mean(c["verbatim"] for c in citations)
            if citations
            else None,
            "abstention_rate": statistics.mean(r["abstained"] for r in generated)
            if generated
            else None,
            "unanswerable_abstention_rate": statistics.mean(r["abstained"] for r in unsupported)
            if unsupported
            else None,
            "over_abstention_rate": statistics.mean(r["abstained"] for r in supported)
            if supported
            else None,
            "generation_median_ms": statistics.median(durations) if durations else None,
            "generation_p95_ms": percentile95(durations),
        }
    )
    return summary


def run(
    split: str,
    output: Path,
    generation: bool = False,
    corpus_name: str = "baseline",
    runtime_manifest: Path | None = None,
):
    settings = Settings()
    documents_dir, dataset = corpus_paths(corpus_name)
    document_paths = sorted(documents_dir.glob("*.md"))
    if not document_paths:
        raise ValueError("Corpus has no documents.")
    digest = hashlib.sha256(json.dumps([settings.chunk_words, settings.chunk_overlap]).encode())
    for path in document_paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    # Changing fixtures or chunking creates a fresh corpus, never mixes old and new documents.
    settings.data_dir = ROOT / "runtime" / "evaluation" / digest.hexdigest()[:16]
    store = Store(settings.db_path)
    ingestor = Ingestor(store, settings)
    for path in document_paths:
        ingestor.ingest(path.name, path.read_bytes())
    retriever = Retriever(store, settings)
    retriever.reconcile()
    questions = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    questions = [q for q in questions if q["split"] == split]
    # Validate stable evidence references before measuring any retrieval.
    from enterprise_ai.models import Hit

    corpus = [Hit(chunk=c, score=0, method="bm25") for c in store.chunks()]
    for q in questions:
        for evidence in q["evidence"]:
            if not any(evidence_match(hit, evidence) for hit in corpus):
                raise ValueError(f"Unresolvable evidence: {q['id']}")
        combined = " ".join(e["quote"] for e in q["evidence"])
        if not all(normalize(fact) in normalize(combined) for fact in reference_facts(q)):
            raise ValueError(f"Reference facts absent from evidence: {q['id']}")
    if generation and not settings.llm_enabled:
        raise ValueError("Generation requested but EA_LLM_ENABLED is false.")
    rag = RAG(settings)
    rows = []
    for method in ["bm25", "dense"]:
        with suppress(Exception):  # Measured questions record failures independently below.
            retriever.search("warmup service operations", method, 5)
        for q in questions:
            row = {
                "id": q["id"],
                "question": q["question"],
                "method": method,
                "expected_abstain": q["abstain"],
                "kind": q.get("kind", "baseline"),
                "generation_status": "not_run",
            }
            start = time.perf_counter()
            try:
                hits = retriever.search(q["question"], method, 5)
                row["retrieval_ms"] = (time.perf_counter() - start) * 1000
                row["retrieved"] = [h.model_dump() for h in hits]
                evidence = q["evidence"]
                for k in [1, 3, 5]:
                    row[f"recall@{k}"] = (
                        sum(any(evidence_match(h, e) for h in hits[:k]) for e in evidence)
                        / len(evidence)
                        if evidence
                        else None
                    )
                rank = next(
                    (
                        i
                        for i, hit in enumerate(hits, 1)
                        if any(evidence_match(hit, e) for e in evidence)
                    ),
                    None,
                )
                row["reciprocal_rank"] = 1 / rank if rank else 0
            except Exception as exc:
                row["retrieval_ms"] = (time.perf_counter() - start) * 1000
                row["retrieval_error"] = type(exc).__name__
                rows.append(row)
                continue
            if generation:
                start = time.perf_counter()
                try:
                    context, selected = rag.context(hits, q["question"])
                    row["context_chunk_ids"] = [h.chunk.id for h in selected.values()]
                    row["context_message_bytes"] = len(
                        json.dumps(
                            messages(q["question"], context),
                            ensure_ascii=False,
                        ).encode("utf-8")
                    )
                    row["reference_context_recall"] = (
                        sum(
                            any(evidence_match(h, e) for h in selected.values())
                            for e in q["evidence"]
                        )
                        / len(q["evidence"])
                        if q["evidence"]
                        else None
                    )
                    answer = rag.answer(q["question"], hits)
                    row["generation_status"] = "error" if answer.warnings else "ok"
                    row["result"] = answer.model_dump()
                    row["abstained"] = answer.abstained
                    row["reference_match"] = (
                        answer.abstained
                        if q["abstain"]
                        else not answer.abstained
                        and all(
                            normalize(fact) in normalize(answer.answer)
                            for fact in reference_facts(q)
                        )
                    )
                    lookup = {h.chunk.id: h for h in hits}
                    row["citation_checks"] = []
                    for citation in answer.citations:
                        hit = lookup.get(citation.chunk_id)
                        verbatim = bool(
                            hit and normalize(citation.quote) in normalize(hit.chunk.text)
                        )
                        row["citation_checks"].append(
                            {
                                "valid_id": hit is not None,
                                "verbatim": verbatim,
                                "reference_supported": bool(
                                    verbatim
                                    and q["reference"]
                                    and any(
                                        normalize(fact) in normalize(citation.quote)
                                        for fact in reference_facts(q)
                                    )
                                    and any(evidence_match(hit, e) for e in q["evidence"])
                                ),
                            }
                        )
                except Exception as exc:
                    row["generation_status"] = "error"
                    row["generation_error"] = type(exc).__name__
                finally:
                    row["generation_ms"] = (time.perf_counter() - start) * 1000
            rows.append(row)
            print(f"{method} {q['id']}: complete", flush=True)
    result = {
        "created_at": datetime.now(UTC).isoformat(),
        "split": split,
        "corpus": corpus_name,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "corpus_sha256": digest.hexdigest(),
        "configuration": {
            "model": settings.embedding_model,
            "revision": settings.embedding_revision,
            "device": "cpu",
            "chunk_words": settings.chunk_words,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": 5,
            "context_budget": settings.context_tokens,
            "output_tokens": settings.output_tokens,
            "llm_timeout_seconds": settings.llm_timeout_seconds,
            "llm_retries": settings.llm_retries,
            "llm_json_schema": settings.llm_json_schema,
            "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            "evidence_id_format": "request-local aliases mapped back to stable chunk IDs",
            "local_runtime": json.loads(runtime_manifest.read_text(encoding="utf-8"))
            if runtime_manifest
            else None,
            "generation": generation,
            "llm_model": settings.llm_model if generation else None,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "packages": {
                p: importlib.metadata.version(p)
                for p in ["sentence-transformers", "chromadb", "torch", "rank-bm25"]
            },
        },
        "methodology": {
            "recall": (
                "Fraction of expected source/section/verbatim evidence retrieved; answerable only."
            ),
            "mrr": "Reciprocal rank of first supporting passage; answerable only.",
            "latency": (
                "Warm single-query wall clock; excludes indexing and model loading. "
                "Nearest-rank p95."
            ),
            "generation": "Real configured provider only; no test doubles in benchmark.",
            "correctness": (
                "Automated reference substring proxy; failed generation attempts count as wrong. "
                "No human correctness review performed."
            ),
            "citation_support": (
                "Exact source quote plus gold evidence location and reference answer substring. "
                "Proxy, not semantic entailment or human review."
            ),
            "heldout": "Frozen questions; no tuning on held-out results. No hybrid implemented.",
            "generation_denominators": (
                "Correctness and generation latency include all generation attempts; abstention "
                "rates use successful responses only. Citation metrics use emitted citations "
                "after backend validation. See failure and success counts alongside rates."
            ),
        },
        "summary": {
            method: aggregate([r for r in rows if r["method"] == method])
            for method in ["bm25", "dense"]
        },
        "per_question": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--corpus", choices=["baseline", "challenge"], default="baseline")
    parser.add_argument(
        "--runtime-manifest",
        type=Path,
        help="Public runtime/model provenance from local_runtime.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--generation",
        action="store_true",
        help="Call the configured real LLM; remote providers may charge.",
    )
    args = parser.parse_args()
    try:
        run(args.split, args.output, args.generation, args.corpus, args.runtime_manifest)
    except Exception as exc:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "run_status": "failed",
                    "split": args.split,
                    "created_at": datetime.now(UTC).isoformat(),
                    "run_error_type": type(exc).__name__,
                    "summary": None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        parser.exit(1, f"Benchmark failed ({type(exc).__name__}). See {args.output}.\n")
