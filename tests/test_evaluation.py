import importlib.util
import json
from pathlib import Path

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import Ingestor
from enterprise_ai.models import Hit
from enterprise_ai.storage import Store

spec = importlib.util.spec_from_file_location("benchmark", "evaluation/evaluate.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_dataset_split_integrity_and_stable_evidence(tmp_path):
    questions = [
        json.loads(line)
        for line in Path("evaluation/datasets/questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len({q["id"] for q in questions}) == len(questions)
    heldout = [q for q in questions if q["split"] == "heldout"]
    assert sum(not q["abstain"] for q in heldout) >= 30
    assert sum(q["abstain"] for q in heldout) >= 10
    dev = [q for q in questions if q["split"] == "dev"]
    assert set(q["id"] for q in dev).isdisjoint(q["id"] for q in heldout)
    settings = Settings(data_dir=tmp_path, _env_file=None)
    store = Store(settings.db_path)
    for path in Path("data/sample_documents").glob("*.md"):
        Ingestor(store, settings).ingest(path.name, path.read_bytes())
    hits = [Hit(chunk=c, score=1, method="bm25") for c in store.chunks()]
    for q in questions:
        assert q["abstain"] == (not q["evidence"])
        for evidence in q["evidence"]:
            assert any(benchmark.evidence_match(hit, evidence) for hit in hits), q["id"]


def test_metric_denominators_include_retrieval_failures():
    rows = [
        {
            "expected_abstain": False,
            "recall@1": 1,
            "recall@3": 1,
            "recall@5": 1,
            "reciprocal_rank": 1,
            "retrieval_ms": 1,
            "generation_status": "not_run",
        },
        {
            "expected_abstain": False,
            "retrieval_error": "error",
            "retrieval_ms": 2,
            "generation_status": "not_run",
        },
    ]
    summary = benchmark.aggregate(rows)
    assert summary["recall@1"] == 0.5 and summary["mrr"] == 0.5
    assert summary["retrieval_failures"] == 1
    assert summary["citation_validity"] is None
    assert summary["answer_correctness_reference_proxy"] is None


def test_generation_failures_do_not_inflate_correctness():
    base = {
        "expected_abstain": False,
        "recall@1": 1,
        "recall@3": 1,
        "recall@5": 1,
        "reciprocal_rank": 1,
        "retrieval_ms": 1,
    }
    rows = [
        {
            **base,
            "generation_status": "ok",
            "generation_ms": 5,
            "reference_match": True,
            "abstained": False,
            "citation_checks": [],
        },
        {**base, "generation_status": "error", "generation_ms": 10},
    ]
    summary = benchmark.aggregate(rows)
    assert summary["answer_correctness_reference_proxy"] == 0.5
    assert summary["generation_failures"] == 1 and summary["generation_successes"] == 1
    assert summary["generation_median_ms"] == 7.5


def test_challenge_corpus_reference_integrity_and_preserved_baseline(tmp_path):
    import hashlib

    documents, dataset = benchmark.corpus_paths("challenge")
    manifest = json.loads((dataset.parent / "manifest.json").read_text(encoding="utf-8"))
    assert len(list(documents.glob("*.md"))) == manifest["documents"]
    assert 20 <= manifest["documents"] <= 30
    for filename, expected in manifest["baseline_results_preserved"].items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected
    settings = Settings(data_dir=tmp_path, _env_file=None)
    store = Store(settings.db_path)
    for path in documents.glob("*.md"):
        Ingestor(store, settings).ingest(path.name, path.read_bytes())
    hits = [Hit(chunk=c, score=1, method="bm25") for c in store.chunks()]
    questions = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    assert len({q["id"] for q in questions}) == len(questions)
    assert sum(q["split"] == "dev" for q in questions) == manifest["development_questions"]
    assert sum(q["split"] == "heldout" for q in questions) == manifest["heldout_questions"]
    for q in questions:
        assert q["abstain"] == (not q["evidence"])
        for evidence in q["evidence"]:
            assert any(benchmark.evidence_match(hit, evidence) for hit in hits), q["id"]
        quotes = " ".join(e["quote"] for e in q["evidence"])
        assert all(
            benchmark.normalize(fact) in benchmark.normalize(quotes)
            for fact in benchmark.reference_facts(q)
        ), q["id"]
