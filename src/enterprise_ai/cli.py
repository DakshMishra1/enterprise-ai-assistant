import argparse
import json
import logging
from pathlib import Path

from enterprise_ai.config import Settings
from enterprise_ai.ingestion import Ingestor
from enterprise_ai.retrieval import Retriever
from enterprise_ai.storage import Store


def main():
    parser = argparse.ArgumentParser(description="Enterprise AI local development tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("paths", nargs="+", type=Path)
    index = commands.add_parser("index")
    index.add_argument("--rebuild", action="store_true")
    search = commands.add_parser("search")
    search.add_argument("question")
    search.add_argument("--method", choices=["dense", "bm25"], default="dense")
    search.add_argument("--top-k", type=int, choices=range(1, 21))
    commands.add_parser("status")
    demo = commands.add_parser("demo")
    demo.add_argument("--no-index", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "enterprise_ai.api:create_app",
            factory=True,
            host="127.0.0.1",
            port=8000,
            workers=1,
            access_log=False,
        )
        return
    store = Store(settings.db_path)
    retriever = Retriever(store, settings)
    if args.command == "ingest":
        ingestor = Ingestor(store, settings)
        for path in args.paths:
            with path.open("rb") as stream:
                content = stream.read(settings.max_upload_mb * 1024 * 1024 + 1)
            document, created = ingestor.ingest(path.name, content)
            print(json.dumps({"document": document.model_dump(), "created": created}))
    elif args.command == "index":
        print(json.dumps(retriever.reconcile(args.rebuild), indent=2))
    elif args.command == "status":
        print(json.dumps(retriever.status(), indent=2))
    elif args.command == "search":
        print(
            json.dumps(
                [h.model_dump() for h in retriever.search(args.question, args.method, args.top_k)],
                indent=2,
            )
        )
    elif args.command == "demo":
        from enterprise_ai.sql_tool import seed_database

        source = Path("data")
        ingestor = Ingestor(store, settings)
        for path in sorted((source / "sample_documents").glob("*.md")):
            ingestor.ingest(path.name, path.read_bytes())
        seed_database(
            settings.data_dir / "operations.sqlite3", source / "sample_database" / "seed.sql"
        )
        if not args.no_index:
            retriever.reconcile()
        print(
            json.dumps(
                {
                    "documents": len(store.documents()),
                    "operations_database": "seeded",
                    "indexed": not args.no_index,
                }
            )
        )


if __name__ == "__main__":
    main()
