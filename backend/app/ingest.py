"""Command-line ingestion, for large document sets that should not run inside an HTTP request.

    python -m app.ingest --dir ./knowledge_sources --group internal --replace
"""
import argparse
import logging
import os

from .config import Settings
from .providers import build_providers
from .rag import RagService


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="folder to ingest (default: KNOWLEDGE_DIR)")
    ap.add_argument("--group", default="internal", help="access group for these documents")
    ap.add_argument("--replace", action="store_true", help="delete this group's existing chunks first")
    args = ap.parse_args()

    logging.basicConfig(level="INFO")
    s = Settings()
    s.validate()
    if args.dir:
        os.environ["KNOWLEDGE_DIR"] = os.path.abspath(args.dir)
        s = Settings()
    r = RagService(s, build_providers(s)).ingest(s.knowledge_dir, args.group, args.replace)
    print(f"files={r.files_processed} chunks={r.chunks_upserted} backend={s.backend}")


if __name__ == "__main__":
    main()
