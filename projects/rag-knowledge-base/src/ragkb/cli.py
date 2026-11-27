"""Command line: `ragkb init | ingest PATH | ask QUESTION | search QUESTION | serve | reset`."""

import argparse
import sys
from pathlib import Path

from .config import get_settings
from .generation import Final, GenerationError, Token
from .service import RagService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragkb", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="create the database schema")
    sub.add_parser("reset", help="drop every indexed document")
    sub.add_parser("list", help="list indexed documents")
    ingest = sub.add_parser("ingest", help="index a file or a folder of .md/.txt files")
    ingest.add_argument("path", type=Path)
    for name in ("ask", "search"):
        cmd = sub.add_parser(name)
        cmd.add_argument("question")
        cmd.add_argument("-k", "--top-k", type=int)
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("ragkb.api:create_app", factory=True, host=args.host, port=args.port)
        return 0

    service = RagService.from_settings(get_settings())
    service.store.open()
    try:
        if args.command == "reset":
            service.store.reset()
            print("Index dropped.")
            return 0
        service.store.init()
        if args.command == "init":
            print("Schema ready.")
        elif args.command == "list":
            for doc in service.documents():
                print(f"{doc.chunks:4d} chunks  {doc.title}  ({doc.source})")
        elif args.command == "ingest":
            if not args.path.exists():
                print(f"{args.path} does not exist", file=sys.stderr)
                return 1
            results = service.ingest_path(args.path)
            for r in results:
                print(
                    f"{'indexed  ' if r.changed else 'unchanged'} {r.chunks:4d} chunks  {r.source}"
                )
            if not results:
                print("No .md or .txt files found.", file=sys.stderr)
                return 1
        elif args.command == "search":
            for i, c in enumerate(service.search(args.question, top_k=args.top_k), start=1):
                print(f"[{i}] {c.title} / {c.heading}  ({'+'.join(c.matched_by)}, {c.score:.4f})")
                print(f"    {c.content[:160].replace(chr(10), ' ')}")
        elif args.command == "ask":
            chunks, events = service.ask(args.question, top_k=args.top_k)
            try:
                for event in events:
                    if isinstance(event, Token):
                        print(event.text, end="", flush=True)
                    elif isinstance(event, Final):
                        cited = sorted(
                            {c.source_index for s in event.answer.segments for c in s.citations}
                        )
                        print("\n\nSources:")
                        for index in cited:
                            print(f"  - {chunks[index].title} / {chunks[index].heading}")
                        if not cited:
                            print("  (none cited)")
            except GenerationError as exc:
                print(f"\n{exc}", file=sys.stderr)
                return 1
        return 0
    finally:
        service.store.close()


if __name__ == "__main__":
    sys.exit(main())
