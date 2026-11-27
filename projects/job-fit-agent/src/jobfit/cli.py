"""Command line.

jobfit analyze POSTING --profile DIR [--thread ID]   run until the review checkpoint
jobfit resume THREAD --profile DIR --approve [...]   continue a paused run
"""

import argparse
import sqlite3
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import build_graph
from .llm import Settings, build_model
from .profile import Profile
from .report import render_report
from .schemas import ReviewDecision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobfit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="assess a posting against a profile")
    analyze.add_argument("posting", type=Path)
    analyze.add_argument("--thread", help="run id (generated if omitted)")
    resume = sub.add_parser("resume", help="answer the review checkpoint of a paused run")
    resume.add_argument("thread")
    decision = resume.add_mutually_exclusive_group(required=True)
    decision.add_argument("--approve", action="store_true")
    decision.add_argument("--reject", action="store_true")
    resume.add_argument("--emphasis", nargs="*", default=[], help="skills to lead with")
    resume.add_argument("--notes", default="")
    resume.add_argument("--language", default="English")
    for cmd in (analyze, resume):
        cmd.add_argument("--profile", type=Path, required=True, help="folder of .md/.txt files")
    args = parser.parse_args(argv)

    settings = Settings()
    try:
        profile = Profile.load(args.profile)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    db = Path(settings.checkpoint_db)
    db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db, check_same_thread=False) as connection:
        graph = build_graph(build_model(settings), profile, checkpointer=SqliteSaver(connection))

        if args.command == "analyze":
            if not args.posting.is_file():
                print(f"posting not found: {args.posting}", file=sys.stderr)
                return 1
            thread = args.thread or uuid.uuid4().hex[:8]
            config = {"configurable": {"thread_id": thread}}
            graph.invoke({"posting": args.posting.read_text(encoding="utf-8")}, config)
            state = graph.get_state(config).values
            print(render_report(state["requirements"], state["assessment"], state["score"]))
            print(
                f"Paused for review. Continue with:\n  jobfit resume {thread} "
                f"--profile {args.profile} --approve --emphasis <skills>"
            )
            return 0

        config = {"configurable": {"thread_id": args.thread}}
        snapshot = graph.get_state(config)
        if not snapshot.next:
            print(f"No paused run with id '{args.thread}'.", file=sys.stderr)
            return 1
        answer = ReviewDecision(
            approved=args.approve, emphasis=args.emphasis, notes=args.notes, language=args.language
        )
        state = graph.invoke(Command(resume=answer.model_dump()), config)
        if not answer.approved:
            print("Run closed without a letter.")
            return 0
        print(state["letter"])
        if state["letter_warnings"]:
            print(
                "\nCheck before sending. The letter mentions skills assessed as missing: "
                + ", ".join(state["letter_warnings"]),
                file=sys.stderr,
            )
        return 0


if __name__ == "__main__":
    sys.exit(main())
