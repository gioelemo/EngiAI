#!/usr/bin/env python3
"""Write the CAD part log as CSV, for analysing a study.

One row per event: every part created, edited, undone, restored, proposed,
accepted, rejected or exported, and every build that failed, with who did it,
which model, the edit mode, the browser session and the answer it belongs to.
The columns are in ``src/cad/study_export.py``.

Reads the database the app uses (``DATABASE_URL``, else SQLite at
``data/conversations.db``), and says which one it reached.

Usage:
    python scripts/export_cad_log.py --all --out cad_log.csv
    python scripts/export_cad_log.py --conversation <id> --out -   # to stdout
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cad.store import PartStore
from src.cad.study_export import events_csv
from src.ui.database import DatabaseManager

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--conversation", help="One conversation's id.")
    which.add_argument("--all", action="store_true", help="Every conversation.")
    parser.add_argument(
        "--out", required=True, help="The CSV file to write, or - for stdout."
    )
    args = parser.parse_args(argv)

    db = DatabaseManager()
    # With DATABASE_URL unset this is the local SQLite file; an empty log from
    # the wrong database would otherwise look like no events.
    logger.info("Connected to: %s", db.engine.url.render_as_string(hide_password=True))

    store = PartStore(db)
    conversation = None if args.all else args.conversation
    text = events_csv(store, conversation)
    rows = len(store.events(conversation_id=conversation))
    if args.out == "-":
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
    logger.info(
        "Wrote %d event%s%s",
        rows,
        "" if rows == 1 else "s",
        "" if args.out == "-" else f" to {args.out}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
