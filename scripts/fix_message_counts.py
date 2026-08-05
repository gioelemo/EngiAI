#!/usr/bin/env python3
"""Repair conversation.message_count values that drifted from the real totals.

A conversation is not written to the database until it has its first exchange,
so the opening user and assistant messages were inserted while no conversation
row existed. ``add_message`` can only increment a row that exists, and
``create_conversation`` used to start the counter at 0 -- leaving every
conversation short by exactly that opening pair.

The counting bug itself is fixed in ``DatabaseManager.create_conversation``.
This script corrects rows written before that fix. It is idempotent: running it
twice reports nothing to do the second time.

Usage:
    python scripts/fix_message_counts.py [--dry-run]
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ui.database import DatabaseManager

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing anything.",
    )
    args = parser.parse_args()

    db = DatabaseManager()

    # Say which database this actually reached. DatabaseManager falls back to
    # SQLite when PostgreSQL is unreachable, which is sensible for the app but
    # dangerous here: without this line a failed connection looks identical to
    # "nothing needed fixing", against a database that is not the one you meant.
    logger.info("Connected to: %s", db.engine.url.render_as_string(hide_password=True))

    if args.dry_run:
        conversations = db.get_all_conversations()
        drifted = {
            conv["id"]: (conv["message_count"], len(db.get_messages(conv["id"])))
            for conv in conversations
        }
        drifted = {k: v for k, v in drifted.items() if v[0] != v[1]}
    else:
        drifted = db.recount_conversation_messages()

    if not drifted:
        logger.info("All conversation message counts are already correct.")
        return 0

    verb = "would correct" if args.dry_run else "corrected"
    logger.info("%s %d conversation(s):", verb.capitalize(), len(drifted))
    for conv_id, (stored, actual) in sorted(drifted.items()):
        logger.info("  %s  %d -> %d", conv_id, stored, actual)

    return 0


if __name__ == "__main__":
    sys.exit(main())
