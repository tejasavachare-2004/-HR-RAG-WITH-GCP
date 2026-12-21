"""21 · ingest.py - build the local Qdrant collection."""

import argparse

from hr_assistant.ingestion import run_ingestion
from hr_assistant.logging_config import configure_logging


def main():
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild collections even if they already exist")
    parser.add_argument("--hr-only", action="store_true", help="only ingest the clean HR collection")
    args = parser.parse_args()

    run_ingestion(force=args.force, hr=True, noisy=False)
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
