#!/usr/bin/env python3
"""
Chunk parsed documents into passages.

Standalone script for Step 2 of the pipeline. Useful for experimenting
with different chunking strategies.

Usage:
    python scripts/chunk_documents.py --input data/output/parsed/parsed_result.parquet --config config/chunk_config.yaml
    python scripts/chunk_documents.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.chunker import Chunker
from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to parsed_result.parquet from the parsing step.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the chunk YAML configuration.",
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        default="data/output/chunked",
        help="Output directory (default: data/output/chunked).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    logger.info("Starting document chunking...")
    logger.info("  Input:      %s", args.input)
    logger.info("  Config:     %s", args.config)
    logger.info("  Output dir: %s", args.project_dir)

    chunker = Chunker.from_parquet(args.input, project_dir=args.project_dir)
    summary = chunker.start_chunking(yaml_path=args.config)

    logger.info("Chunking complete. Summary:")
    for _, row in summary.iterrows():
        logger.info(
            "  %s: %.2fs", row["module_name"], row["execution_time"]
        )


if __name__ == "__main__":
    main()
