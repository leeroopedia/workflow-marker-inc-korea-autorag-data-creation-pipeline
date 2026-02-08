#!/usr/bin/env python3
"""
Parse raw documents into a structured DataFrame.

Standalone script for Step 1 of the pipeline. Useful when you want
to iterate on parsing configuration independently.

Usage:
    python scripts/parse_documents.py --data-glob "data/raw/*.pdf" --config config/parse_config.yaml
    python scripts/parse_documents.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parsing.parser import Parser
from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-glob",
        type=str,
        required=True,
        help='Glob pattern for input documents (e.g., "data/raw/*.pdf").',
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the parse YAML configuration.",
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        default="data/output/parsed",
        help="Output directory (default: data/output/parsed).",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Parse all files with a single module instead of per-type dispatch.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    logger.info("Starting document parsing...")
    logger.info("  Data glob:   %s", args.data_glob)
    logger.info("  Config:      %s", args.config)
    logger.info("  Output dir:  %s", args.project_dir)

    p = Parser(data_path_glob=args.data_glob, project_dir=args.project_dir)
    summary = p.start_parsing(yaml_path=args.config, all_files=args.all_files)

    logger.info("Parsing complete. Summary:")
    for _, row in summary.iterrows():
        logger.info(
            "  %s: %.2fs", row["module_name"], row["execution_time"]
        )


if __name__ == "__main__":
    main()
