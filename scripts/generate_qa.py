#!/usr/bin/env python3
"""
Generate QA pairs from a chunked corpus.

Standalone script for Steps 3-7 of the pipeline. Requires parsed and
chunked data from previous steps, plus an OpenAI API key.

Usage:
    python scripts/generate_qa.py \\
        --parsed data/output/parsed/parsed_result.parquet \\
        --corpus data/output/chunked/0.parquet \\
        --num-samples 100 \\
        --lang en

    python scripts/generate_qa.py --help

Environment Variables:
    OPENAI_API_KEY: Required for LLM-based generation.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.helpers import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--parsed",
        type=str,
        required=True,
        help="Path to parsed_result.parquet.",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Path to chunked corpus parquet (e.g., 0.parquet).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of passages to sample for QA generation (default: 100).",
    )
    parser.add_argument(
        "--query-type",
        type=str,
        default="factoid",
        choices=["factoid", "concept_completion"],
        help="Type of question to generate (default: factoid).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-2024-08-06",
        help="OpenAI model for generation (default: gpt-4o-2024-08-06).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="en",
        choices=["en", "ko", "ja"],
        help="Language for prompts (default: en).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Async batch size for LLM calls (default: 32).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/output",
        help="Output directory for QA and corpus parquet files.",
    )
    parser.add_argument(
        "--skip-filter",
        action="store_true",
        help="Skip quality filtering step.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY environment variable is required.")
        sys.exit(1)

    import pandas as pd
    from openai import AsyncOpenAI

    from src.corpus.schema import Corpus, QA, Raw
    from src.sampling.sample import random_single_hop

    # Load data
    raw_df = pd.read_parquet(args.parsed)
    corpus_df = pd.read_parquet(args.corpus)

    raw = Raw(raw_df=raw_df)
    corpus = Corpus(corpus_df=corpus_df, linked_raw=raw)
    logger.info("Loaded corpus: %s", corpus)

    # Sample
    qa = corpus.sample(random_single_hop, n=args.num_samples)
    qa = qa.make_retrieval_gt_contents()
    logger.info("Sampled %d passages", len(qa))

    # Query generation
    client = AsyncOpenAI(api_key=api_key)

    if args.query_type == "factoid":
        from src.query_generation.openai_gen_query import factoid_query_gen
        query_fn = factoid_query_gen
    else:
        from src.query_generation.openai_gen_query import concept_completion_query_gen
        query_fn = concept_completion_query_gen

    logger.info("Generating %s queries with %s...", args.query_type, args.model)
    qa = qa.batch_apply(
        query_fn,
        batch_size=args.batch_size,
        client=client,
        model_name=args.model,
        lang=args.lang,
    )

    # Answer generation (basic + concise)
    from src.answer_generation.openai_gen_gt import make_basic_gen_gt, make_concise_gen_gt

    logger.info("Generating basic answers...")
    qa = qa.batch_apply(
        make_basic_gen_gt,
        batch_size=args.batch_size,
        client=client,
        model_name=args.model,
        lang=args.lang,
    )

    logger.info("Generating concise answers...")
    qa = qa.batch_apply(
        make_concise_gen_gt,
        batch_size=args.batch_size,
        client=client,
        model_name=args.model,
        lang=args.lang,
    )

    # Filtering
    if not args.skip_filter:
        from src.filtering.dontknow import dontknow_filter_rule_based

        logger.info("Applying don't-know filter...")
        qa = qa.filter(dontknow_filter_rule_based, lang=args.lang)

    # Export
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    qa_path = str(Path(args.output_dir) / "qa.parquet")
    corpus_path = str(Path(args.output_dir) / "corpus.parquet")

    qa.to_parquet(qa_path, corpus_path)

    logger.info("QA generation complete!")
    logger.info("  QA:     %s (%d rows)", qa_path, len(qa))
    logger.info("  Corpus: %s", corpus_path)


if __name__ == "__main__":
    main()
