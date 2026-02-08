#!/usr/bin/env python3
"""
Run the full AutoRAG data creation pipeline.

Takes raw documents and produces QA and Corpus parquet files
suitable for AutoRAG evaluation.

Usage:
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --config config/pipeline_config.yaml --num-samples 50
    python scripts/run_pipeline.py --help

Environment Variables:
    OPENAI_API_KEY: Required for query and answer generation steps.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.helpers import load_yaml_config, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the pipeline YAML configuration file.",
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        default="data/output",
        help="Project directory for intermediate and final outputs (default: data/output).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Override the number of QA samples (default: from config).",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip LLM-based query and answer generation (for testing parsing/chunking only).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    config = load_yaml_config(args.config)
    project_dir = args.project_dir
    Path(project_dir).mkdir(parents=True, exist_ok=True)

    # ── Step 1: Document Parsing ──────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 1: Document Parsing")
    logger.info("=" * 60)

    from src.parsing.parser import Parser

    parse_cfg = config.get("parsing", {})
    data_path_glob = parse_cfg.get("data_path_glob", "data/raw/*")
    all_files = parse_cfg.get("all_files", False)

    parse_dir = str(Path(project_dir) / "parsed")
    Path(parse_dir).mkdir(parents=True, exist_ok=True)

    # Write a temporary parse YAML from the config
    parse_modules = parse_cfg.get("modules", [])
    if not parse_modules:
        logger.error("No parsing modules defined in config.")
        sys.exit(1)

    import yaml

    parse_yaml_path = str(Path(parse_dir) / "parse_config.yaml")
    with open(parse_yaml_path, "w") as f:
        yaml.dump({"modules": parse_modules}, f)

    parser_inst = Parser(data_path_glob=data_path_glob, project_dir=parse_dir)
    parser_inst.start_parsing(yaml_path=parse_yaml_path, all_files=all_files)

    parsed_parquet = Path(parse_dir) / "parsed_result.parquet"
    if not parsed_parquet.exists():
        logger.error("Parsing produced no output. Check your data_path_glob and input files.")
        sys.exit(1)

    logger.info("Parsing complete: %s", parsed_parquet)

    # ── Step 2: Document Chunking ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 2: Document Chunking")
    logger.info("=" * 60)

    from src.chunking.chunker import Chunker

    chunk_cfg = config.get("chunking", {})
    chunk_modules = chunk_cfg.get("modules", [])
    if not chunk_modules:
        logger.error("No chunking modules defined in config.")
        sys.exit(1)

    chunk_dir = str(Path(project_dir) / "chunked")
    Path(chunk_dir).mkdir(parents=True, exist_ok=True)

    chunk_yaml_path = str(Path(chunk_dir) / "chunk_config.yaml")
    with open(chunk_yaml_path, "w") as f:
        yaml.dump({"modules": chunk_modules}, f)

    chunker = Chunker.from_parquet(str(parsed_parquet), project_dir=chunk_dir)
    chunker.start_chunking(yaml_path=chunk_yaml_path)

    # Use the first chunking result
    chunk_parquet = Path(chunk_dir) / "0.parquet"
    if not chunk_parquet.exists():
        logger.error("Chunking produced no output.")
        sys.exit(1)

    logger.info("Chunking complete: %s", chunk_parquet)

    # ── Step 3: Corpus Instantiation ──────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 3: Corpus Instantiation")
    logger.info("=" * 60)

    import pandas as pd
    from src.corpus.schema import Raw, Corpus

    raw_df = pd.read_parquet(parsed_parquet)
    raw = Raw(raw_df=raw_df)

    corpus_df = pd.read_parquet(chunk_parquet)
    corpus = Corpus(corpus_df=corpus_df, linked_raw=raw)
    logger.info("Corpus created: %s", corpus)

    # ── Step 4: Passage Sampling ──────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 4: Passage Sampling")
    logger.info("=" * 60)

    from src.sampling.sample import random_single_hop

    qa_cfg = config.get("qa_generation", {})
    num_samples = args.num_samples or qa_cfg.get("num_samples", 100)
    random_state = qa_cfg.get("random_state", 42)

    qa = corpus.sample(random_single_hop, n=num_samples, random_state=random_state)
    logger.info("Sampled %d passages for QA generation", len(qa))

    if args.skip_generation:
        logger.info("Skipping LLM generation steps (--skip-generation).")
        output_cfg = config.get("output", {})
        qa_path = output_cfg.get("qa_save_path", str(Path(project_dir) / "qa.parquet"))
        corpus_path = output_cfg.get("corpus_save_path", str(Path(project_dir) / "corpus.parquet"))
        Path(qa_path).parent.mkdir(parents=True, exist_ok=True)
        Path(corpus_path).parent.mkdir(parents=True, exist_ok=True)
        qa.to_parquet(qa_path, corpus_path)
        logger.info("Pipeline complete (generation skipped).")
        logger.info("  QA:     %s", qa_path)
        logger.info("  Corpus: %s", corpus_path)
        return

    # ── Step 5: Query Generation ──────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 5: Query Generation")
    logger.info("=" * 60)

    import os
    from openai import AsyncOpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY environment variable is required for query generation.")
        sys.exit(1)

    client = AsyncOpenAI(api_key=api_key)

    query_cfg = qa_cfg.get("query", {})
    query_type = query_cfg.get("type", "factoid")
    query_model = query_cfg.get("model_name", "gpt-4o-2024-08-06")
    query_lang = query_cfg.get("lang", "en")
    query_batch_size = query_cfg.get("batch_size", 32)

    # Populate passage contents for query generation
    qa = qa.make_retrieval_gt_contents()

    if query_type == "factoid":
        from src.query_generation.openai_gen_query import factoid_query_gen
        query_fn = factoid_query_gen
    elif query_type == "concept_completion":
        from src.query_generation.openai_gen_query import concept_completion_query_gen
        query_fn = concept_completion_query_gen
    else:
        logger.error("Unknown query type: %s", query_type)
        sys.exit(1)

    qa = qa.batch_apply(
        query_fn,
        batch_size=query_batch_size,
        client=client,
        model_name=query_model,
        lang=query_lang,
    )
    logger.info("Query generation complete: %d queries", len(qa))

    # ── Step 6: Answer Generation ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Step 6: Answer Generation")
    logger.info("=" * 60)

    from src.answer_generation.openai_gen_gt import make_basic_gen_gt, make_concise_gen_gt

    answer_cfg = qa_cfg.get("answer", {})
    answer_types = answer_cfg.get("types", ["basic"])
    answer_model = answer_cfg.get("model_name", "gpt-4o-2024-08-06")
    answer_lang = answer_cfg.get("lang", "en")
    answer_batch_size = answer_cfg.get("batch_size", 32)

    answer_fn_map = {
        "basic": make_basic_gen_gt,
        "concise": make_concise_gen_gt,
    }

    for answer_type in answer_types:
        answer_fn = answer_fn_map.get(answer_type)
        if not answer_fn:
            logger.warning("Unknown answer type '%s', skipping.", answer_type)
            continue

        logger.info("Generating %s answers...", answer_type)
        qa = qa.batch_apply(
            answer_fn,
            batch_size=answer_batch_size,
            client=client,
            model_name=answer_model,
            lang=answer_lang,
        )

    logger.info("Answer generation complete")

    # ── Step 7: Quality Filtering and Export ───────────────────────────
    logger.info("=" * 60)
    logger.info("Step 7: Quality Filtering and Export")
    logger.info("=" * 60)

    filter_cfg = config.get("filtering", {})

    # Don't-know filter
    dontknow_cfg = filter_cfg.get("dontknow", {})
    dontknow_method = dontknow_cfg.get("method", "rule_based")
    dontknow_lang = dontknow_cfg.get("lang", "en")

    if dontknow_method == "rule_based":
        from src.filtering.dontknow import dontknow_filter_rule_based
        qa = qa.filter(dontknow_filter_rule_based, lang=dontknow_lang)
    elif dontknow_method == "openai":
        from src.filtering.dontknow import dontknow_filter_openai
        dontknow_model = dontknow_cfg.get("model_name", "gpt-4o-mini-2024-07-18")
        qa = qa.batch_filter(
            dontknow_filter_openai,
            client=client,
            model_name=dontknow_model,
            lang=dontknow_lang,
        )

    # Optional: Passage dependency filter
    passage_dep_cfg = filter_cfg.get("passage_dependency")
    if passage_dep_cfg:
        from src.filtering.passage_dependency import passage_dependency_filter_openai
        pd_model = passage_dep_cfg.get("model_name", "gpt-4o-mini-2024-07-18")
        pd_lang = passage_dep_cfg.get("lang", "en")
        qa = qa.batch_filter(
            passage_dependency_filter_openai,
            client=client,
            model_name=pd_model,
            lang=pd_lang,
        )

    # Export
    output_cfg = config.get("output", {})
    qa_path = output_cfg.get("qa_save_path", str(Path(project_dir) / "qa.parquet"))
    corpus_path = output_cfg.get("corpus_save_path", str(Path(project_dir) / "corpus.parquet"))

    Path(qa_path).parent.mkdir(parents=True, exist_ok=True)
    Path(corpus_path).parent.mkdir(parents=True, exist_ok=True)

    qa.to_parquet(qa_path, corpus_path)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("  QA dataset:     %s (%d rows)", qa_path, len(qa))
    logger.info("  Corpus dataset:  %s", corpus_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
