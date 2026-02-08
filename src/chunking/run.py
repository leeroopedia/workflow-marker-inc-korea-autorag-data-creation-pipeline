"""Chunk runner orchestrator.

Applies configured chunking strategies to parsed documents and saves
per-module results as parquet files.
"""

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Filename prefix templates for different languages
FILE_NAME_TEMPLATES: Dict[str, str] = {
    "en": "file_name: {filename}\n contents: {content}",
    "ko": "파일 제목: {filename}\n 내용: {content}",
    "ja": "ファイル名: {filename}\n 内容: {content}",
}


def _make_metadata(row: pd.Series) -> Dict[str, str]:
    """Extract metadata from a parsed row."""
    meta: Dict[str, str] = {}
    if "page" in row.index:
        meta["page"] = str(row["page"])
    if "last_modified_datetime" in row.index:
        meta["last_modified_datetime"] = str(row["last_modified_datetime"])
    if "path" in row.index:
        meta["path"] = str(row["path"])
    return meta


def _chunk_text(
    text: str,
    chunk_method: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    **kwargs: Any,
) -> List[str]:
    """Split text into chunks using the specified method.

    Args:
        text: Input text to chunk.
        chunk_method: Chunking algorithm name.
        chunk_size: Target chunk size in tokens/characters.
        chunk_overlap: Overlap between chunks.
        **kwargs: Additional parameters for specific chunk methods.

    Returns:
        List of text chunks.
    """
    if chunk_method == "token":
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        return splitter.split_text(text)

    elif chunk_method == "sentence":
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_text(text)

    elif chunk_method == "recursive":
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return splitter.split_text(text)

    else:
        # Fallback: simple fixed-size chunking
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start = end - chunk_overlap if chunk_overlap < chunk_size else end
        return chunks


def run_chunker(
    modules_config: List[Dict[str, Any]],
    parsed_result: pd.DataFrame,
    project_dir: str,
) -> pd.DataFrame:
    """Run configured chunking modules on parsed results.

    Each module configuration produces a separate parquet output file
    (``0.parquet``, ``1.parquet``, etc.) in the project directory.

    Args:
        modules_config: List of module configurations from YAML, each with
            keys like ``module_type``, ``chunk_method``, ``chunk_size``, etc.
        parsed_result: Parsed DataFrame from the parsing stage with columns
            ``[texts, path, page, last_modified_datetime]``.
        project_dir: Directory for saving chunk results.

    Returns:
        Summary DataFrame with columns ``[module_name, module_params, execution_time]``.
    """
    summary_rows: List[Dict[str, Any]] = []

    for idx, mod_cfg in enumerate(modules_config):
        chunk_method = mod_cfg.get("chunk_method", "token")
        chunk_size = mod_cfg.get("chunk_size", 512)
        chunk_overlap = mod_cfg.get("chunk_overlap", 64)
        add_file_name: Optional[str] = mod_cfg.get("add_file_name")
        extra_params = {
            k: v
            for k, v in mod_cfg.items()
            if k not in ("module_type", "chunk_method", "chunk_size", "chunk_overlap", "add_file_name")
        }

        logger.info(
            "Running chunker module %d: method=%s, size=%d, overlap=%d",
            idx, chunk_method, chunk_size, chunk_overlap,
        )

        doc_ids: List[str] = []
        contents: List[str] = []
        paths: List[str] = []
        start_end_idxs: List[Tuple[int, int]] = []
        metadata_list: List[Dict[str, str]] = []

        start_time = time.time()

        for _, row in parsed_result.iterrows():
            text = row.get("texts", "")
            if not text or not isinstance(text, str):
                continue

            chunks = _chunk_text(
                text,
                chunk_method=chunk_method,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                **extra_params,
            )

            row_path = str(row.get("path", ""))
            row_meta = _make_metadata(row)
            filename = Path(row_path).name if row_path else ""

            current_pos = 0
            for chunk in chunks:
                chunk_start = text.find(chunk, current_pos)
                if chunk_start == -1:
                    chunk_start = current_pos
                chunk_end = chunk_start + len(chunk)
                current_pos = chunk_start + 1

                # Optionally prepend filename
                final_content = chunk
                if add_file_name and filename:
                    template = FILE_NAME_TEMPLATES.get(add_file_name, FILE_NAME_TEMPLATES["en"])
                    final_content = template.format(filename=filename, content=chunk)

                doc_ids.append(str(uuid.uuid4()))
                contents.append(final_content)
                paths.append(row_path)
                start_end_idxs.append((chunk_start, chunk_end))
                metadata_list.append(row_meta)

        elapsed = time.time() - start_time

        chunk_df = pd.DataFrame(
            {
                "doc_id": doc_ids,
                "contents": contents,
                "path": paths,
                "start_end_idx": start_end_idxs,
                "metadata": metadata_list,
            }
        )

        output_path = Path(project_dir) / f"{idx}.parquet"
        chunk_df.to_parquet(output_path, index=False)
        logger.info(
            "Module %d: %d chunks saved to %s (%.2fs)",
            idx, len(chunk_df), output_path, elapsed,
        )

        summary_rows.append(
            {
                "module_name": f"{chunk_method}",
                "module_params": {
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    **extra_params,
                },
                "execution_time": elapsed,
            }
        )

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(project_dir) / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved chunk summary to %s", summary_path)

    return summary_df
