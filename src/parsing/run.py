"""Parse runner orchestrator.

Dispatches document files to the appropriate parsing modules based on file
type and YAML configuration, then saves the combined result as parquet.
"""

import glob
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Default parser mappings for common file types
DEFAULT_PARSER_MAP: Dict[str, Dict[str, str]] = {
    "pdf": {"module_type": "langchain_parse", "parse_method": "pdfminer"},
    "csv": {"module_type": "langchain_parse", "parse_method": "csv"},
    "md": {"module_type": "langchain_parse", "parse_method": "unstructuredmarkdown"},
    "html": {"module_type": "langchain_parse", "parse_method": "bshtml"},
    "xml": {"module_type": "langchain_parse", "parse_method": "unstructuredxml"},
}


def _get_file_extension(filepath: str) -> str:
    """Extract the lowercase file extension without the dot."""
    return Path(filepath).suffix.lstrip(".").lower()


def _get_last_modified(filepath: str) -> datetime:
    """Get the last modified datetime of a file."""
    timestamp = os.path.getmtime(filepath)
    return datetime.fromtimestamp(timestamp)


def _parse_langchain(
    file_paths: List[str], parse_method: str, **kwargs: Any
) -> Tuple[List[str], List[str], List[int], List[datetime]]:
    """Parse documents using LangChain document loaders.

    Args:
        file_paths: List of file paths to parse.
        parse_method: LangChain loader method name.
        **kwargs: Additional arguments for the loader.

    Returns:
        Tuple of (texts, paths, pages, last_modified_datetimes).
    """
    texts: List[str] = []
    paths: List[str] = []
    pages: List[int] = []
    last_modified: List[datetime] = []

    for filepath in file_paths:
        try:
            loader = _get_langchain_loader(filepath, parse_method, **kwargs)
            documents = loader.load()

            for i, doc in enumerate(documents):
                content = doc.page_content.strip()
                if content:
                    texts.append(content)
                    paths.append(filepath)
                    pages.append(doc.metadata.get("page", i))
                    last_modified.append(_get_last_modified(filepath))

            logger.debug("Parsed %s: %d chunks", filepath, len(documents))
        except Exception as e:
            logger.warning("Failed to parse %s with %s: %s", filepath, parse_method, e)

    return texts, paths, pages, last_modified


def _get_langchain_loader(
    filepath: str, parse_method: str, **kwargs: Any
) -> Any:
    """Instantiate the appropriate LangChain document loader.

    Args:
        filepath: Path to the document file.
        parse_method: Name of the parsing method/loader.
        **kwargs: Additional arguments for the loader.

    Returns:
        A LangChain document loader instance.

    Raises:
        ValueError: If the parse method is not supported.
    """
    if parse_method == "pdfminer":
        from langchain_community.document_loaders import PDFMinerLoader

        return PDFMinerLoader(filepath, **kwargs)
    elif parse_method == "csv":
        from langchain_community.document_loaders import CSVLoader

        return CSVLoader(filepath, **kwargs)
    elif parse_method == "unstructuredmarkdown":
        from langchain_community.document_loaders import UnstructuredMarkdownLoader

        return UnstructuredMarkdownLoader(filepath, **kwargs)
    elif parse_method == "bshtml":
        from langchain_community.document_loaders import BSHTMLLoader

        return BSHTMLLoader(filepath, **kwargs)
    elif parse_method == "unstructuredxml":
        from langchain_community.document_loaders import UnstructuredXMLLoader

        return UnstructuredXMLLoader(filepath, **kwargs)
    elif parse_method == "directory":
        from langchain_community.document_loaders import DirectoryLoader

        directory = str(Path(filepath).parent)
        return DirectoryLoader(directory, **kwargs)
    else:
        raise ValueError(
            f"Unsupported parse method: {parse_method}. "
            f"Supported: pdfminer, csv, unstructuredmarkdown, bshtml, unstructuredxml, directory"
        )


def run_parser(
    modules_config: List[Dict[str, Any]],
    data_path_glob: str,
    project_dir: str,
    all_files: bool = False,
) -> pd.DataFrame:
    """Run the parsing pipeline on matched files.

    Dispatches files to configured parsing modules based on file type,
    saves per-type and combined parquet results, and generates a summary.

    Args:
        modules_config: List of module configurations from YAML, each with
            keys ``module_type``, ``file_type``, ``parse_method``, etc.
        data_path_glob: Glob pattern to match input document files.
        project_dir: Directory for saving output parquet files.
        all_files: If ``True``, parse all files with one module.

    Returns:
        Summary DataFrame with columns ``[module_name, module_params, execution_time]``.
    """
    matched_files = sorted(glob.glob(data_path_glob, recursive=True))
    if not matched_files:
        raise FileNotFoundError(
            f"No files matched the glob pattern: {data_path_glob}"
        )

    logger.info("Found %d files matching '%s'", len(matched_files), data_path_glob)

    # Group files by extension
    files_by_ext: Dict[str, List[str]] = {}
    for fp in matched_files:
        ext = _get_file_extension(fp)
        files_by_ext.setdefault(ext, []).append(fp)

    # Build module map from config
    module_map: Dict[str, Dict[str, Any]] = {}
    for mod_cfg in modules_config:
        file_type = mod_cfg.get("file_type", "all_files")
        module_map[file_type] = mod_cfg

    all_dfs: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, Any]] = []

    if all_files:
        # Use a single module for all files
        mod_cfg = modules_config[0]
        module_type = mod_cfg.get("module_type", "langchain_parse")
        parse_method = mod_cfg.get("parse_method", "pdfminer")
        extra_params = {
            k: v
            for k, v in mod_cfg.items()
            if k not in ("module_type", "file_type", "parse_method")
        }

        logger.info("Parsing all %d files with %s/%s", len(matched_files), module_type, parse_method)
        start = time.time()
        texts, paths, pages, last_mod = _parse_langchain(
            matched_files, parse_method, **extra_params
        )
        elapsed = time.time() - start

        df = pd.DataFrame(
            {
                "texts": texts,
                "path": paths,
                "page": pages,
                "last_modified_datetime": last_mod,
            }
        )
        all_dfs.append(df)
        summary_rows.append(
            {
                "module_name": f"{module_type}/{parse_method}",
                "module_params": extra_params,
                "execution_time": elapsed,
            }
        )
    else:
        # Per-file-type parsing
        for ext, ext_files in files_by_ext.items():
            if ext in module_map:
                mod_cfg = module_map[ext]
            elif ext in DEFAULT_PARSER_MAP:
                mod_cfg = DEFAULT_PARSER_MAP[ext].copy()
                logger.info("Using default parser for .%s files", ext)
            else:
                logger.warning("No parser configured for .%s files, skipping %d files", ext, len(ext_files))
                continue

            module_type = mod_cfg.get("module_type", "langchain_parse")
            parse_method = mod_cfg.get("parse_method", "pdfminer")
            extra_params = {
                k: v
                for k, v in mod_cfg.items()
                if k not in ("module_type", "file_type", "parse_method")
            }

            logger.info(
                "Parsing %d .%s files with %s/%s",
                len(ext_files), ext, module_type, parse_method,
            )
            start = time.time()
            texts, paths, pages, last_mod = _parse_langchain(
                ext_files, parse_method, **extra_params
            )
            elapsed = time.time() - start

            df = pd.DataFrame(
                {
                    "texts": texts,
                    "path": paths,
                    "page": pages,
                    "last_modified_datetime": last_mod,
                }
            )

            # Save per-type result
            per_type_path = Path(project_dir) / f"{ext}.parquet"
            df.to_parquet(per_type_path, index=False)
            logger.info("Saved %d rows to %s", len(df), per_type_path)

            all_dfs.append(df)
            summary_rows.append(
                {
                    "module_name": f"{module_type}/{parse_method}",
                    "module_params": extra_params,
                    "execution_time": elapsed,
                }
            )

    # Combine and save final result
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        output_path = Path(project_dir) / "parsed_result.parquet"
        combined_df.to_parquet(output_path, index=False)
        logger.info(
            "Combined parsed result: %d rows saved to %s",
            len(combined_df), output_path,
        )
    else:
        logger.warning("No data was parsed from any files.")

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = Path(project_dir) / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Saved parse summary to %s", summary_path)

    return summary_df
