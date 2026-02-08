"""Core data models for the pipeline: Raw, Corpus, and QA.

These three classes form a linked data pipeline:
    Raw (parsed documents) -> Corpus (chunked passages) -> QA (question-answer pairs)

Each layer maintains a read-only reference to its predecessor, enabling
ground truth tracing back to source documents.

Usage:
    raw = Raw(raw_df=parsed_df)
    corpus = Corpus(corpus_df=chunked_df, linked_raw=raw)
    qa = corpus.sample(random_single_hop, n=100)
    qa = qa.batch_apply(factoid_query_gen, client=client)
    qa = qa.batch_apply(make_basic_gen_gt, client=client)
    qa = qa.filter(dontknow_filter_rule_based, lang="en")
    qa.to_parquet("qa.parquet", "corpus.parquet")
"""

import asyncio
import logging
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _run_async(coro: Any) -> Any:
    """Run an async coroutine, handling the event loop lifecycle."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)


class Raw:
    """Represents parsed raw documents before chunking.

    Args:
        raw_df: DataFrame with columns ``[raw_id, contents]`` (at minimum).
            If not provided, an empty DataFrame is created.
    """

    def __init__(self, raw_df: Optional[pd.DataFrame] = None) -> None:
        if raw_df is not None:
            self.data = raw_df.copy()
        else:
            self.data = pd.DataFrame(columns=["raw_id", "contents"])

    def chunk(self, module_name: str, **module_params: Any) -> "Corpus":
        """Chunk raw documents into a Corpus using the specified module.

        Args:
            module_name: Name of the chunking module (e.g., ``"token"``, ``"sentence"``).
            **module_params: Parameters for the chunking module.

        Returns:
            A Corpus instance with chunked passages.
        """
        from src.chunking.run import _chunk_text

        doc_ids: List[str] = []
        contents: List[str] = []
        paths: List[str] = []
        start_end_idxs: List[tuple] = []
        metadata_list: List[Dict[str, str]] = []

        text_col = "contents" if "contents" in self.data.columns else "texts"

        for _, row in self.data.iterrows():
            text = row.get(text_col, "")
            if not text or not isinstance(text, str):
                continue

            chunks = _chunk_text(text, chunk_method=module_name, **module_params)
            current_pos = 0
            for chunk in chunks:
                chunk_start = text.find(chunk, current_pos)
                if chunk_start == -1:
                    chunk_start = current_pos
                chunk_end = chunk_start + len(chunk)
                current_pos = chunk_start + 1

                doc_ids.append(str(uuid.uuid4()))
                contents.append(chunk)
                paths.append(str(row.get("path", "")))
                start_end_idxs.append((chunk_start, chunk_end))
                metadata_list.append({})

        corpus_df = pd.DataFrame(
            {
                "doc_id": doc_ids,
                "contents": contents,
                "path": paths,
                "start_end_idx": start_end_idxs,
                "metadata": metadata_list,
            }
        )
        return Corpus(corpus_df=corpus_df, linked_raw=self)

    def __add__(self, other: "Raw") -> "Raw":
        """Concatenate two Raw instances."""
        combined = pd.concat([self.data, other.data], ignore_index=True)
        return Raw(raw_df=combined)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"Raw(rows={len(self.data)})"


class Corpus:
    """Represents a collection of chunked passages linked to source documents.

    Args:
        corpus_df: DataFrame with columns
            ``[doc_id, contents, path, start_end_idx, metadata]``.
        linked_raw: The Raw instance these passages were derived from.
    """

    def __init__(
        self,
        corpus_df: Optional[pd.DataFrame] = None,
        linked_raw: Optional[Raw] = None,
    ) -> None:
        if corpus_df is not None:
            self.data = corpus_df.copy()
        else:
            self.data = pd.DataFrame(
                columns=["doc_id", "contents", "path", "start_end_idx", "metadata"]
            )
        self._linked_raw = linked_raw

    @property
    def linked_raw(self) -> Optional[Raw]:
        """Read-only reference to the source Raw instance."""
        return self._linked_raw

    def sample(
        self,
        fn: Callable[[pd.DataFrame, Any], pd.DataFrame],
        **kwargs: Any,
    ) -> "QA":
        """Sample passages to create an initial QA dataset.

        The sampling function receives the corpus DataFrame and returns a
        DataFrame with columns ``[qid, retrieval_gt]``.

        Args:
            fn: Sampling function (e.g., ``random_single_hop``).
            **kwargs: Arguments passed to the sampling function.

        Returns:
            A QA instance with sampled retrieval ground truth.
        """
        qa_df = fn(self.data, **kwargs)
        return QA(qa_df=qa_df, linked_corpus=self)

    def to_parquet(self, save_path: str) -> None:
        """Save corpus data to a parquet file.

        Args:
            save_path: Output file path.
        """
        self.data.to_parquet(save_path, index=False)
        logger.info("Saved corpus (%d rows) to %s", len(self.data), save_path)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"Corpus(passages={len(self.data)})"


class QA:
    """Represents a QA dataset with queries, retrieval ground truth, and answers.

    Supports a fluent API for applying transformations:
        qa = qa.batch_apply(query_gen_fn, client=...).batch_apply(answer_gen_fn, client=...)

    Args:
        qa_df: DataFrame with columns like ``[qid, query, retrieval_gt, generation_gt]``.
        linked_corpus: The Corpus instance these QA pairs were derived from.
    """

    def __init__(
        self,
        qa_df: Optional[pd.DataFrame] = None,
        linked_corpus: Optional[Corpus] = None,
    ) -> None:
        if qa_df is not None:
            self.data = qa_df.copy()
        else:
            self.data = pd.DataFrame(
                columns=["qid", "query", "retrieval_gt", "generation_gt"]
            )
        self._linked_corpus = linked_corpus

    @property
    def linked_corpus(self) -> Optional[Corpus]:
        """Read-only reference to the source Corpus instance."""
        return self._linked_corpus

    def make_retrieval_gt_contents(self) -> "QA":
        """Populate the ``retrieval_gt_contents`` column.

        Maps document IDs in ``retrieval_gt`` to their actual text contents
        from the linked corpus.

        Returns:
            Updated QA instance with ``retrieval_gt_contents`` column.
        """
        if self._linked_corpus is None:
            raise ValueError(
                "Cannot resolve retrieval_gt_contents without a linked Corpus."
            )

        corpus_data = self._linked_corpus.data
        doc_id_to_content = dict(
            zip(corpus_data["doc_id"], corpus_data["contents"])
        )

        def _resolve_contents(retrieval_gt: List[List[str]]) -> List[List[str]]:
            return [
                [doc_id_to_content.get(doc_id, "") for doc_id in gt_list]
                for gt_list in retrieval_gt
            ]

        new_data = self.data.copy()
        new_data["retrieval_gt_contents"] = new_data["retrieval_gt"].apply(
            _resolve_contents
        )
        return QA(qa_df=new_data, linked_corpus=self._linked_corpus)

    def batch_apply(
        self,
        fn: Callable[[Dict, Any], Awaitable[Dict]],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> "QA":
        """Apply an async function to each row in batches.

        Used for query generation and answer generation steps.

        Args:
            fn: Async function that takes a row dict and returns a modified dict.
            batch_size: Number of concurrent async tasks per batch.
            **kwargs: Additional arguments passed to ``fn``.

        Returns:
            Updated QA instance with results from ``fn``.
        """

        async def _process_all() -> List[Dict]:
            rows = self.data.to_dict("records")
            results = []

            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                tasks = [fn(row, **kwargs) for row in batch]
                batch_results = await asyncio.gather(*tasks, return_exceptions=True)

                for j, result in enumerate(batch_results):
                    if isinstance(result, Exception):
                        logger.warning(
                            "Error processing row %d: %s", i + j, result
                        )
                        results.append(batch[j])
                    else:
                        results.append(result)

                logger.info(
                    "Processed batch %d-%d of %d",
                    i, min(i + batch_size, len(rows)), len(rows),
                )

            return results

        result_rows = _run_async(_process_all())
        new_data = pd.DataFrame(result_rows)
        return QA(qa_df=new_data, linked_corpus=self._linked_corpus)

    def filter(
        self,
        fn: Callable[[Dict, Any], bool],
        **kwargs: Any,
    ) -> "QA":
        """Filter rows using a synchronous predicate function.

        Args:
            fn: Function that takes a row dict and returns ``True`` to keep,
                ``False`` to discard.
            **kwargs: Additional arguments passed to ``fn``.

        Returns:
            Filtered QA instance.
        """
        rows = self.data.to_dict("records")
        kept = [row for row in rows if fn(row, **kwargs)]
        removed = len(rows) - len(kept)
        logger.info("Filter removed %d of %d rows (%d remaining)", removed, len(rows), len(kept))
        new_data = pd.DataFrame(kept) if kept else pd.DataFrame(columns=self.data.columns)
        return QA(qa_df=new_data, linked_corpus=self._linked_corpus)

    def batch_filter(
        self,
        fn: Callable[[Dict, Any], Awaitable[bool]],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> "QA":
        """Filter rows using an async predicate function in batches.

        Args:
            fn: Async function returning ``True`` to keep, ``False`` to discard.
            batch_size: Number of concurrent async tasks per batch.
            **kwargs: Additional arguments passed to ``fn``.

        Returns:
            Filtered QA instance.
        """

        async def _filter_all() -> List[Dict]:
            rows = self.data.to_dict("records")
            kept: List[Dict] = []

            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                tasks = [fn(row, **kwargs) for row in batch]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for row, result in zip(batch, results):
                    if isinstance(result, Exception):
                        logger.warning("Filter error, keeping row: %s", result)
                        kept.append(row)
                    elif result:
                        kept.append(row)

            return kept

        kept = _run_async(_filter_all())
        removed = len(self.data) - len(kept)
        logger.info("Batch filter removed %d of %d rows", removed, len(self.data))
        new_data = pd.DataFrame(kept) if kept else pd.DataFrame(columns=self.data.columns)
        return QA(qa_df=new_data, linked_corpus=self._linked_corpus)

    def to_parquet(self, qa_save_path: str, corpus_save_path: str) -> None:
        """Export QA and corpus data to parquet files.

        The QA file contains columns ``[qid, query, retrieval_gt, generation_gt]``.
        The corpus file contains the linked corpus data.

        Args:
            qa_save_path: Output path for the QA parquet file.
            corpus_save_path: Output path for the corpus parquet file.
        """
        # Select and export QA columns
        qa_columns = ["qid", "query", "retrieval_gt", "generation_gt"]
        available = [c for c in qa_columns if c in self.data.columns]
        qa_export = self.data[available]
        qa_export.to_parquet(qa_save_path, index=False)
        logger.info("Saved QA data (%d rows) to %s", len(qa_export), qa_save_path)

        # Export corpus
        if self._linked_corpus is not None:
            self._linked_corpus.to_parquet(corpus_save_path)
        else:
            logger.warning("No linked corpus to export.")

    def update_corpus(self, new_corpus: Corpus) -> "QA":
        """Replace the linked corpus reference.

        Args:
            new_corpus: New Corpus to link.

        Returns:
            Updated QA instance with new corpus reference.
        """
        return QA(qa_df=self.data, linked_corpus=new_corpus)

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        return f"QA(pairs={len(self.data)})"
