"""Passage sampling strategies for creating QA ground truth.

Sampling functions select passages from the corpus to serve as the basis
for QA pair generation. Each selected passage becomes a retrieval ground
truth entry.
"""

import logging
import uuid
from typing import Iterable, List

import pandas as pd

logger = logging.getLogger(__name__)


def random_single_hop(
    corpus_df: pd.DataFrame,
    n: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Randomly sample single passages as retrieval ground truth.

    Each sampled passage produces one QA entry where the retrieval ground
    truth is a single document (single-hop retrieval).

    Args:
        corpus_df: Corpus DataFrame with a ``doc_id`` column.
        n: Number of passages to sample. If ``n`` exceeds the corpus size,
            all passages are used.
        random_state: Random seed for reproducibility.

    Returns:
        DataFrame with columns ``[qid, retrieval_gt]`` where ``retrieval_gt``
        is a nested list ``[[[doc_id]]]`` for each entry.
    """
    if n > len(corpus_df):
        logger.warning(
            "Requested %d samples but corpus has only %d passages. "
            "Using all passages.",
            n, len(corpus_df),
        )
        n = len(corpus_df)

    sampled = corpus_df.sample(n=n, random_state=random_state)

    qids: List[str] = []
    retrieval_gts: List[List[List[str]]] = []

    for _, row in sampled.iterrows():
        qids.append(str(uuid.uuid4()))
        retrieval_gts.append([[row["doc_id"]]])

    result = pd.DataFrame({"qid": qids, "retrieval_gt": retrieval_gts})
    logger.info("Sampled %d single-hop passages for QA generation", len(result))
    return result


def range_single_hop(
    corpus_df: pd.DataFrame,
    idx_range: Iterable,
) -> pd.DataFrame:
    """Sample passages by index range as retrieval ground truth.

    Args:
        corpus_df: Corpus DataFrame with a ``doc_id`` column.
        idx_range: Iterable of integer indices to select from the corpus.

    Returns:
        DataFrame with columns ``[qid, retrieval_gt]``.
    """
    indices = list(idx_range)
    sampled = corpus_df.iloc[indices]

    qids: List[str] = []
    retrieval_gts: List[List[List[str]]] = []

    for _, row in sampled.iterrows():
        qids.append(str(uuid.uuid4()))
        retrieval_gts.append([[row["doc_id"]]])

    result = pd.DataFrame({"qid": qids, "retrieval_gt": retrieval_gts})
    logger.info("Sampled %d passages by index range", len(result))
    return result
