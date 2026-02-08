"""Tests for core data models: Raw, Corpus, and QA."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corpus.schema import Corpus, QA, Raw
from src.sampling.sample import random_single_hop


def _make_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "raw_id": ["r1", "r2"],
            "contents": [
                "The capital of France is Paris. It is known for the Eiffel Tower.",
                "Python is a programming language created by Guido van Rossum.",
            ],
        }
    )


def _make_corpus_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["d1", "d2", "d3"],
            "contents": [
                "The capital of France is Paris.",
                "It is known for the Eiffel Tower.",
                "Python is a programming language.",
            ],
            "path": ["doc1.pdf", "doc1.pdf", "doc2.pdf"],
            "start_end_idx": [(0, 30), (31, 65), (0, 32)],
            "metadata": [{}, {}, {}],
        }
    )


class TestRaw:
    def test_init_with_dataframe(self) -> None:
        df = _make_raw_df()
        raw = Raw(raw_df=df)
        assert len(raw) == 2
        assert "raw_id" in raw.data.columns

    def test_init_empty(self) -> None:
        raw = Raw()
        assert len(raw) == 0

    def test_add(self) -> None:
        raw1 = Raw(raw_df=_make_raw_df())
        raw2 = Raw(raw_df=_make_raw_df())
        combined = raw1 + raw2
        assert len(combined) == 4

    def test_repr(self) -> None:
        raw = Raw(raw_df=_make_raw_df())
        assert "Raw(rows=2)" == repr(raw)


class TestCorpus:
    def test_init_with_dataframe(self) -> None:
        corpus = Corpus(corpus_df=_make_corpus_df())
        assert len(corpus) == 3

    def test_linked_raw(self) -> None:
        raw = Raw(raw_df=_make_raw_df())
        corpus = Corpus(corpus_df=_make_corpus_df(), linked_raw=raw)
        assert corpus.linked_raw is raw

    def test_sample(self) -> None:
        corpus = Corpus(corpus_df=_make_corpus_df())
        qa = corpus.sample(random_single_hop, n=2, random_state=42)
        assert isinstance(qa, QA)
        assert len(qa) == 2
        assert "qid" in qa.data.columns
        assert "retrieval_gt" in qa.data.columns

    def test_to_parquet(self, tmp_path: Path) -> None:
        corpus = Corpus(corpus_df=_make_corpus_df())
        save_path = str(tmp_path / "corpus.parquet")
        corpus.to_parquet(save_path)
        loaded = pd.read_parquet(save_path)
        assert len(loaded) == 3


class TestQA:
    def test_init_empty(self) -> None:
        qa = QA()
        assert len(qa) == 0

    def test_filter(self) -> None:
        qa_df = pd.DataFrame(
            {
                "qid": ["q1", "q2", "q3"],
                "query": ["What is Python?", "What is Java?", ""],
                "generation_gt": [["Python is a language"], ["Java is a language"], ["I don't know"]],
            }
        )
        qa = QA(qa_df=qa_df)

        # Filter out rows with empty queries
        filtered = qa.filter(lambda row: bool(row.get("query", "")))
        assert len(filtered) == 2

    def test_make_retrieval_gt_contents(self) -> None:
        corpus_df = _make_corpus_df()
        corpus = Corpus(corpus_df=corpus_df)

        qa_df = pd.DataFrame(
            {
                "qid": ["q1"],
                "retrieval_gt": [[["d1"]]],
            }
        )
        qa = QA(qa_df=qa_df, linked_corpus=corpus)
        qa_with_contents = qa.make_retrieval_gt_contents()

        contents = qa_with_contents.data["retrieval_gt_contents"].iloc[0]
        assert contents == [["The capital of France is Paris."]]

    def test_to_parquet(self, tmp_path: Path) -> None:
        corpus = Corpus(corpus_df=_make_corpus_df())
        qa_df = pd.DataFrame(
            {
                "qid": ["q1"],
                "query": ["What is Paris?"],
                "retrieval_gt": [[["d1"]]],
                "generation_gt": [["Paris is the capital of France"]],
            }
        )
        qa = QA(qa_df=qa_df, linked_corpus=corpus)

        qa_path = str(tmp_path / "qa.parquet")
        corpus_path = str(tmp_path / "corpus.parquet")
        qa.to_parquet(qa_path, corpus_path)

        assert Path(qa_path).exists()
        assert Path(corpus_path).exists()


class TestSampling:
    def test_random_single_hop(self) -> None:
        corpus_df = _make_corpus_df()
        result = random_single_hop(corpus_df, n=2, random_state=42)

        assert len(result) == 2
        assert "qid" in result.columns
        assert "retrieval_gt" in result.columns

        # Each retrieval_gt should be [[[doc_id]]] format
        for _, row in result.iterrows():
            gt = row["retrieval_gt"]
            assert isinstance(gt, list)
            assert len(gt) == 1
            assert isinstance(gt[0], list)
            assert len(gt[0]) == 1

    def test_random_single_hop_exceeds_corpus(self) -> None:
        corpus_df = _make_corpus_df()
        result = random_single_hop(corpus_df, n=100)
        assert len(result) == len(corpus_df)
