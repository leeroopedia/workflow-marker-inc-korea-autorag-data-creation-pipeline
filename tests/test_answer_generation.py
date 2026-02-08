"""Tests for answer generation utilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer_generation.base import add_gen_gt


class TestAddGenGt:
    def test_creates_list_when_missing(self) -> None:
        row = {"qid": "q1"}
        result = add_gen_gt(row, "Paris")
        assert result["generation_gt"] == ["Paris"]

    def test_converts_string_to_list(self) -> None:
        row = {"qid": "q1", "generation_gt": "Paris"}
        result = add_gen_gt(row, "The capital of France")
        assert result["generation_gt"] == ["Paris", "The capital of France"]

    def test_appends_to_list(self) -> None:
        row = {"qid": "q1", "generation_gt": ["Paris"]}
        result = add_gen_gt(row, "The capital of France")
        assert result["generation_gt"] == ["Paris", "The capital of France"]

    def test_handles_none(self) -> None:
        row = {"qid": "q1", "generation_gt": None}
        result = add_gen_gt(row, "Paris")
        assert result["generation_gt"] == ["Paris"]
