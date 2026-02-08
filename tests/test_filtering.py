"""Tests for quality filtering functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.filtering.dontknow import dontknow_filter_rule_based


class TestDontknowFilterRuleBased:
    def test_keeps_valid_answer(self) -> None:
        row = {"generation_gt": ["Paris is the capital of France."]}
        assert dontknow_filter_rule_based(row, lang="en") is True

    def test_filters_dont_know(self) -> None:
        row = {"generation_gt": ["I don't know the answer."]}
        assert dontknow_filter_rule_based(row, lang="en") is False

    def test_filters_do_not_know(self) -> None:
        row = {"generation_gt": ["I do not know."]}
        assert dontknow_filter_rule_based(row, lang="en") is False

    def test_filters_cannot_be_determined(self) -> None:
        row = {"generation_gt": ["This cannot be determined from the text."]}
        assert dontknow_filter_rule_based(row, lang="en") is False

    def test_filters_empty_generation(self) -> None:
        row = {"generation_gt": []}
        assert dontknow_filter_rule_based(row, lang="en") is False

    def test_keeps_valid_with_multiple_answers(self) -> None:
        row = {"generation_gt": ["Paris", "The capital is Paris"]}
        assert dontknow_filter_rule_based(row, lang="en") is True

    def test_filters_if_any_answer_is_dont_know(self) -> None:
        row = {"generation_gt": ["Paris", "I don't know"]}
        assert dontknow_filter_rule_based(row, lang="en") is False

    def test_korean_filter(self) -> None:
        row = {"generation_gt": ["모르겠습니다"]}
        assert dontknow_filter_rule_based(row, lang="ko") is False

    def test_japanese_filter(self) -> None:
        row = {"generation_gt": ["わかりません"]}
        assert dontknow_filter_rule_based(row, lang="ja") is False

    def test_case_insensitive(self) -> None:
        row = {"generation_gt": ["I DON'T KNOW"]}
        assert dontknow_filter_rule_based(row, lang="en") is False
