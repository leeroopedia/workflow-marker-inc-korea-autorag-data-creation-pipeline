"""Filters to remove QA pairs where the LLM could not produce a valid answer.

Detects "I don't know" style answers using either rule-based pattern matching
or LLM-based classification.
"""

import logging
from typing import Any, Dict, List

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Phrases indicating the LLM could not answer the question
DONT_KNOW_PHRASES: Dict[str, List[str]] = {
    "en": [
        "I don't know",
        "I do not know",
        "Don't know",
        "Do not know",
        "cannot be determined",
        "not enough information",
        "cannot answer",
        "no information",
        "not mentioned",
        "not provided",
        "not specified",
        "is not clear",
        "unclear from",
        "impossible to determine",
    ],
    "ko": [
        "몰라요",
        "모르겠습니다",
        "모릅니다",
        "알 수 없습니다",
        "알 수 없어요",
        "확인할 수 없습니다",
        "정보가 없습니다",
        "언급되지 않았습니다",
        "알려지지 않았습니다",
    ],
    "ja": [
        "知りません",
        "わかりません",
        "分かりません",
        "不明です",
        "確認できません",
        "情報がありません",
        "言及されていません",
    ],
}


def dontknow_filter_rule_based(
    row: Dict[str, Any],
    lang: str = "en",
) -> bool:
    """Filter out rows with "I don't know" answers using pattern matching.

    Checks if any answer in ``generation_gt`` contains a "don't know" phrase.

    Args:
        row: QA row dict with ``generation_gt`` column.
        lang: Language code (``"en"``, ``"ko"``, ``"ja"``).

    Returns:
        ``True`` to keep the row, ``False`` to discard it.
    """
    generation_gt = row.get("generation_gt", [])
    if not generation_gt:
        return False

    if isinstance(generation_gt, str):
        generation_gt = [generation_gt]

    phrases = DONT_KNOW_PHRASES.get(lang, DONT_KNOW_PHRASES["en"])

    for answer in generation_gt:
        answer_lower = str(answer).lower()
        for phrase in phrases:
            if phrase.lower() in answer_lower:
                return False

    return True


class DontKnowResponse(BaseModel):
    """Structured LLM response for don't-know classification."""
    is_dont_know: bool


async def dontknow_filter_openai(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-mini-2024-07-18",
    lang: str = "en",
) -> bool:
    """Filter out "I don't know" answers using an LLM classifier.

    Uses OpenAI to determine whether the generated answers indicate
    the model could not answer the question.

    Args:
        row: QA row dict with ``generation_gt`` column.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code.

    Returns:
        ``True`` to keep the row, ``False`` to discard it.
    """
    generation_gt = row.get("generation_gt", [])
    if not generation_gt:
        return False

    if isinstance(generation_gt, str):
        generation_gt = [generation_gt]

    answers_text = "\n".join(str(a) for a in generation_gt)

    prompt_by_lang = {
        "en": f'Do the following answers indicate "I don\'t know" or inability to answer?\n\nAnswers:\n{answers_text}',
        "ko": f'다음 답변들이 "모르겠습니다" 또는 답변 불가를 나타내나요?\n\n답변:\n{answers_text}',
        "ja": f'以下の回答は「分かりません」または回答不能を示していますか？\n\n回答:\n{answers_text}',
    }
    prompt = prompt_by_lang.get(lang, prompt_by_lang["en"])

    try:
        response = await client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": "Classify whether the answer indicates uncertainty or inability to answer."},
                {"role": "user", "content": prompt},
            ],
            response_format=DontKnowResponse,
        )
        parsed = response.choices[0].message.parsed
        if parsed and parsed.is_dont_know:
            return False
        return True
    except Exception as e:
        logger.warning("Dontknow filter LLM call failed: %s", e)
        return True  # Keep on error
