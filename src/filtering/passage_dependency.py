"""Filter to remove passage-dependent questions.

Questions that can only be understood in the context of the source passage
(e.g., "What is the highest score in the table?") are not suitable for
RAG evaluation because they require specific passage context to make sense.
"""

import logging
from typing import Any, Dict

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class PassageDependencyResponse(BaseModel):
    """Structured LLM response for passage dependency classification."""
    is_passage_dependent: bool


async def passage_dependency_filter_openai(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-mini-2024-07-18",
    lang: str = "en",
) -> bool:
    """Filter out questions that depend on the source passage to be understood.

    A good RAG question should make sense on its own without requiring the
    reader to have seen the source passage. This filter removes questions
    that reference "the text", "the table", "the passage", etc.

    Args:
        row: QA row dict with ``query`` column.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code.

    Returns:
        ``True`` to keep the row (passage-independent question),
        ``False`` to discard it (passage-dependent question).
    """
    query = row.get("query", "")
    if not query:
        return False

    prompt_by_lang = {
        "en": (
            "Determine if the following question is passage-dependent. "
            "A passage-dependent question only makes sense when reading a specific "
            "passage (e.g., 'What is the highest score in the table?' or "
            "'According to the text, what happened?'). "
            "A passage-independent question makes sense on its own "
            "(e.g., 'What is the capital of France?').\n\n"
            f"Question: {query}"
        ),
        "ko": (
            "다음 질문이 문단 의존적인지 판단하세요. "
            "문단 의존적 질문은 특정 문단을 읽어야만 이해할 수 있는 질문입니다. "
            "문단 독립적 질문은 그 자체로 이해할 수 있는 질문입니다.\n\n"
            f"질문: {query}"
        ),
        "ja": (
            "以下の質問が文章依存かどうかを判断してください。"
            "文章依存の質問は特定の文章を読まなければ理解できない質問です。"
            "文章独立の質問はそれ自体で理解できる質問です。\n\n"
            f"質問: {query}"
        ),
    }
    prompt = prompt_by_lang.get(lang, prompt_by_lang["en"])

    try:
        response = await client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": "Classify whether a question requires a specific passage context to be understood."},
                {"role": "user", "content": prompt},
            ],
            response_format=PassageDependencyResponse,
        )
        parsed = response.choices[0].message.parsed
        if parsed and parsed.is_passage_dependent:
            return False
        return True
    except Exception as e:
        logger.warning("Passage dependency filter LLM call failed: %s", e)
        return True  # Keep on error
