"""OpenAI-based ground truth answer generation.

Generates reference answers for query-passage pairs using OpenAI's chat API,
producing ground truth for evaluation.

Usage:
    from openai import AsyncOpenAI
    client = AsyncOpenAI()

    qa = qa.batch_apply(make_basic_gen_gt, client=client, model_name="gpt-4o-2024-08-06")
    qa = qa.batch_apply(make_concise_gen_gt, client=client, model_name="gpt-4o-2024-08-06")
"""

import logging
from typing import Any, Dict, List

from pydantic import BaseModel

from src.answer_generation.base import add_gen_gt
from src.query_generation.prompts import ANSWER_GEN_PROMPTS

logger = logging.getLogger(__name__)


class AnswerResponse(BaseModel):
    """Structured response from the answer generation LLM."""
    answer: str


async def _make_gen_gt_openai(
    row: Dict[str, Any],
    client: Any,
    system_prompt: str,
    model_name: str = "gpt-4o-2024-08-06",
) -> Dict[str, Any]:
    """Base answer generation using OpenAI's chat API.

    Args:
        row: QA row dict with ``query`` and ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        system_prompt: Formatted prompt with query and context.
        model_name: OpenAI model identifier.

    Returns:
        Updated row dict with appended ``generation_gt``.
    """
    try:
        response = await client.beta.chat.completions.parse(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": system_prompt},
            ],
            response_format=AnswerResponse,
            temperature=0.0,
        )
        parsed = response.choices[0].message.parsed
        answer = parsed.answer if parsed else ""
    except Exception as e:
        logger.warning("Answer generation failed for row %s: %s", row.get("qid"), e)
        answer = ""

    return add_gen_gt(row, answer)


def _get_context(row: Dict[str, Any]) -> str:
    """Extract and format context from retrieval ground truth contents."""
    retrieval_gt_contents = row.get("retrieval_gt_contents", [])
    passages: List[str] = []
    for gt_group in retrieval_gt_contents:
        if isinstance(gt_group, list):
            passages.extend(gt_group)
        else:
            passages.append(str(gt_group))
    return "\n".join(passages)


async def make_basic_gen_gt(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-2024-08-06",
    lang: str = "en",
) -> Dict[str, Any]:
    """Generate a comprehensive, full-sentence answer.

    Args:
        row: QA row dict with ``query`` and ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code (``"en"``, ``"ko"``, ``"ja"``).

    Returns:
        Updated row dict with answer appended to ``generation_gt``.
    """
    context = _get_context(row)
    query = row.get("query", "")

    prompt_template = ANSWER_GEN_PROMPTS["basic"].get(
        lang, ANSWER_GEN_PROMPTS["basic"]["en"]
    )
    prompt = prompt_template.format(context=context, query=query)

    return await _make_gen_gt_openai(row, client, prompt, model_name)


async def make_concise_gen_gt(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-2024-08-06",
    lang: str = "en",
) -> Dict[str, Any]:
    """Generate a concise, word-or-phrase answer.

    Args:
        row: QA row dict with ``query`` and ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code (``"en"``, ``"ko"``, ``"ja"``).

    Returns:
        Updated row dict with answer appended to ``generation_gt``.
    """
    context = _get_context(row)
    query = row.get("query", "")

    prompt_template = ANSWER_GEN_PROMPTS["concise"].get(
        lang, ANSWER_GEN_PROMPTS["concise"]["en"]
    )
    prompt = prompt_template.format(context=context, query=query)

    return await _make_gen_gt_openai(row, client, prompt, model_name)
