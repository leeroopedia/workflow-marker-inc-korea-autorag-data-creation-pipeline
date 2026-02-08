"""OpenAI-based query generation from passages.

Generates natural questions from corpus passages using OpenAI's chat API
with structured output parsing.

Usage:
    from openai import AsyncOpenAI
    client = AsyncOpenAI()

    qa = qa.batch_apply(factoid_query_gen, client=client, model_name="gpt-4o-2024-08-06")
"""

import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from src.query_generation.prompts import QUERY_GEN_PROMPTS

logger = logging.getLogger(__name__)


class QueryResponse(BaseModel):
    """Structured response from the query generation LLM."""
    query: str


async def _query_gen_openai_base(
    row: Dict[str, Any],
    client: Any,
    messages: List[Dict[str, str]],
    model_name: str = "gpt-4o-2024-08-06",
) -> Dict[str, Any]:
    """Base query generation using OpenAI's chat API with structured output.

    Args:
        row: QA row dict with ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        messages: Chat messages with ``{passage}`` placeholder.
        model_name: OpenAI model identifier.

    Returns:
        Updated row dict with ``query`` field.
    """
    # Extract passage text from retrieval ground truth contents
    retrieval_gt_contents = row.get("retrieval_gt_contents", [])
    if not retrieval_gt_contents:
        logger.warning("Row %s has no retrieval_gt_contents", row.get("qid"))
        row["query"] = ""
        return row

    # Flatten nested lists and join passages
    passages: List[str] = []
    for gt_group in retrieval_gt_contents:
        if isinstance(gt_group, list):
            passages.extend(gt_group)
        else:
            passages.append(str(gt_group))
    passage_text = "\n\n".join(passages)

    # Format messages
    formatted_messages = []
    for msg in messages:
        formatted_messages.append(
            {
                "role": msg["role"],
                "content": msg["content"].format(passage=passage_text),
            }
        )

    try:
        response = await client.beta.chat.completions.parse(
            model=model_name,
            messages=formatted_messages,
            response_format=QueryResponse,
        )
        parsed = response.choices[0].message.parsed
        row["query"] = parsed.query if parsed else ""
    except Exception as e:
        logger.warning("Query generation failed for row %s: %s", row.get("qid"), e)
        row["query"] = ""

    return row


async def factoid_query_gen(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-2024-08-06",
    lang: str = "en",
) -> Dict[str, Any]:
    """Generate a factoid question from a passage using OpenAI.

    Creates a brief, fact-based question that can be answered directly
    from the retrieval ground truth passage.

    Args:
        row: QA row dict with ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code (``"en"``, ``"ko"``, ``"ja"``).

    Returns:
        Updated row dict with ``query`` field.
    """
    messages = QUERY_GEN_PROMPTS["factoid_single_hop"].get(
        lang, QUERY_GEN_PROMPTS["factoid_single_hop"]["en"]
    )
    return await _query_gen_openai_base(row, client, messages, model_name)


async def concept_completion_query_gen(
    row: Dict[str, Any],
    client: Any,
    model_name: str = "gpt-4o-2024-08-06",
    lang: str = "en",
) -> Dict[str, Any]:
    """Generate a concept-based question from a passage using OpenAI.

    Creates a question about the essence or identity of a concept
    mentioned in the passage.

    Args:
        row: QA row dict with ``retrieval_gt_contents``.
        client: OpenAI ``AsyncClient`` instance.
        model_name: OpenAI model identifier.
        lang: Language code (``"en"``, ``"ko"``, ``"ja"``).

    Returns:
        Updated row dict with ``query`` field.
    """
    messages = QUERY_GEN_PROMPTS["concept_completion"].get(
        lang, QUERY_GEN_PROMPTS["concept_completion"]["en"]
    )
    return await _query_gen_openai_base(row, client, messages, model_name)
