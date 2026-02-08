"""Prompt templates for LLM-based query generation.

Supports English, Korean, and Japanese across multiple query types:
factoid single-hop, concept completion, and two-hop incremental.
"""

from typing import Dict, List

# Each entry is a list of {"role": ..., "content": ...} messages
QUERY_GEN_PROMPTS: Dict[str, Dict[str, List[Dict[str, str]]]] = {
    "factoid_single_hop": {
        "en": [
            {
                "role": "system",
                "content": (
                    "You are an AI assistant that generates factual questions from text. "
                    "Given a passage, create a brief, fact-based question that can be "
                    "answered directly from the information in the passage. "
                    "Do NOT reference the passage itself (avoid phrases like "
                    "'according to the passage' or 'in the text'). "
                    "The question should be natural and self-contained."
                ),
            },
            {
                "role": "user",
                "content": "Passage:\n{passage}\n\nGenerate a factual question based on this passage.",
            },
        ],
        "ko": [
            {
                "role": "system",
                "content": (
                    "당신은 텍스트에서 사실 기반 질문을 생성하는 AI 어시스턴트입니다. "
                    "주어진 문단에서 직접 답할 수 있는 간결한 사실 기반 질문을 만드세요. "
                    "문단 자체를 참조하지 마세요 ('지문에 따르면' 등의 표현 금지). "
                    "질문은 자연스럽고 독립적이어야 합니다."
                ),
            },
            {
                "role": "user",
                "content": "문단:\n{passage}\n\n이 문단을 기반으로 사실 기반 질문을 생성하세요.",
            },
        ],
        "ja": [
            {
                "role": "system",
                "content": (
                    "あなたはテキストから事実に基づく質問を生成するAIアシスタントです。"
                    "与えられた文章から直接回答できる簡潔な事実に基づく質問を作成してください。"
                    "文章自体を参照しないでください（「本文によると」などの表現は避けてください）。"
                    "質問は自然で独立したものにしてください。"
                ),
            },
            {
                "role": "user",
                "content": "文章:\n{passage}\n\nこの文章に基づいて事実に基づく質問を生成してください。",
            },
        ],
    },
    "concept_completion": {
        "en": [
            {
                "role": "system",
                "content": (
                    "You are an AI assistant that generates concept-based questions. "
                    "Given a passage, create a question about the essence or identity "
                    "of a specific concept mentioned in the text. The question should "
                    "require understanding of the concept, not just surface-level facts. "
                    "Include specific keywords from the passage in your question."
                ),
            },
            {
                "role": "user",
                "content": "Passage:\n{passage}\n\nGenerate a concept-based question.",
            },
        ],
        "ko": [
            {
                "role": "system",
                "content": (
                    "당신은 개념 기반 질문을 생성하는 AI 어시스턴트입니다. "
                    "주어진 문단에서 언급된 특정 개념의 본질이나 정체에 대한 질문을 만드세요. "
                    "질문에 문단의 구체적 키워드를 포함하세요."
                ),
            },
            {
                "role": "user",
                "content": "문단:\n{passage}\n\n개념 기반 질문을 생성하세요.",
            },
        ],
        "ja": [
            {
                "role": "system",
                "content": (
                    "あなたは概念に基づく質問を生成するAIアシスタントです。"
                    "与えられた文章で言及されている特定の概念の本質やアイデンティティに関する質問を作成してください。"
                    "質問には文章の具体的なキーワードを含めてください。"
                ),
            },
            {
                "role": "user",
                "content": "文章:\n{passage}\n\n概念に基づく質問を生成してください。",
            },
        ],
    },
}

ANSWER_GEN_PROMPTS: Dict[str, Dict[str, str]] = {
    "basic": {
        "en": (
            "Given the following question and context, provide a comprehensive "
            "answer. The answer should be a complete sentence that fully addresses "
            "the question.\n\n"
            "Context:\n{context}\n\n"
            "Question: {query}\n\n"
            "Answer:"
        ),
        "ko": (
            "다음 질문과 문맥이 주어졌을 때, 포괄적인 답변을 제공하세요. "
            "답변은 질문을 완전히 다루는 완전한 문장이어야 합니다.\n\n"
            "문맥:\n{context}\n\n"
            "질문: {query}\n\n"
            "답변:"
        ),
        "ja": (
            "以下の質問とコンテキストを考慮して、包括的な回答を提供してください。"
            "回答は質問に完全に対応する完全な文であるべきです。\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {query}\n\n"
            "回答:"
        ),
    },
    "concise": {
        "en": (
            "Given the following question and context, provide a concise answer "
            "in a word or short phrase. Be as brief as possible.\n\n"
            "Context:\n{context}\n\n"
            "Question: {query}\n\n"
            "Answer:"
        ),
        "ko": (
            "다음 질문과 문맥이 주어졌을 때, 단어나 짧은 구문으로 간결한 답변을 제공하세요.\n\n"
            "문맥:\n{context}\n\n"
            "질문: {query}\n\n"
            "답변:"
        ),
        "ja": (
            "以下の質問とコンテキストを考慮して、一語または短いフレーズで簡潔な回答を提供してください。\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {query}\n\n"
            "回答:"
        ),
    },
}
