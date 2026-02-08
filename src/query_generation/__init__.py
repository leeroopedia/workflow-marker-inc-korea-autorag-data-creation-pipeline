"""Query generation modules using LLMs to create questions from passages."""

from src.query_generation.openai_gen_query import (
    factoid_query_gen,
    concept_completion_query_gen,
)

__all__ = ["factoid_query_gen", "concept_completion_query_gen"]
