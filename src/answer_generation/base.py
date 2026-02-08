"""Base utilities for answer generation."""

from typing import Any, Dict, List


def add_gen_gt(row: Dict[str, Any], new_gen_gt: str) -> Dict[str, Any]:
    """Append a new ground truth answer to the row's generation_gt field.

    Supports accumulating multiple answers for the same question.

    Args:
        row: QA row dictionary.
        new_gen_gt: New answer string to add.

    Returns:
        Updated row with ``generation_gt`` as a list of answer strings.
    """
    existing = row.get("generation_gt")

    if existing is None:
        row["generation_gt"] = [new_gen_gt]
    elif isinstance(existing, str):
        row["generation_gt"] = [existing, new_gen_gt]
    elif isinstance(existing, list):
        row["generation_gt"] = existing + [new_gen_gt]
    else:
        row["generation_gt"] = [str(existing), new_gen_gt]

    return row
