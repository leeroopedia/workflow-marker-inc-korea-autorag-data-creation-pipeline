"""Shared utility functions for configuration loading, logging, and data conversion."""

import functools
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for the pipeline.

    Args:
        level: Logging level (default: INFO).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_yaml_config(yaml_path: str) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Empty configuration file: {yaml_path}")

    logger.info("Loaded configuration from %s", yaml_path)
    return config


def result_to_dataframe(columns: List[str]) -> Callable:
    """Decorator that converts a function returning tuples of lists into a DataFrame.

    The wrapped function should return a tuple of lists, one per column.

    Args:
        columns: Column names for the resulting DataFrame.

    Returns:
        Decorator function.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> pd.DataFrame:
            result = func(*args, **kwargs)
            if isinstance(result, pd.DataFrame):
                return result
            data = dict(zip(columns, result))
            return pd.DataFrame(data)

        return wrapper

    return decorator


def measure_speed(func: Callable, *args: Any, **kwargs: Any) -> Tuple[Any, float]:
    """Measure execution time of a function.

    Args:
        func: Function to measure.
        *args: Positional arguments.
        **kwargs: Keyword arguments.

    Returns:
        Tuple of (function result, elapsed seconds).
    """
    start = time.time()
    result = func(*args, **kwargs)
    elapsed = time.time() - start
    return result, elapsed


def save_summary(
    project_dir: str,
    module_names: List[str],
    module_params: List[Dict],
    execution_times: List[float],
    filename: str = "summary.csv",
) -> pd.DataFrame:
    """Save module execution summary to CSV.

    Args:
        project_dir: Directory to save the summary.
        module_names: Names of executed modules.
        module_params: Parameters for each module.
        execution_times: Execution time for each module in seconds.
        filename: Output filename.

    Returns:
        Summary DataFrame.
    """
    summary_df = pd.DataFrame(
        {
            "module_name": module_names,
            "module_params": module_params,
            "execution_time": execution_times,
        }
    )
    output_path = Path(project_dir) / filename
    summary_df.to_csv(output_path, index=False)
    logger.info("Saved execution summary to %s", output_path)
    return summary_df
