"""Document chunker entry point.

Splits parsed documents into smaller passages using configurable chunking
strategies defined in a YAML configuration file.

Usage:
    # From a parquet file
    chunker = Chunker.from_parquet("output/parsed_result.parquet", project_dir="output/chunks/")
    chunker.start_chunking(yaml_path="config/chunk_config.yaml")

    # From a DataFrame
    chunker = Chunker(raw_df=parsed_df, project_dir="output/chunks/")
    chunker.start_chunking(yaml_path="config/chunk_config.yaml")
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd

from src.chunking.run import run_chunker
from src.utils.helpers import load_yaml_config

logger = logging.getLogger(__name__)


class Chunker:
    """Orchestrates document chunking from parsed text to passage-level data.

    Args:
        raw_df: Parsed DataFrame with columns ``[texts, path, page, last_modified_datetime]``.
        project_dir: Directory where chunked results will be saved.
            Defaults to the current working directory.
    """

    def __init__(
        self, raw_df: pd.DataFrame, project_dir: Optional[str] = None
    ) -> None:
        self.raw_df = raw_df
        self.project_dir = project_dir or str(Path.cwd())
        Path(self.project_dir).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_parquet(
        cls, parsed_data_path: str, project_dir: Optional[str] = None
    ) -> "Chunker":
        """Create a Chunker from a parquet file produced by the Parser.

        Args:
            parsed_data_path: Path to a parquet file containing parsed documents.
            project_dir: Output directory for chunk results.

        Returns:
            Initialized Chunker instance.

        Raises:
            FileNotFoundError: If the parquet file does not exist.
        """
        path = Path(parsed_data_path)
        if not path.exists():
            raise FileNotFoundError(f"Parsed data not found: {parsed_data_path}")

        raw_df = pd.read_parquet(parsed_data_path)
        logger.info("Loaded %d rows from %s", len(raw_df), parsed_data_path)
        return cls(raw_df=raw_df, project_dir=project_dir)

    def start_chunking(self, yaml_path: str) -> pd.DataFrame:
        """Run the chunking pipeline according to a YAML configuration.

        Args:
            yaml_path: Path to the YAML file that specifies chunking modules
                and their parameters (chunk method, size, overlap, etc.).

        Returns:
            Summary DataFrame with execution statistics per module.
        """
        config = load_yaml_config(yaml_path)
        modules_config = config.get("modules", [])

        if not modules_config:
            raise ValueError(
                f"No 'modules' key found in {yaml_path}. "
                "The YAML must define at least one chunking module."
            )

        # Copy config to project directory for reproducibility
        dest = Path(self.project_dir) / Path(yaml_path).name
        shutil.copy2(yaml_path, dest)
        logger.info("Copied chunk config to %s", dest)

        summary_df = run_chunker(
            modules_config=modules_config,
            parsed_result=self.raw_df,
            project_dir=self.project_dir,
        )

        logger.info("Chunking complete. Results saved to %s", self.project_dir)
        return summary_df
