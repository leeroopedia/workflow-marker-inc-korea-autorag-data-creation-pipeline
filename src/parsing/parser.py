"""Document parser entry point.

Reads raw documents (PDF, CSV, Markdown, HTML, XML, JSON) using configurable
parsing modules defined in a YAML configuration file and produces a parsed
DataFrame saved as parquet.

Usage:
    parser = Parser(data_path_glob="data/raw/*.pdf", project_dir="output/")
    parser.start_parsing(yaml_path="config/parse_config.yaml")
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd

from src.parsing.run import run_parser
from src.utils.helpers import load_yaml_config

logger = logging.getLogger(__name__)


class Parser:
    """Orchestrates document parsing from raw files to a structured DataFrame.

    Args:
        data_path_glob: Glob pattern matching input document files
            (e.g., ``"data/raw/*.pdf"``).
        project_dir: Directory where parsed results will be saved.
            Defaults to the current working directory.
    """

    def __init__(self, data_path_glob: str, project_dir: Optional[str] = None) -> None:
        self.data_path_glob = data_path_glob
        self.project_dir = project_dir or str(Path.cwd())
        Path(self.project_dir).mkdir(parents=True, exist_ok=True)

    def start_parsing(
        self, yaml_path: str, all_files: bool = False
    ) -> pd.DataFrame:
        """Run the parsing pipeline according to a YAML configuration.

        Args:
            yaml_path: Path to the YAML file that specifies which parsing
                modules to use for each file type.
            all_files: If ``True``, parse all matched files with a single
                module rather than dispatching per file type.

        Returns:
            Summary DataFrame with execution statistics per module.
        """
        config = load_yaml_config(yaml_path)
        modules_config = config.get("modules", [])

        if not modules_config:
            raise ValueError(
                f"No 'modules' key found in {yaml_path}. "
                "The YAML must define at least one parsing module."
            )

        # Copy config to project directory for reproducibility
        dest = Path(self.project_dir) / Path(yaml_path).name
        shutil.copy2(yaml_path, dest)
        logger.info("Copied parse config to %s", dest)

        summary_df = run_parser(
            modules_config=modules_config,
            data_path_glob=self.data_path_glob,
            project_dir=self.project_dir,
            all_files=all_files,
        )

        logger.info("Parsing complete. Results saved to %s", self.project_dir)
        return summary_df
