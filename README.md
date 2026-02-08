# AutoRAG Data Creation Pipeline

> Create evaluation-ready QA and Corpus datasets from raw documents for RAG pipeline optimization.

## Overview

### What is this?

This pipeline transforms raw documents (PDFs, text files, markdown, etc.) into structured evaluation datasets for Retrieval-Augmented Generation (RAG) systems. It produces two outputs: a **Corpus** of chunked passages and a **QA dataset** of question-answer pairs with retrieval ground truth, ready for use with [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG).

### Why use this?

Building evaluation datasets for RAG systems by hand is tedious and error-prone. You need passage-level chunking of documents, realistic questions that test retrieval, reference answers for evaluation, and quality filtering to remove bad pairs. This pipeline automates all of that using LLMs, with configurable parsing, chunking, and generation strategies.

### When to use this?

Use this pipeline when you have a collection of documents and need to:
- Evaluate different RAG pipeline configurations
- Benchmark retrieval and generation quality
- Create training data for RAG fine-tuning

**Example use cases:**
- Building a QA evaluation set from company documentation before deploying a RAG chatbot
- Creating multilingual (English, Korean, Japanese) test datasets from technical papers
- Comparing different chunking strategies by generating QA pairs for each

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for query and answer generation steps)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-marker-inc-korea-autorag-data-creation-pipeline.git
cd workflow-marker-inc-korea-autorag-data-creation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Place your documents in data/raw/
cp /path/to/your/documents/* data/raw/

# Run the full pipeline
export OPENAI_API_KEY="your-key-here"
python scripts/run_pipeline.py --config config/pipeline_config.yaml

# Or run parsing/chunking only (no LLM costs)
python scripts/run_pipeline.py --config config/pipeline_config.yaml --skip-generation
```

---

## Project Structure

```
workflow-marker-inc-korea-autorag-data-creation-pipeline/
├── README.md
├── requirements.txt
├── config/
│   ├── parse_config.yaml        # Parsing module configuration
│   ├── chunk_config.yaml        # Chunking strategy configuration
│   └── pipeline_config.yaml     # Full pipeline configuration
├── src/
│   ├── parsing/                 # Step 1: Document parsing
│   │   ├── parser.py            # Parser entry point class
│   │   └── run.py               # Parse runner orchestrator
│   ├── chunking/                # Step 2: Document chunking
│   │   ├── chunker.py           # Chunker entry point class
│   │   └── run.py               # Chunk runner orchestrator
│   ├── corpus/                  # Step 3: Data models
│   │   └── schema.py            # Raw, Corpus, QA classes
│   ├── sampling/                # Step 4: Passage sampling
│   │   └── sample.py            # Sampling strategies
│   ├── query_generation/        # Step 5: Query generation
│   │   ├── openai_gen_query.py  # OpenAI-based query generation
│   │   └── prompts.py           # Prompt templates (en/ko/ja)
│   ├── answer_generation/       # Step 6: Answer generation
│   │   ├── openai_gen_gt.py     # OpenAI-based answer generation
│   │   └── base.py              # Answer accumulation helper
│   ├── filtering/               # Step 7: Quality filtering
│   │   ├── dontknow.py          # "I don't know" answer filter
│   │   └── passage_dependency.py # Passage-dependent question filter
│   └── utils/
│       └── helpers.py           # Config loading, logging, utilities
├── scripts/
│   ├── run_pipeline.py          # Full pipeline entry point
│   ├── parse_documents.py       # Standalone parsing script
│   ├── chunk_documents.py       # Standalone chunking script
│   └── generate_qa.py           # Standalone QA generation script
├── tests/
│   ├── test_schema.py           # Tests for data models and sampling
│   ├── test_filtering.py        # Tests for quality filters
│   └── test_answer_generation.py # Tests for answer generation utils
└── data/
    ├── raw/                     # Place input documents here
    └── output/                  # Pipeline outputs go here
```

**Why this structure?** The pipeline has seven distinct stages that map naturally to separate modules. Each `src/` subdirectory corresponds to one or two pipeline steps, making it easy to modify or replace individual stages. The `scripts/` directory provides both a full pipeline runner and standalone scripts for each major stage, supporting both end-to-end and iterative workflows.

---

## Configuration

All pipeline behavior is controlled through YAML configuration files in `config/`.

### Pipeline Configuration (`config/pipeline_config.yaml`)

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `parsing.data_path_glob` | Glob pattern for input files | `"data/raw/*"` |
| `parsing.all_files` | Parse all files with one module | `false` |
| `chunking.modules[].chunk_method` | Chunking algorithm | `"recursive"` |
| `chunking.modules[].chunk_size` | Target chunk size (chars) | `512` |
| `chunking.modules[].chunk_overlap` | Overlap between chunks | `64` |
| `qa_generation.num_samples` | Number of QA pairs to generate | `100` |
| `qa_generation.query.type` | Question type | `"factoid"` |
| `qa_generation.query.model_name` | OpenAI model for queries | `"gpt-4o-2024-08-06"` |
| `qa_generation.query.lang` | Language code | `"en"` |
| `qa_generation.answer.types` | Answer styles to generate | `["basic", "concise"]` |
| `filtering.dontknow.method` | Filter method | `"rule_based"` |

### Parsing Configuration

Specify which parser to use for each file type:

```yaml
modules:
  - module_type: langchain_parse
    file_type: pdf
    parse_method: pdfminer
  - module_type: langchain_parse
    file_type: md
    parse_method: unstructuredmarkdown
```

Supported `parse_method` values: `pdfminer`, `csv`, `unstructuredmarkdown`, `bshtml`, `unstructuredxml`, `directory`.

### Chunking Configuration

Define chunking strategies with size and overlap parameters:

```yaml
modules:
  - module_type: langchain_chunk
    chunk_method: recursive
    chunk_size: 512
    chunk_overlap: 64
```

Supported `chunk_method` values: `token`, `sentence`, `recursive`.

---

## Detailed Usage

### Step-by-Step Guide

The pipeline executes seven steps in sequence:

1. **Document Parsing** - Extract text from raw files (PDF, CSV, Markdown, etc.)
2. **Document Chunking** - Split text into smaller passages with configurable overlap
3. **Corpus Instantiation** - Create linked Raw and Corpus data objects
4. **Passage Sampling** - Randomly select passages as retrieval ground truth
5. **Query Generation** - Use an LLM to generate questions from selected passages
6. **Answer Generation** - Use an LLM to produce reference answers for each question
7. **Quality Filtering** - Remove low-quality pairs (e.g., "I don't know" answers)

### Running Individual Steps

```bash
# Step 1: Parse documents
python scripts/parse_documents.py \
  --data-glob "data/raw/*.pdf" \
  --config config/parse_config.yaml \
  --project-dir data/output/parsed

# Step 2: Chunk documents
python scripts/chunk_documents.py \
  --input data/output/parsed/parsed_result.parquet \
  --config config/chunk_config.yaml \
  --project-dir data/output/chunked

# Steps 3-7: Generate QA pairs
export OPENAI_API_KEY="your-key-here"
python scripts/generate_qa.py \
  --parsed data/output/parsed/parsed_result.parquet \
  --corpus data/output/chunked/0.parquet \
  --num-samples 100 \
  --lang en \
  --output-dir data/output
```

### Advanced Options

**Multilingual support:**
```bash
# Generate Korean QA pairs
python scripts/generate_qa.py --parsed ... --corpus ... --lang ko

# Generate Japanese QA pairs
python scripts/generate_qa.py --parsed ... --corpus ... --lang ja
```

**Different question types:**
```bash
# Concept-based questions (deeper understanding)
python scripts/generate_qa.py --parsed ... --corpus ... --query-type concept_completion
```

**Custom batch size for LLM calls:**
```bash
# Reduce batch size if hitting rate limits
python scripts/generate_qa.py --parsed ... --corpus ... --batch-size 8
```

### Python API Usage

```python
from src.corpus.schema import Raw, Corpus, QA
from src.sampling.sample import random_single_hop
from src.query_generation.openai_gen_query import factoid_query_gen
from src.answer_generation.openai_gen_gt import make_basic_gen_gt
from src.filtering.dontknow import dontknow_filter_rule_based
from openai import AsyncOpenAI
import pandas as pd

# Load pre-processed data
raw = Raw(raw_df=pd.read_parquet("data/output/parsed/parsed_result.parquet"))
corpus = Corpus(
    corpus_df=pd.read_parquet("data/output/chunked/0.parquet"),
    linked_raw=raw,
)

# Sample, generate, filter, export
client = AsyncOpenAI()
qa = (
    corpus.sample(random_single_hop, n=100)
    .make_retrieval_gt_contents()
    .batch_apply(factoid_query_gen, client=client)
    .batch_apply(make_basic_gen_gt, client=client)
    .filter(dontknow_filter_rule_based, lang="en")
)
qa.to_parquet("qa.parquet", "corpus.parquet")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints on all function signatures and follows PEP 8 conventions. Each module includes docstrings with Args, Returns, and usage examples.

---

## Output Format

### QA Dataset (`qa.parquet`)

| Column | Type | Description |
|--------|------|-------------|
| `qid` | `str` | Unique question identifier (UUID) |
| `query` | `str` | Generated question |
| `retrieval_gt` | `List[List[str]]` | Nested list of ground truth document IDs |
| `generation_gt` | `List[str]` | List of reference answers |

### Corpus Dataset (`corpus.parquet`)

| Column | Type | Description |
|--------|------|-------------|
| `doc_id` | `str` | Unique passage identifier (UUID) |
| `contents` | `str` | Passage text |
| `path` | `str` | Source file path |
| `start_end_idx` | `Tuple[int, int]` | Character offsets in source document |
| `metadata` | `Dict` | Additional metadata (page, modified date) |

---

## References

- [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) - Original implementation by Marker Inc. Korea
- [AutoRAG Documentation](https://marker-inc-korea.github.io/AutoRAG/) - Official documentation
- [AutoRAG Paper](https://arxiv.org/abs/2410.20878) - Research paper

---

## License

This project is provided for educational and research purposes. See the [AutoRAG repository](https://github.com/Marker-Inc-Korea/AutoRAG) for the original license terms.
