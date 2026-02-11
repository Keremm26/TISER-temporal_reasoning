# TISER-XT: Cross-Document Temporal Reasoning

Extension of the TISER framework for multi-document temporal reasoning with conflict resolution.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your OpenAI API key:
```
OPENAI_API_KEY=your_key_here
```

## Usage

Run a demo with a single example:
```bash
python main.py demo
```

Run evaluation on the test set:
```bash
python main.py
```

## Project Structure

- `prompts/` - TISER prompt templates and conflict detection
- `rag/` - Document retrieval components
- `parser/` - XML response parsing
- `evaluation/` - Metrics (EM and F1)
- `utils/` - Data loading utilities
- `main.py` - Main evaluation script

## Key Features

- Multi-document temporal reasoning with provenance tracking
- Cross-document conflict detection and resolution
- 4-stage TISER pipeline (Reasoning → Timeline → Reflection → Answer)
- Evaluation on TISER benchmark datasets
