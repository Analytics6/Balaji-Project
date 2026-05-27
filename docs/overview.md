# Project Overview

This project demonstrates a prototype retrieval-grounded chest X-ray diagnosis and report generation pipeline.

## Goals

- Build an end-to-end prototype that combines image retrieval and report generation.
- Use prior similar cases to ground generated radiology reports.
- Provide a lightweight faithfulness signal for generated output.

## Key capabilities

- Query image encoding with CLIP
- Similarity search across a reference case library
- Retrieval-aware report generation with BLIP
- Token-based faithfulness scoring

## Workflow

1. Provide a query chest X-ray image path.
2. Encode the query image into a vector representation.
3. Retrieve the top-k most similar cases from a stored case library.
4. Generate a report conditioned on the query image and retrieved cases.
5. Score the generated report for evidence support.

## Useful files

- `README.md` — quick start information
- `docs/methodology.md` — detailed methodology notes
- `docs/implementation.md` — complete code reference and run instructions

## How to extend

- Replace BLIP with a clinically fine-tuned report generation model.
- Add a larger curated medical case dataset in `data/sample_cases.json`.
- Improve the verifier with semantic similarity or clinical text entailment.
