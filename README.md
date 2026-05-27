# Retrieval-Grounded Chest X-Ray Diagnosis and Report Generation Prototype

This repository contains a prototype end-to-end pipeline for chest X-ray retrieval-grounded report generation.

## What is implemented

- Vision encoder using CLIP to compute image embeddings
- Case retriever that finds the most similar reference cases
- Report generator using BLIP to produce a radiology-style report
- Faithfulness verifier that checks generated text against retrieved evidence

## Files

- `main.py` — orchestrates the full pipeline for a query image
- `models.py` — vision encoder, report generator, and faithfulness verifier
- `dataset.py` — reference case loader and retrieval engine
- `data/sample_cases.json` — sample case collection for a prototype demo
- `requirements.txt` — Python dependencies

## Setup

Install dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the pipeline

Use one of the available workspace images as a query image:

```bash
python main.py --query-image "WhatsApp Image 2026-05-18 at 10.53.57 AM.jpeg" --cases-json data/sample_cases.json --top-k 2
```

## Notes

- The current sample dataset uses the provided workspace images as placeholder cases for a functional demo.
- For a real clinical solution, replace `data/sample_cases.json` with a curated chest X-ray case library and tune the report generator on domain-specific radiology data.
- The generated report is grounded in both the query image and retrieved similar case reports.

## Documentation

- `docs/overview.md` — project goals and workflow summary
- `docs/methodology.md` — detailed proposed methodology and design rationale
- `docs/implementation.md` — complete end-to-end code reference and execution instructions
