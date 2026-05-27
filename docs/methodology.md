# Proposed Methodology

## Problem statement

Chest X-ray interpretation is a critical diagnostic task that demands both accurate abnormality detection and clinically meaningful narrative reports. Existing medical AI systems often:  
- classify images into pathology labels only, or  
- generate free-form reports without grounding in evidence.

The proposed methodology combines both capabilities in a retrieval-grounded framework that uses prior similar cases to improve report faithfulness and clinical relevance.

## Solution overview

The pipeline consists of four main stages:

1. Query image encoding
2. Retrieval of similar prior cases
3. Retrieval-grounded report generation
4. Faithfulness verification

### 1. Query image encoding

A vision encoder maps a new chest X-ray image into a dense embedding vector. The prototype uses the CLIP image encoder (`openai/clip-vit-base-patch32`) to produce a normalized visual representation.

### 2. Case retrieval

The system stores a reference library of chest X-ray cases. Each case includes:
- an image path,
- an associated radiology report,
- a precomputed image embedding.

A nearest-neighbor search over cosine similarity identifies the top-k most similar cases to the query image.

### 3. Retrieval-grounded report generation

A vision-language model generates a radiology-style report conditioned on:
- the query chest X-ray,
- the retrieved similar case reports.

The prototype uses BLIP (`Salesforce/blip-image-captioning-base`) to convert the query image and evidence context into a generated report.

### 4. Faithfulness verification

A lightweight verifier checks whether the generated report is supported by retrieved evidence. It compares content tokens from the generated report with tokens appearing in retrieved reports and computes a coverage-based score.

## Architecture components

- `main.py` — orchestrates the full pipeline end-to-end
- `models.py` — contains the vision encoder, report generator, and verifier
- `dataset.py` — loads reference cases and performs retrieval
- `data/sample_cases.json` — sample case dataset
- `requirements.txt` — dependency list

## Benefits of this design

- `Retrieval grounding` reduces the risk of hallucination by providing relevant prior-case context.
- `Multi-stage modularity` makes it easy to replace or improve individual components.
- `Simple verifier` gives a quick evidence-based quality signal for generated text.

## Limitations and future directions

- The prototype uses general-purpose vision-language models rather than clinical fine-tuned models.
- The faithfulness verifier is token-based and may not capture semantic agreement fully.
- A production system should use a larger curated case library and medical-domain fine-tuning.
- Future improvements include region-level grounding, report structure templates, and clinical evaluation metrics.
