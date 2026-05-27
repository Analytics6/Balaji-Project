# Retrieval-Grounded Chest X-Ray Diagnosis and Report Generation Prototype

This repository contains a working pipeline for chest X-ray retrieval-grounded report generation, now extended with a CNN-based encoder and training support.

## What is implemented

- CNN image encoder for chest X-rays using ResNet features
- Case retriever that finds the most similar reference cases
- Report generator using BLIP to produce structured radiology output
- Faithfulness verifier that checks generated text against retrieved evidence
- Training pipeline for CNN classifier models with labeled datasets

## Files

- `main.py` — orchestrates inference and retrieval for a query image
- `cnn_models.py` — CNN encoder, classifier, report generator, and verifier
- `models.py` — original CLIP-based encoder and BLIP generator
- `dataset.py` — reference case loader and training dataset support
- `train.py` — CNN training pipeline for labeled chest X-ray cases
- `data/sample_cases.json` — sample case collection for a functional demo
- `requirements.txt` — Python dependencies
- `docs/architecture.md` — architecture diagram and component flow
- `docs/production.md` — production design notes and scaling guidance
- `docs/full_project.md` — full project documentation and source listing

## Setup

Install dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run inference

Use one of the available workspace images as a query image:

```bash
python main.py --query-image "WhatsApp Image 2026-05-18 at 10.53.57 AM.jpeg" --cases-json data/sample_cases.json --top-k 2 --encoder-type cnn
```

To use the original CLIP-based encoder instead:

```bash
python main.py --query-image "WhatsApp Image 2026-05-18 at 10.53.57 AM.jpeg" --cases-json data/sample_cases.json --top-k 2 --encoder-type clip
```

## Train a CNN classifier

Prepare a labeled JSON dataset with records like:

```json
[
  {
    "case_id": "case001",
    "image_path": "images/case001.png",
    "labels": ["pneumonia", "atelectasis"]
  }
]
```

Then run:

```bash
python train.py --train-json data/train_cases.json --output-model models/cnn_classifier.pth --epochs 10
```

## Notes

- The current sample dataset uses the provided workspace images as placeholder cases for a demo.
- A production deployment should use a curated, high-quality chest X-ray dataset and expert-labeled pathology metadata.
- `docs/architecture.md` and `docs/production.md` describe the proposed architecture and scaling considerations.
