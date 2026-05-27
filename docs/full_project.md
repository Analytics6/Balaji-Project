# Full Project Documentation

This document contains a detailed description of the retrieval-grounded chest X-ray report generation prototype, including the full source code for every module.

## Project goal

Build a working end-to-end prototype that:

- Encodes a query chest X-ray image into a fixed-length vector
- Retrieves similar prior cases from a stored case library
- Generates a retrieval-grounded radiology report
- Computes a lightweight faithfulness score for the generated report

## Project structure

- `main.py` — main orchestration script
- `models.py` — vision encoder, report generator, faithfulness verifier
- `dataset.py` — case loader and nearest-neighbor retrieval engine
- `data/sample_cases.json` — sample case dataset for demonstration
- `requirements.txt` — Python dependency list
- `README.md` — quick start and project summary
- `docs/overview.md` — project overview and extension ideas
- `docs/methodology.md` — methodology and design rationale
- `docs/implementation.md` — implementation notes and full code listing
- `docs/full_project.md` — this comprehensive end-to-end document

## Installation

Create a Python virtual environment, activate it, and install dependencies:

```bash
cd /workspaces/Balaji-Project
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

Run the pipeline with a query image and the sample case database:

```bash
python main.py --query-image "WhatsApp Image 2026-05-18 at 10.53.57 AM.jpeg" --cases-json data/sample_cases.json --top-k 2
```

## Detailed design

### 1. Vision encoder

The vision encoder uses CLIP to convert images into normalized feature vectors. Query and reference case images are embedded into the same representation space for similarity comparison.

### 2. Case retrieval

The case dataset is stored in JSON format. Each case includes `case_id`, `image_path`, and `report_text`. The dataset loader computes embeddings for each reference image and retrieves the top-k cases using cosine similarity.

### 3. Report generation

The report generator uses BLIP to produce a radiology-style text report. It conditions the image and retrieved case reports on a prompt that instructs the model to ground its output in similar cases.

### 4. Faithfulness verification

The verifier extracts word tokens from the generated report and from retrieved reports, then computes a simple coverage score. This provides a basic estimate of how many generated words appear in the evidence context.

## Full source code

### `main.py`

```python
import argparse
from pathlib import Path

from dataset import CaseDatabase
from models import VisionEncoder, ReportGenerator, FaithfulnessVerifier


def parse_args():
    parser = argparse.ArgumentParser(
        description="End-to-end retrieval-grounded chest X-ray report generation prototype"
    )
    parser.add_argument(
        "--query-image",
        type=str,
        required=True,
        help="Path to the query chest X-ray image",
    )
    parser.add_argument(
        "--cases-json",
        type=str,
        default="data/sample_cases.json",
        help="Path to the JSON file listing reference cases",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of similar cases to retrieve",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to use, e.g. cpu or cuda",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    query_path = Path(args.query_image).expanduser().resolve()
    if not query_path.exists():
        raise FileNotFoundError(f"Query image not found: {query_path}")

    device = args.device
    encoder = VisionEncoder(device=device)
    database = CaseDatabase.load_from_json(args.cases_json, encoder=encoder)
    generator = ReportGenerator(device=device)
    verifier = FaithfulnessVerifier()

    print("\n[1] Encoding query image")
    query_embedding = encoder.encode(str(query_path))

    print("[2] Retrieving nearest cases")
    top_cases = database.retrieve(query_embedding, top_k=args.top_k)
    for rank, case in enumerate(top_cases, start=1):
        print(f"  {rank}. {case.case_id}  similarity={case.similarity:.4f}")

    retrieved_reports = [case.report_text for case in top_cases]

    print("[3] Generating retrieval-grounded report")
    generated_report = generator.generate(str(query_path), retrieved_reports)
    print("\n=== Generated Report ===")
    print(generated_report)

    print("\n[4] Verifying faithfulness")
    faithfulness_score, support = verifier.score(generated_report, retrieved_reports)
    print(f"Faithfulness score: {faithfulness_score:.2f}")
    print("Supporting tokens from retrieved cases:")
    print(", ".join(sorted(support)) if support else "(none found)")

    print("\n[5] Retrieved case summaries")
    for case in top_cases:
        print(f"\n--- {case.case_id} ---")
        print(case.report_text)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
```

### `models.py`

```python
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor, CLIPModel, CLIPProcessor


class VisionEncoder:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def encode(self, image_path: str) -> np.ndarray:
        image = Image.open(Path(image_path)).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
        embedding = F.normalize(image_features, p=2, dim=-1).cpu().numpy()[0]
        return embedding


class ReportGenerator:
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def generate(self, image_path: str, retrieved_reports: list[str], max_new_tokens: int = 128) -> str:
        image = Image.open(Path(image_path)).convert("RGB")
        evidence_context = " ".join([f"Similar case report: {report}" for report in retrieved_reports])
        prompt = (
            "Generate a structured chest X-ray radiology report grounded in the query image and the retrieved similar cases. "
            f"{evidence_context}"
        )
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=3,
            early_stopping=True,
        )
        return self.processor.decode(output_ids[0], skip_special_tokens=True)


class FaithfulnessVerifier:
    TOKEN_PATTERN = re.compile(r"\b[a-zA-Z]{4,}\b")

    @classmethod
    def _extract_tokens(cls, text: str) -> set[str]:
        return set(cls.TOKEN_PATTERN.findall(text.lower()))

    def score(self, generated_report: str, retrieved_reports: list[str]) -> tuple[float, set[str]]:
        generated_tokens = self._extract_tokens(generated_report)
        evidence_tokens = set()
        for report in retrieved_reports:
            evidence_tokens.update(self._extract_tokens(report))

        if not generated_tokens:
            return 0.0, set()

        supported_tokens = generated_tokens.intersection(evidence_tokens)
        score = len(supported_tokens) / len(generated_tokens)
        return float(score), supported_tokens
```

### `dataset.py`

```python
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
from models import VisionEncoder


@dataclass
class ChestXrayCase:
    case_id: str
    image_path: str
    report_text: str
    embedding: np.ndarray = field(default=None)
    similarity: float = field(default=0.0)

    def load_image_path(self, base_path: Path) -> str:
        candidate = Path(self.image_path)
        if candidate.is_absolute() and candidate.exists():
            return str(candidate)
        local_path = base_path / self.image_path
        return str(local_path.resolve())


class CaseDatabase:
    def __init__(self, cases: List[ChestXrayCase]):
        self.cases = cases

    @classmethod
    def load_from_json(cls, json_path: str, encoder: VisionEncoder) -> "CaseDatabase":
        json_path = Path(json_path).expanduser().resolve()
        base_dir = json_path.parent
        with open(json_path, "r", encoding="utf-8") as handle:
            raw_cases = json.load(handle)

        cases = []
        for entry in raw_cases:
            case = ChestXrayCase(
                case_id=entry["case_id"],
                image_path=entry["image_path"],
                report_text=entry["report_text"],
            )
            case_path = case.load_image_path(base_dir)
            case.embedding = encoder.encode(case_path)
            cases.append(case)

        return cls(cases)

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> List[ChestXrayCase]:
        if not self.cases:
            return []

        embeddings = np.stack([case.embedding for case in self.cases], axis=0)
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        case_norms = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        similarities = case_norms.dot(query_norm)

        for case, similarity in zip(self.cases, similarities):
            case.similarity = float(similarity)

        sorted_cases = sorted(self.cases, key=lambda case: case.similarity, reverse=True)
        return sorted_cases[:top_k]
```

### `data/sample_cases.json`

```json
[
  {
    "case_id": "case001",
    "image_path": "WhatsApp Image 2026-05-18 at 10.53.57 AM.jpeg",
    "report_text": "Portable AP chest X-ray with subtle bilateral patchy opacities. Findings are suspicious for early pneumonia. No pleural effusion or pneumothorax."
  },
  {
    "case_id": "case002",
    "image_path": "WhatsApp Image 2026-05-18 at 10.54.02 AM.jpeg",
    "report_text": "Frontal chest radiograph with a normal cardiomediastinal silhouette. Mild interstitial markings are present, but there is no definite consolidation."
  },
  {
    "case_id": "case003",
    "image_path": "WhatsApp Image 2026-05-18 at 10.54.06 AM.jpeg",
    "report_text": "Chest X-ray demonstrates clear lung fields and normal heart size. No evidence of focal consolidation, pleural effusion, or pneumothorax."
  }
]
```

### `requirements.txt`

```text
torch>=2.0.0
transformers>=4.40.0
scikit-learn>=1.2.0
pillow>=10.0.0
sentence-transformers>=2.2.2
```

## Verification

The project was validated for Python syntax successfully using `python -m py_compile main.py dataset.py models.py`.

## Notes for extension

- Replace the general-purpose BLIP model with a clinically fine-tuned medical report generator for higher accuracy.
- Expand `data/sample_cases.json` into a larger case library with additional metadata such as patient age, view position, and pathology tags.
- Improve the verifier with clinical entailment and region-level grounding.
- Add evaluation metrics such as BLEU, ROUGE, clinical F1, or expert review.
