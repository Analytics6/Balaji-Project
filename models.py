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
