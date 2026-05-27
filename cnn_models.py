import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import models, transforms
from transformers import BlipForConditionalGeneration, BlipProcessor


class CNNEncoder(nn.Module):
    def __init__(self, base_model: str = "resnet18", pretrained: bool = True, device: str | None = None):
        super().__init__()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)
        self.backbone = self._build_backbone(base_model, pretrained)
        self.feature_dim = 512
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.to(self.device)

    def _build_backbone(self, base_model: str, pretrained: bool) -> nn.Module:
        if base_model == "resnet18":
            backbone = models.resnet18(pretrained=pretrained)
            backbone.fc = nn.Identity()
            return backbone
        raise ValueError(f"Unsupported base model: {base_model}")

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        image_tensor = image_tensor.to(self.device)
        features = self.backbone(image_tensor)
        return F.normalize(features, p=2, dim=-1)

    def encode(self, image_path: str) -> np.ndarray:
        image = Image.open(Path(image_path)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.forward(tensor)
        return features.cpu().numpy().squeeze(0)

    def save(self, path: str) -> None:
        state = {"model_state_dict": self.state_dict()}
        torch.save(state, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint["model_state_dict"])


class CXRClassifier(nn.Module):
    def __init__(self, num_labels: int, encoder: CNNEncoder | None = None):
        super().__init__()
        self.encoder = encoder or CNNEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_labels),
        )
        self.to(self.encoder.device)

    def forward(self, image_tensor: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder(image_tensor)
        return self.classifier(embeddings)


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
    TOKEN_PATTERN = r"\b[a-zA-Z]{4,}\b"

    @classmethod
    def _extract_tokens(cls, text: str) -> set[str]:
        return set(re.findall(cls.TOKEN_PATTERN, text.lower()))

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
