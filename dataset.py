import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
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


class ChestXrayTrainingDataset(Dataset):
    DEFAULT_TRANSFORMS = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def __init__(
        self,
        json_path: str,
        label_names: Optional[List[str]] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        json_path = Path(json_path).expanduser().resolve()
        base_dir = json_path.parent
        with open(json_path, "r", encoding="utf-8") as handle:
            raw_records = json.load(handle)

        self.base_dir = base_dir
        self.records = raw_records
        self.transform = transform or self.DEFAULT_TRANSFORMS

        self.label_names = label_names or self._discover_label_names(raw_records)
        self.label_to_index: Dict[str, int] = {label: idx for idx, label in enumerate(self.label_names)}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = Path(record["image_path"])
        if not image_path.is_absolute():
            image_path = self.base_dir / image_path

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)
        labels = record.get("labels", [])
        target = self._build_target(labels)
        return image_tensor, target

    def _discover_label_names(self, records: List[Dict]) -> List[str]:
        label_set = set()
        for record in records:
            label_set.update(record.get("labels", []))
        return sorted(label_set)

    def _build_target(self, labels: List[str]) -> torch.Tensor:
        target = np.zeros(len(self.label_names), dtype=np.float32)
        for label in labels:
            index = self.label_to_index.get(label)
            if index is not None:
                target[index] = 1.0
        return torch.from_numpy(target)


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
            embedding = encoder.encode(case_path)
            case.embedding = np.asarray(embedding, dtype=np.float32)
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
