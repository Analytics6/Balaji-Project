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
