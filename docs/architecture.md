# Architecture Diagram and Proposed Solution

```mermaid
flowchart LR
    subgraph Inference Pipeline
        Q[Query X-ray Image]
        Q -->|encode| E[Image Encoder]
        E -->|vector| R[Retrieval Engine]
        R -->|top-k cases| S[Retrieved Case Library]
        S -->|reports| G[Report Generator]
        Q --> G
        G --> V[Faithfulness Verifier]
        V --> O[Output Report + Score]
    end

    subgraph Training Pipeline
        T[Curated Chest X-ray Dataset]
        T --> D[Dataset Loader]
        D --> C[CNN Encoder + Classifier]
        C --> M[Model Checkpoint]
    end
```

## Component description

- `Query X-ray Image`: input film or digital radiograph.
- `Image Encoder`: CNN-based feature extractor for chest X-rays.
- `Retrieval Engine`: nearest-neighbor similarity search against a case database.
- `Retrieved Case Library`: similar cases with image and report metadata.
- `Report Generator`: retrieval-grounded text generation.
- `Faithfulness Verifier`: evidence matching between generated report and retrieved cases.
- `Dataset Loader`: training code for labeled chest X-rays.
- `CNN Encoder + Classifier`: production-scale CNN model for feature extraction and optional pathology classification.
- `Model Checkpoint`: saved weights and label schema for inference.

## Deployment notes

- Separate training and inference processes for scale and reliability.
- Use artifact versioning for model weights and case library snapshots.
- Deploy inference as a REST/GRPC service backed by GPU or CPU hardware as needed.
