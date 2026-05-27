# Production Notes for Chest X-Ray Retrieval and Report Generation

## Production goals

- Reliable inference for new chest X-ray images
- Consistent retrieval of similar reference cases
- Grounded report generation with evidence tracking
- Scalable deployment with model versioning and monitoring

## Production architecture

1. **Data ingestion**: Collect curated chest X-ray images, metadata, and expert radiology reports.
2. **Preprocessing pipeline**: Normalize image size, intensity, and view labels.
3. **Model training**: Train the CNN encoder and classification/reporting heads on labeled datasets.
4. **Case library generation**: Build a searchable case index with image embeddings and report text.
5. **Inference service**: Expose a REST API for query images that returns a report, nearest neighbor cases, and faithfulness score.
6. **Monitoring and logging**: Track input distributions, retrieval similarity, report quality, and model drift.

## Scaling considerations

- Use GPU-backed inference for image embedding and text generation.
- Cache previously computed embeddings for stable case libraries.
- Store case metadata in a vector search engine or approximate nearest neighbor index.
- Separate model-serving and retrieval-serving components for fault isolation.

## Quality and validation

- Validate generated reports with clinical review and metrics such as precision and recall for findings.
- Use a production-quality verifier beyond token overlap, such as natural language inference or concept extraction.
- Maintain a validation dataset for periodic model benchmarking.

## Model lifecycle

- Version checkpoints with both encoder weights and label mappings.
- Track training data snapshots and configuration settings.
- Keep a rollback plan with the last known good model for inference.
