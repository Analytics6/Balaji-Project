import argparse
from pathlib import Path

from cnn_models import CNNEncoder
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
        "--encoder-type",
        choices=["cnn", "clip"],
        default="cnn",
        help="Type of image encoder to use for retrieval",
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
    if args.encoder_type == "cnn":
        encoder = CNNEncoder(device=device)
    else:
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
