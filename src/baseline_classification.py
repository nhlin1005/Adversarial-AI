
"""CSE 425: Baseline classification using ResNet18 and Imagenette."""

import argparse
import csv
import time
from itertools import zip_longest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18


# ImageNet-1K zero-based class indices for Imagenette labels.
IMAGENETTE_TO_IMAGENET = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "imagenette2-160" / "val"
RESULTS_DIR = ROOT / "results"


def select_images(dataset, limit):
    """Select examples across classes instead of just the first class."""
    grouped = [[] for _ in dataset.classes]

    for index, (_, class_index) in enumerate(dataset.samples):
        grouped[class_index].append(index)

    selected = [
        index
        for group in zip_longest(*grouped)
        for index in group
        if index is not None
    ]

    return selected if limit == 0 else selected[:limit]


def evaluate(limit, batch_size):
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset not found: {DATA_DIR}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).to(device)
    model.eval()

    dataset = ImageFolder(
        root=str(DATA_DIR),
        transform=weights.transforms()
    )

    if set(dataset.classes) != set(IMAGENETTE_TO_IMAGENET):
        raise ValueError("Unexpected Imagenette class folders")

    label_map = torch.tensor(
        [IMAGENETTE_TO_IMAGENET[name] for name in dataset.classes],
        dtype=torch.long,
        device=device,
    )

    selected_indices = select_images(dataset, limit)
    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    categories = weights.meta["categories"]
    results = []
    correct = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    processed = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            true_labels = label_map[labels.to(device)]

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predictions = probabilities.max(dim=1)

            batch_correct = predictions.eq(true_labels)
            correct += int(batch_correct.sum().item())

            predictions = predictions.cpu().tolist()
            true_labels = true_labels.cpu().tolist()
            confidence = confidence.cpu().tolist()
            batch_correct = batch_correct.cpu().tolist()

            for i, predicted in enumerate(predictions):
                original_index = selected_indices[processed + i]
                image_path = dataset.samples[original_index][0]
                truth = true_labels[i]

                results.append({
                    "image": str(Path(image_path).relative_to(ROOT)),
                    "true_class": categories[truth],
                    "predicted_class": categories[predicted],
                    "confidence": round(confidence[i], 6),
                    "correct": bool(batch_correct[i]),
                })

            processed += len(predictions)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    total = len(results)
    accuracy = 100.0 * correct / total

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_file = RESULTS_DIR / f"baseline_{total}.csv"

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n=== CSE 425 Baseline Classification ===")
    print(f"Device:          {device}")
    print(f"Model:           ResNet18 (ImageNet-1K V1)")
    print(f"Dataset:         Imagenette validation")
    print(f"Images tested:   {total}")
    print(f"Correct:         {correct}")
    print(f"Incorrect:       {total - correct}")
    print(f"Accuracy:        {accuracy:.2f}%")
    print(f"Elapsed time:    {elapsed:.2f} seconds")
    print(f"Results saved:   {output_file}")

    print("\nSample predictions:")
    for result in results[:10]:
        print(
            f"  True: {result['true_class']:<22} "
            f"Predicted: {result['predicted_class']:<22} "
            f"Confidence: {result['confidence']:.2%} "
            f"Correct: {result['correct']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of images to evaluate (0 = all images)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    args = parser.parse_args()

    if args.limit < 0 or args.batch_size < 1:
        parser.error("limit must be >= 0 and batch-size must be >= 1")

    evaluate(args.limit, args.batch_size)
