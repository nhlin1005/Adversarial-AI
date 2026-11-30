
"""CSE 425 — FGSM adversarial robustness experiment."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights

from baseline_classification import IMAGENETTE_TO_IMAGENET, DATA_DIR, ROOT

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EPSILONS = (0, 2, 4, 8, 16)


def main(limit, batch_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).to(device).eval()

    dataset = ImageFolder(str(DATA_DIR), transform=weights.transforms())
    indices = list(range(len(dataset)))

    if limit:
        # Reuse the balanced round-robin selection from baseline.
        from baseline_classification import select_images
        indices = select_images(dataset, limit)

    subset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)

    labels_map = torch.tensor(
        [IMAGENETTE_TO_IMAGENET[name] for name in dataset.classes],
        device=device,
    )

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    stats = {
        eps: {"clean_correct": 0, "attacked_wrong": 0,
              "all_correct": 0}
        for eps in EPSILONS
    }

    for batch_num, (images, labels) in enumerate(loader):
        images = images.to(device)
        targets = labels_map[labels.to(device)]

        # Convert pretrained-model inputs back to [0, 1] RGB.
        original = (images * std + mean).clamp(0, 1)
        original.requires_grad_(True)

        # Normalize for ResNet18.
        normalized = (original - mean) / std
        logits = model(normalized)

        clean_predictions = logits.argmax(dim=1)
        clean_correct = clean_predictions.eq(targets)

        # Untargeted FGSM maximizes classification loss.
        loss = F.cross_entropy(logits, targets)
        gradient = torch.autograd.grad(loss, original)[0]
        direction = gradient.sign()

        for eps in EPSILONS:
            epsilon = eps / 255.0

            with torch.no_grad():
                adversarial = (
                    original.detach() + epsilon * direction
                ).clamp(0, 1)

                adv_logits = model((adversarial - mean) / std)
                adv_predictions = adv_logits.argmax(dim=1)

                adv_correct = adv_predictions.eq(targets)
                newly_wrong = clean_correct & ~adv_correct

                stats[eps]["clean_correct"] += int(
                    clean_correct.sum().item()
                )
                stats[eps]["attacked_wrong"] += int(
                    newly_wrong.sum().item()
                )
                stats[eps]["all_correct"] += int(
                    adv_correct.sum().item()
                )

        if (batch_num + 1) % 10 == 0:
            print(f"Processed {(batch_num + 1) * batch_size} images")

    total = len(indices)
    output_dir = ROOT / "results"
    output_dir.mkdir(exist_ok=True)

    rows = []

    print("\n=== FGSM Experimental Results ===")
    print(f"Model: ResNet18 | Device: {device} | Images: {total}")

    for eps, s in stats.items():
        initially_correct = s["clean_correct"]

        success_rate = (
            s["attacked_wrong"] / initially_correct * 100
            if initially_correct else 0
        )
        adv_accuracy = s["all_correct"] / total * 100

        row = {
            "epsilon_255": eps,
            "total_images": total,
            "initially_correct": initially_correct,
            "attack_successes": s["attacked_wrong"],
            "attack_success_rate": round(success_rate, 4),
            "adversarial_accuracy": round(adv_accuracy, 4),
        }
        rows.append(row)

        print(
            f"eps={eps:>2}/255 | "
            f"ASR={success_rate:6.2f}% | "
            f"Adversarial accuracy={adv_accuracy:6.2f}%"
        )

    output = output_dir / f"fgsm_{total}.csv"

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.limit < 0 or args.batch_size < 1:
        parser.error("limit must be >= 0 and batch-size >= 1")

    main(args.limit, args.batch_size)
