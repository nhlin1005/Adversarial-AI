
"""CSE 425: Compare random noise and FGSM under an equal L-infinity budget."""

import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

from baseline_classification import (
    DATA_DIR,
    IMAGENETTE_TO_IMAGENET,
    ROOT,
    select_images,
)

RESULTS_DIR = ROOT / "results"
SEEDS = (42, 123, 2026)


def initialize_model_and_data(limit, batch_size, device):
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).to(device).eval()

    dataset = ImageFolder(
        str(DATA_DIR),
        transform=weights.transforms(),
    )

    indices = select_images(dataset, limit)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    label_map = torch.tensor(
        [IMAGENETTE_TO_IMAGENET[name] for name in dataset.classes],
        device=device,
        dtype=torch.long,
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406], device=device
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225], device=device
    ).view(1, 3, 1, 1)

    return model, loader, label_map, mean, std, len(indices)


def make_stats():
    return {
        "correct": 0,
        "flipped_from_correct": 0,
        "max_linf": 0.0,
    }


def update_stats(stats, predictions, targets, clean_correct, delta):
    correct = predictions.eq(targets)

    stats["correct"] += int(correct.sum().item())
    stats["flipped_from_correct"] += int(
        (clean_correct & ~correct).sum().item()
    )
    stats["max_linf"] = max(
        stats["max_linf"],
        float(delta.abs().max().item()),
    )


def main(limit, batch_size, epsilon_pixels):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset missing: {DATA_DIR}")

    model, loader, label_map, mean, std, total = (
        initialize_model_and_data(limit, batch_size, device)
    )

    epsilon = epsilon_pixels / 255.0

    clean_correct_count = 0
    fgsm_stats = make_stats()
    noise_stats = {seed: make_stats() for seed in SEEDS}

    # Independent, reproducible random-number streams.
    generators = {
        seed: torch.Generator(device="cpu").manual_seed(seed)
        for seed in SEEDS
    }

    print("\n=== Random Noise vs FGSM ===")
    print(f"Device:  {device}")
    print(f"Images:  {total}")
    print(f"Epsilon: {epsilon_pixels}/255")

    processed = 0

    for images, labels in loader:
        images = images.to(device)
        targets = label_map[labels.to(device)]

        # Convert normalized model inputs to RGB [0, 1].
        original = (images * std + mean).clamp(0, 1).detach()
        original.requires_grad_(True)

        logits = model((original - mean) / std)
        clean_predictions = logits.argmax(dim=1)
        clean_correct = clean_predictions.eq(targets)

        clean_correct_count += int(clean_correct.sum().item())

        # White-box untargeted FGSM.
        loss = F.cross_entropy(logits, targets)
        gradient = torch.autograd.grad(loss, original)[0]

        with torch.no_grad():
            clean_rgb = original.detach()

            fgsm_image = (
                clean_rgb + epsilon * gradient.sign()
            ).clamp(0, 1)

            fgsm_predictions = model(
                (fgsm_image - mean) / std
            ).argmax(dim=1)

            update_stats(
                fgsm_stats,
                fgsm_predictions,
                targets,
                clean_correct,
                fgsm_image - clean_rgb,
            )

            # Random control: independent uniform RGB noise.
            for seed in SEEDS:
                random_values = torch.rand(
                    clean_rgb.shape,
                    generator=generators[seed],
                    dtype=clean_rgb.dtype,
                    device="cpu",
                ).to(device)

                noise = epsilon * (2 * random_values - 1)
                noisy_image = (clean_rgb + noise).clamp(0, 1)

                noise_predictions = model(
                    (noisy_image - mean) / std
                ).argmax(dim=1)

                update_stats(
                    noise_stats[seed],
                    noise_predictions,
                    targets,
                    clean_correct,
                    noisy_image - clean_rgb,
                )

        processed += len(images)
        if processed % 320 < len(images) or processed == total:
            print(f"Processed {processed}/{total}")

    if clean_correct_count == 0:
        raise RuntimeError("No correctly classified baseline images")

    def make_row(method, seed, stats):
        return {
            "method": method,
            "seed": seed,
            "epsilon_255": epsilon_pixels,
            "total_images": total,
            "initially_correct": clean_correct_count,
            "correct_after": stats["correct"],
            "accuracy_pct": round(
                100 * stats["correct"] / total, 4
            ),
            "flipped_from_correct": stats["flipped_from_correct"],
            "flip_rate_pct": round(
                100 * stats["flipped_from_correct"]
                / clean_correct_count, 4
            ),
            "max_linf": round(stats["max_linf"], 8),
        }

    clean_row = make_row(
        "Clean", "",
        {"correct": clean_correct_count,
         "flipped_from_correct": 0, "max_linf": 0.0},
    )

    rows = [clean_row, make_row("FGSM", "", fgsm_stats)]

    for seed in SEEDS:
        rows.append(make_row("Random uniform", seed, noise_stats[seed]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / (
        f"noise_vs_fgsm_{total}_eps{epsilon_pixels:g}.csv"
    )

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Results ===")
    print(f"Clean accuracy: {clean_row['accuracy_pct']:.2f}%")

    for row in rows[1:]:
        label = (
            f"{row['method']} (seed={row['seed']})"
            if row["seed"] != "" else row["method"]
        )
        print(
            f"{label:<27} "
            f"Accuracy={row['accuracy_pct']:6.2f}% | "
            f"Flip rate={row['flip_rate_pct']:6.2f}% | "
            f"L_inf={row['max_linf']:.6f}"
        )

    random_accuracy = [
        row["accuracy_pct"]
        for row in rows if row["method"] == "Random uniform"
    ]

    print(
        "\nRandom noise mean accuracy: "
        f"{statistics.mean(random_accuracy):.2f}%"
    )
    print(
        "Random noise sample std: "
        f"{statistics.stdev(random_accuracy):.2f} percentage points"
    )
    print(f"CSV saved: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=2.0)
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("limit must be >= 0")
    if args.batch_size < 1:
        parser.error("batch-size must be >= 1")
    if not (0 <= args.epsilon <= 255):
        parser.error("epsilon must be between 0 and 255")

    main(args.limit, args.batch_size, args.epsilon)
