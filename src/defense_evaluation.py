
"""CSE 425 — JPEG preprocessing defense against white-box FGSM.

Attack model: pretrained ResNet18 (ImageNet-1K V1)
Dataset: Imagenette validation
Defense evaluation: non-adaptive JPEG preprocessing
"""

import argparse
import csv
import io
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

from baseline_classification import (
    DATA_DIR,
    IMAGENETTE_TO_IMAGENET,
    ROOT,
    select_images,
)

QUALITIES = (50, 75, 90)
RESULTS_DIR = ROOT / "results"


def jpeg_compress_batch(images, quality):
    """JPEG round-trip on RGB tensors with pixel values in [0, 1].

    images: (B, 3, H, W), CPU or GPU tensor.
    Returns: same shape, CPU float tensor in [0, 1].
    """
    output = []

    for image in images.detach().cpu():
        array = (
            image.clamp(0, 1)
            .permute(1, 2, 0)
            .numpy()
        )
        array = np.rint(array * 255).astype(np.uint8)

        pil_image = Image.fromarray(array, mode="RGB")

        with io.BytesIO() as buffer:
            pil_image.save(
                buffer,
                format="JPEG",
                quality=quality,
                subsampling=0,
            )
            buffer.seek(0)

            with Image.open(buffer) as decoded:
                restored = np.asarray(
                    decoded.convert("RGB"),
                    dtype=np.uint8,
                ).copy()

        tensor = torch.from_numpy(
            restored
        ).permute(2, 0, 1).float() / 255.0

        output.append(tensor)

    return torch.stack(output, dim=0)


def make_stats():
    return {
        "clean_correct": 0,
        "adv_correct": 0,
        "attacked_wrong": 0,
        "recovered": 0,
        "lost_clean": 0,
    }


def main(limit, batch_size, epsilon_pixels):
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Dataset missing: {DATA_DIR}")

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).to(device).eval()

    dataset = ImageFolder(
        str(DATA_DIR),
        transform=weights.transforms(),
    )

    if set(dataset.classes) != set(IMAGENETTE_TO_IMAGENET):
        raise ValueError("Unexpected Imagenette classes")

    selected_indices = select_images(dataset, limit)

    loader = DataLoader(
        Subset(dataset, selected_indices),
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

    def predict(images):
        return model((images - mean) / std).argmax(dim=1)

    epsilon = epsilon_pixels / 255.0

    initial_correct = 0
    original_adv_correct = 0
    original_attack_success = 0
    max_perturbation = 0.0

    stats = {quality: make_stats() for quality in QUALITIES}
    processed = 0

    print("\n=== CSE 425 JPEG Defense Evaluation ===")
    print(f"Device:         {device}")
    print(f"Model:          ResNet18")
    print(f"Images:         {len(selected_indices)}")
    print(f"FGSM epsilon:   {epsilon_pixels}/255")
    print(f"JPEG qualities: {QUALITIES}")
    print("JPEG chroma subsampling: disabled (4:4:4)")

    start_time = time.perf_counter()

    for images, labels in loader:
        images = images.to(device)
        targets = label_map[labels.to(device)]

        # Reverse ResNet normalization to RGB [0, 1].
        original = (images * std + mean).clamp(0, 1)
        original = original.detach().requires_grad_(True)

        clean_logits = model((original - mean) / std)
        clean_pred = clean_logits.argmax(dim=1)
        clean_ok = clean_pred.eq(targets)

        initial_correct += int(clean_ok.sum().item())

        # FGSM: maximize loss of the original, undefended model.
        loss = F.cross_entropy(clean_logits, targets)
        gradient = torch.autograd.grad(loss, original)[0]

        with torch.no_grad():
            clean_rgb = original.detach()
            adversarial = (
                clean_rgb + epsilon * gradient.sign()
            ).clamp(0, 1)

            difference = (adversarial - clean_rgb).abs().max()
            max_perturbation = max(
                max_perturbation, float(difference.item())
            )

            adv_pred = predict(adversarial)
            adv_ok = adv_pred.eq(targets)

            original_adv_correct += int(adv_ok.sum().item())

            # Count only failures among initially correct images.
            originally_broken = clean_ok & ~adv_ok

            original_attack_success += int(
                originally_broken.sum().item()
            )

            for quality in QUALITIES:
                compressed_clean = jpeg_compress_batch(
                    clean_rgb, quality
                ).to(device)

                compressed_adv = jpeg_compress_batch(
                    adversarial, quality
                ).to(device)

                defended_clean_ok = predict(
                    compressed_clean
                ).eq(targets)

                defended_adv_ok = predict(
                    compressed_adv
                ).eq(targets)

                s = stats[quality]

                s["clean_correct"] += int(
                    defended_clean_ok.sum().item()
                )
                s["adv_correct"] += int(
                    defended_adv_ok.sum().item()
                )
                s["attacked_wrong"] += int(
                    (clean_ok & ~defended_adv_ok).sum().item()
                )

                # Recovery specifically among FGSM-broken samples.
                s["recovered"] += int(
                    (originally_broken & defended_adv_ok).sum().item()
                )

                # Clean accuracy failures introduced by JPEG.
                s["lost_clean"] += int(
                    (clean_ok & ~defended_clean_ok).sum().item()
                )

        processed += len(images)

        if processed % 320 < len(images) or processed == len(selected_indices):
            print(f"Processed {processed}/{len(selected_indices)}")

    total = len(selected_indices)

    def percentage(numerator, denominator):
        return (
            100.0 * numerator / denominator
            if denominator > 0 else 0.0
        )

    clean_accuracy = percentage(initial_correct, total)
    attack_accuracy = percentage(original_adv_correct, total)
    attack_success = percentage(
        original_attack_success, initial_correct
    )

    rows = [{
        "defense": "None",
        "jpeg_quality": "",
        "epsilon_255": epsilon_pixels,
        "total_images": total,
        "originally_correct": initial_correct,
        "clean_accuracy_pct": round(clean_accuracy, 4),
        "adversarial_accuracy_pct": round(attack_accuracy, 4),
        "attack_success_rate_pct": round(attack_success, 4),
        "recovered_count": 0,
        "recovery_rate_pct": 0.0,
        "lost_clean_count": 0,
    }]

    for quality in QUALITIES:
        s = stats[quality]

        rows.append({
            "defense": "JPEG",
            "jpeg_quality": quality,
            "epsilon_255": epsilon_pixels,
            "total_images": total,
            "originally_correct": initial_correct,
            "clean_accuracy_pct": round(
                percentage(s["clean_correct"], total), 4
            ),
            "adversarial_accuracy_pct": round(
                percentage(s["adv_correct"], total), 4
            ),
            "attack_success_rate_pct": round(
                percentage(s["attacked_wrong"], initial_correct), 4
            ),
            "recovered_count": s["recovered"],
            "recovery_rate_pct": round(
                percentage(
                    s["recovered"], original_attack_success
                ), 4
            ),
            "lost_clean_count": s["lost_clean"],
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / (
        f"jpeg_defense_{total}_eps{epsilon_pixels:g}.csv"
    )

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Results ===")
    print(
        f"{'Defense':<12} {'Clean Acc':>12} "
        f"{'Adv Acc':>12} {'ASR':>12} {'Recovery':>12}"
    )

    for row in rows:
        name = (
            "No defense"
            if row["defense"] == "None"
            else f"JPEG Q{row['jpeg_quality']}"
        )

        print(
            f"{name:<12} "
            f"{row['clean_accuracy_pct']:>11.2f}% "
            f"{row['adversarial_accuracy_pct']:>11.2f}% "
            f"{row['attack_success_rate_pct']:>11.2f}% "
            f"{row['recovery_rate_pct']:>11.2f}%"
        )

    print(f"\nMaximum pre-JPEG perturbation: {max_perturbation:.8f}")
    print(f"Expected maximum bound:        {epsilon:.8f}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f}s")
    print(f"Results saved: {output}")

    assert max_perturbation <= epsilon + 1e-6, (
        "FGSM perturbation exceeded epsilon"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=100,
        help="Number of validation images (0 = entire dataset)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32
    )
    parser.add_argument(
        "--epsilon", type=float, default=2.0
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("limit must be >= 0")
    if args.batch_size < 1:
        parser.error("batch-size must be >= 1")
    if not (0 <= args.epsilon <= 255):
        parser.error("epsilon must be between 0 and 255")

    main(args.limit, args.batch_size, args.epsilon)
