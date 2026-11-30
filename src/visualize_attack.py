"""CSE 425 — visualize one FGSM adversarial example."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

from baseline_classification import IMAGENETTE_TO_IMAGENET, DATA_DIR, ROOT

FIGURES_DIR = ROOT / "figures"
DEFAULT_BASELINE_CSV = ROOT / "results" / "baseline_3925.csv"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_path_text(path_text: str) -> str:
    return path_text.replace("\\", "/").strip()


def load_correct_images_from_csv(csv_path: Path):
    """Return list of relative image paths that were correctly classified."""
    if not csv_path.is_file():
        return []

    correct_paths = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            correct_value = str(row.get("correct", "")).strip().lower()
            if correct_value == "true":
                correct_paths.append(normalize_path_text(row["image"]))
    return correct_paths


def build_dataset():
    weights = ResNet18_Weights.IMAGENET1K_V1
    dataset = ImageFolder(root=str(DATA_DIR), transform=weights.transforms())
    return dataset, weights


def dataset_index_from_relpath(dataset, relpath: str):
    relpath = normalize_path_text(relpath)
    for idx, (abs_path, _) in enumerate(dataset.samples):
        sample_rel = normalize_path_text(str(Path(abs_path).relative_to(ROOT)))
        if sample_rel == relpath:
            return idx
    raise ValueError(f"Image not found in dataset: {relpath}")


def choose_dataset_index(dataset, baseline_csv: Path, pick: int, image_relpath: str | None):
    if image_relpath is not None:
        return dataset_index_from_relpath(dataset, image_relpath)

    correct_paths = load_correct_images_from_csv(baseline_csv)
    if correct_paths:
        if pick < 0 or pick >= len(correct_paths):
            raise ValueError(
                f"pick={pick} is out of range. There are {len(correct_paths)} "
                f"correctly classified images in {baseline_csv.name}."
            )
        return dataset_index_from_relpath(dataset, correct_paths[pick])

    if pick < 0 or pick >= len(dataset):
        raise ValueError(f"pick={pick} is out of range for dataset size {len(dataset)}.")

    return pick


def denormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    return x * std + mean


def chw_to_hwc_image(x: torch.Tensor):
    return x.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def signed_delta_visual(delta: torch.Tensor, epsilon_float: float):
    """Map signed perturbation in [-eps, eps] to [0, 1] for visualization."""
    if epsilon_float <= 0:
        return torch.full_like(delta, 0.5)
    return (delta / (2 * epsilon_float) + 0.5).clamp(0, 1)


def get_prediction_info(model, image_01: torch.Tensor, target_idx: int, mean, std, categories):
    """
    image_01: shape (1, 3, H, W), values in [0,1]
    """
    normalized = (image_01 - mean) / std
    logits = model(normalized)
    probabilities = torch.softmax(logits, dim=1)

    confidence, pred_idx = probabilities.max(dim=1)
    pred_idx = int(pred_idx.item())
    confidence = float(confidence.item())

    loss = F.cross_entropy(logits, torch.tensor([target_idx], device=image_01.device))
    return {
        "logits": logits,
        "probabilities": probabilities,
        "pred_idx": pred_idx,
        "pred_name": categories[pred_idx],
        "confidence": confidence,
        "loss": loss,
    }


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = MEAN.to(device)
    std = STD.to(device)

    dataset, weights = build_dataset()
    categories = weights.meta["categories"]

    sample_index = choose_dataset_index(
        dataset=dataset,
        baseline_csv=Path(args.baseline_csv),
        pick=args.pick,
        image_relpath=args.image_relpath,
    )

    model = resnet18(weights=weights).to(device).eval()

    normalized_tensor, class_index = dataset[sample_index]
    class_folder = dataset.classes[class_index]
    true_imagenet_idx = IMAGENETTE_TO_IMAGENET[class_folder]
    true_class_name = categories[true_imagenet_idx]

    sample_abs_path = Path(dataset.samples[sample_index][0])
    sample_rel_path = sample_abs_path.relative_to(ROOT)

    normalized_tensor = normalized_tensor.unsqueeze(0).to(device)
    original_01 = denormalize(normalized_tensor, mean, std).clamp(0, 1).detach()
    original_01.requires_grad_(True)

    clean_info = get_prediction_info(
        model=model,
        image_01=original_01,
        target_idx=true_imagenet_idx,
        mean=mean,
        std=std,
        categories=categories,
    )

    gradient = torch.autograd.grad(clean_info["loss"], original_01)[0]
    epsilon_float = args.epsilon / 255.0

    delta = epsilon_float * gradient.sign()
    adversarial_01 = (original_01.detach() + delta).clamp(0, 1)
    actual_delta = adversarial_01 - original_01.detach()

    adv_info = get_prediction_info(
        model=model,
        image_01=adversarial_01,
        target_idx=true_imagenet_idx,
        mean=mean,
        std=std,
        categories=categories,
    )

    clean_image = chw_to_hwc_image(original_01[0])
    adv_image = chw_to_hwc_image(adversarial_01[0])
    delta_vis = chw_to_hwc_image(signed_delta_visual(actual_delta[0], epsilon_float))
    amplified_effect = chw_to_hwc_image(
        (original_01[0].detach() + args.amplify * actual_delta[0].detach()).clamp(0, 1)
    )

    linf = float(actual_delta.abs().max().item())
    l2 = float(torch.linalg.vector_norm(actual_delta, ord=2).item())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"attack_vis_eps{args.epsilon}_pick{args.pick}.png"
    output_path = FIGURES_DIR / out_name

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(clean_image)
    axes[0].set_title(
        "Original Image\n"
        f"Pred: {clean_info['pred_name']}\n"
        f"Conf: {clean_info['confidence']:.2%}"
    )
    axes[0].axis("off")

    axes[1].imshow(delta_vis)
    axes[1].set_title(
        "Signed Perturbation\n"
        f"ε = {args.epsilon}/255"
    )
    axes[1].axis("off")

    axes[2].imshow(amplified_effect)
    axes[2].set_title(
        f"Amplified Effect\n"
        f"(clean + {args.amplify}×delta)"
    )
    axes[2].axis("off")

    axes[3].imshow(adv_image)
    axes[3].set_title(
        "Adversarial Image\n"
        f"Pred: {adv_info['pred_name']}\n"
        f"Conf: {adv_info['confidence']:.2%}"
    )
    axes[3].axis("off")

    fig.suptitle(
        "FGSM White-Box Attack Visualization\n"
        f"True class: {true_class_name}",
        fontsize=14,
    )

    fig.text(
        0.5,
        0.02,
        f"Image: {sample_rel_path} | "
        f"True label: {true_class_name} | "
        f"Clean correct: {clean_info['pred_idx'] == true_imagenet_idx} | "
        f"Adversarial correct: {adv_info['pred_idx'] == true_imagenet_idx} | "
        f"L∞={linf:.6f} ({linf * 255:.2f}/255), L2={l2:.4f}",
        ha="center",
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.90])
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print("\n=== FGSM Visualization Saved ===")
    print(f"Device:             {device}")
    print(f"Selected image:     {sample_rel_path}")
    print(f"True class:         {true_class_name}")
    print(f"Clean prediction:   {clean_info['pred_name']} ({clean_info['confidence']:.2%})")
    print(f"Adversarial pred:   {adv_info['pred_name']} ({adv_info['confidence']:.2%})")
    print(f"Epsilon:            {args.epsilon}/255")
    print(f"L_inf perturbation: {linf:.6f} ({linf * 255:.2f}/255)")
    print(f"L2 perturbation:    {l2:.4f}")
    print(f"Saved figure:       {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epsilon",
        type=int,
        default=2,
        help="FGSM epsilon in pixel units out of 255 (e.g. 2, 4, 8, 16).",
    )
    parser.add_argument(
        "--pick",
        type=int,
        default=0,
        help="Which correctly classified image to use from baseline CSV.",
    )
    parser.add_argument(
        "--amplify",
        type=float,
        default=12.0,
        help="Amplification factor for perturbation effect visualization.",
    )
    parser.add_argument(
        "--baseline-csv",
        type=str,
        default=str(DEFAULT_BASELINE_CSV),
        help="Path to baseline CSV used to select correctly classified images.",
    )
    parser.add_argument(
        "--image-relpath",
        type=str,
        default=None,
        help="Optional exact image relative path (overrides --pick).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure after saving.",
    )

    args = parser.parse_args()

    if args.epsilon < 0:
        parser.error("epsilon must be >= 0")
    if args.pick < 0:
        parser.error("pick must be >= 0")
    if args.amplify <= 0:
        parser.error("amplify must be > 0")

    main(args)