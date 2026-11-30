"""CSE 425: compact, presentation-ready ResNet18 FGSM + JPEG demo.

Save as src/demo_app.py, then run from the repository root:
    python -m streamlit run src/demo_app.py

The FGSM attack is computed on the model's preprocessed RGB image (224x224).
JPEG compression is applied *after* the attack (non-adaptive evaluation).
"""

import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from baseline_classification import ROOT, DATA_DIR, IMAGENETTE_TO_IMAGENET

BASELINE_CSV = ROOT / "results" / "baseline_3925.csv"
NOISE_CSV = ROOT / "results" / "noise_vs_fgsm_3925_eps2.csv"
DEFENSE_CSV = ROOT / "results" / "jpeg_defense_3925_eps2.csv"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

st.set_page_config(page_title="Adversarial AI Security Lab", layout="wide", page_icon="🛡️")

# Use CSS only to reduce vertical spacing. No app interaction depends on CSS.
st.markdown("""<style>
.block-container {padding-top: 1.1rem; padding-bottom: 1.3rem; max-width: 1500px;}
[data-testid="stMetric"] {padding: 0.3rem 0.5rem; border: 1px solid rgba(120,120,120,.18); border-radius: .5rem;}
[data-testid="stMetricValue"] {font-size: 1.3rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, weights, device


@st.cache_data
def get_candidates(csv_path_str):
    candidates = []
    with Path(csv_path_str).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["correct"].strip().lower() != "true":
                continue
            # CSV paths might use either Windows or POSIX separators.
            relative = Path(*row["image"].replace("\\", "/").split("/"))
            full_path = ROOT / relative
            if full_path.is_file():
                candidates.append({
                    "path": str(full_path),
                    "name": relative.name,
                    "true_class": row["true_class"],
                })
    return candidates


def rgb_array(tensor):
    return tensor[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def array_to_tensor(array, device):
    return torch.from_numpy(np.asarray(array).copy()).permute(2, 0, 1).unsqueeze(0).to(
        device=device, dtype=torch.float32
    )


def jpeg_roundtrip(array, quality):
    rgb_uint8 = np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
    with io.BytesIO() as buffer:
        Image.fromarray(rgb_uint8).save(buffer, format="JPEG", quality=quality, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return np.asarray(compressed.convert("RGB"), dtype=np.uint8).copy().astype(np.float32) / 255.0


def classify(model, x, mean, std, categories):
    with torch.no_grad():
        logits = model((x - mean) / std)
        probabilities = logits.softmax(dim=1)
        confidence, idx = probabilities.max(dim=1)
    i = int(idx.item())
    return {"idx": i, "label": categories[i], "confidence": float(confidence.item())}


def run_attack(path, epsilon_pixels, jpeg_quality, model, weights, device):
    folder = Path(path).parent.name
    if folder not in IMAGENETTE_TO_IMAGENET:
        raise ValueError(f"Unknown Imagenette class folder: {folder}")
    target_idx = IMAGENETTE_TO_IMAGENET[folder]
    categories = weights.meta["categories"]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    with Image.open(path) as source:
        x_norm = weights.transforms()(source.convert("RGB")).unsqueeze(0).to(device)
    clean = (x_norm * std + mean).clamp(0, 1).detach().requires_grad_(True)

    logits = model((clean - mean) / std)
    target = torch.tensor([target_idx], device=device)
    gradient = torch.autograd.grad(F.cross_entropy(logits, target), clean)[0]
    eps = epsilon_pixels / 255.0
    adversarial = (clean.detach() + eps * gradient.sign()).clamp(0, 1)
    delta = adversarial - clean.detach()

    clean_pred = classify(model, clean.detach(), mean, std, categories)
    attack_pred = classify(model, adversarial, mean, std, categories)
    clean_np = rgb_array(clean)
    adv_np = rgb_array(adversarial)
    # Magnify perturbation for visualization, not for reclassification.
    perturb_np = rgb_array((delta / (2 * eps) + 0.5) if eps else torch.full_like(delta, 0.5))

    result = {
        "path": str(path), "true_idx": target_idx, "true_label": categories[target_idx],
        "clean": clean_np, "adv": adv_np, "perturb": perturb_np,
        "clean_pred": clean_pred, "adv_pred": attack_pred,
        "epsilon": float(epsilon_pixels), "linf": float(delta.abs().max().item()),
        "jpeg_quality": jpeg_quality,
    }
    if jpeg_quality is not None:
        defended_clean = jpeg_roundtrip(clean_np, jpeg_quality)
        defended_adv = jpeg_roundtrip(adv_np, jpeg_quality)
        result.update({
            "defended_clean": defended_clean,
            "defended_adv": defended_adv,
            "defended_clean_pred": classify(model, array_to_tensor(defended_clean, device), mean, std, categories),
            "defended_adv_pred": classify(model, array_to_tensor(defended_adv, device), mean, std, categories),
        })
    return result


def label_of(pred):
    return f"{pred['label']} · {pred['confidence']:.1%} confidence"


def slide_png(result):
    """A PPT-ready 4-panel summary of the *actual* predictions."""
    panels = [
        (result["clean"], "Original", label_of(result["clean_pred"])),
        (result["perturb"], "Perturbation", "Rescaled for visibility"),
        (result["adv"], "FGSM adversarial", label_of(result["adv_pred"])),
    ]
    if "defended_adv" in result:
        panels.append((result["defended_adv"], f"JPEG Q{result['jpeg_quality']}", label_of(result["defended_adv_pred"])))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    fig.patch.set_facecolor("white")
    for ax, (pixels, title, subtitle) in zip(axes, panels):
        ax.imshow(pixels)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel(subtitle, fontsize=9)
        ax.axis("off")
        # axis(off) hides xlabel, so put label explicitly below the image
        ax.text(0.5, -0.06, subtitle, ha="center", va="top", transform=ax.transAxes, fontsize=9)
    fig.suptitle(f"FGSM white-box attack | True class: {result['true_label']} | ε = {result['epsilon']:g}/255", fontsize=15)
    fig.subplots_adjust(left=.025, right=.975, bottom=.14, top=.82, wspace=.16)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, facecolor="white")
    plt.close(fig)
    return buffer.getvalue()


def results_summary():
    """Use recorded experiment CSVs rather than invented demo metrics."""
    if not NOISE_CSV.is_file() or not DEFENSE_CSV.is_file():
        st.caption("Full-dataset results will appear here when the two experiment CSV files are available.")
        return
    noise = pd.read_csv(NOISE_CSV)
    defense = pd.read_csv(DEFENSE_CSV)
    clean_rows = noise[noise["method"] == "Clean"]
    fgsm_rows = noise[noise["method"] == "FGSM"]
    random_rows = noise[noise["method"] == "Random uniform"]
    if clean_rows.empty or fgsm_rows.empty or random_rows.empty:
        st.warning("Result CSV is missing required evaluation rows.")
        return
    accuracy = {
        "Clean": float(clean_rows.iloc[0]["accuracy_pct"]),
        "Random noise (mean)": float(random_rows["accuracy_pct"].mean()),
        "FGSM": float(fgsm_rows.iloc[0]["accuracy_pct"]),
    }
    jpeg_rows = defense[defense["defense"] == "JPEG"]
    for _, row in jpeg_rows.iterrows():
        accuracy[f"FGSM + JPEG Q{int(row['jpeg_quality'])}"] = float(row["adversarial_accuracy_pct"])
    st.bar_chart(pd.DataFrame({"Accuracy (%)": accuracy}), horizontal=True, color="#3b82f6")
    st.caption("Measured ImageNet-1K top-1 accuracy on 3,925 Imagenette validation images, ε=2/255. JPEG is non-adaptive.")


st.title("Adversarial AI Security Lab")
st.caption("CSE 425 | ResNet18 · Imagenette · White-box FGSM · Local CUDA inference")

if not DATA_DIR.is_dir() or not BASELINE_CSV.is_file():
    st.error("Missing Imagenette validation images or results/baseline_3925.csv in the project folder.")
    st.stop()

model, weights, device = get_model()
candidates = get_candidates(str(BASELINE_CSV))
if not candidates:
    st.error("No correctly classified Imagenette examples were found.")
    st.stop()

with st.sidebar:
    st.header("Experiment controls")
    st.caption(f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    mode = st.radio(
        "Demo scenario",
        ["Browse example", "Find JPEG recovery (Q50)"],
        help="Recovery search checks candidates until JPEG restores a correct prediction.",
    )
    visible = st.number_input("Images to browse", min_value=10, max_value=len(candidates), value=min(100, len(candidates)), step=10)
    candidate_index = st.selectbox(
        "Image", options=range(min(int(visible), len(candidates))),
        format_func=lambda i: f"{i}: {candidates[i]['true_class']} — {candidates[i]['name'][-19:]}",
    )
    epsilon = st.slider("FGSM epsilon / 255", 0.0, 16.0, 2.0, 0.5)
    defense_label = st.selectbox("JPEG preprocessing", ["Off", "Q50", "Q75", "Q90"])
    defense_quality = None if defense_label == "Off" else int(defense_label[1:])
    if mode == "Find JPEG recovery (Q50)":
        st.caption("Search uses ε=2/255 and JPEG Q50 regardless of the sliders above.")
        max_scan = st.slider("Maximum images to search", 20, 500, 150, 10)
    run = st.button("Generate demonstration", type="primary", use_container_width=True)
    st.caption("Attack: model gradients are available. JPEG is applied afterward; this is not an adaptive-defense test.")

if run:
    if mode == "Browse example":
        with st.spinner("Running FGSM on selected image..."):
            result = run_attack(candidates[candidate_index]["path"], epsilon, defense_quality, model, weights, device)
        st.session_state["latest_result"] = result
        st.session_state["scenario_note"] = "Selected example"
    else:
        found = None
        progress = st.progress(0, text="Finding an example recovered by JPEG Q50...")
        for i, candidate in enumerate(candidates[:max_scan]):
            result = run_attack(candidate["path"], 2.0, 50, model, weights, device)
            originally_correct = result["clean_pred"]["idx"] == result["true_idx"]
            attack_broke = result["adv_pred"]["idx"] != result["true_idx"]
            jpeg_recovers = result["defended_adv_pred"]["idx"] == result["true_idx"]
            if originally_correct and attack_broke and jpeg_recovers:
                found = (i, result)
                break
            progress.progress((i + 1) / max_scan)
        progress.empty()
        if found:
            i, result = found
            st.session_state["latest_result"] = result
            st.session_state["scenario_note"] = f"JPEG-recovered example #{i} ({Path(result['path']).name})"
        else:
            st.warning(f"No recovery found in the first {max_scan} candidates. Increase the scan limit.")

if "latest_result" not in st.session_state:
    st.info("Choose a scenario in the sidebar and click **Generate demonstration**.")
    with st.expander("Dataset-wide experimental results", expanded=True):
        results_summary()
    st.stop()

r = st.session_state["latest_result"]
st.subheader(st.session_state.get("scenario_note", "Latest attack"))

clean_ok = r["clean_pred"]["idx"] == r["true_idx"]
adv_ok = r["adv_pred"]["idx"] == r["true_idx"]
attack_success = clean_ok and not adv_ok

metrics = st.columns(4)
metrics[0].metric("True class", r["true_label"])
metrics[1].metric("FGSM epsilon", f"{r['epsilon']:g}/255")
metrics[2].metric("Actual max pixel change", f"{r['linf'] * 255:.4f}/255")
metrics[3].metric("Attack outcome", "Succeeded" if attack_success else "Not successful")

panel_items = [
    ("Original", r["clean"], r["clean_pred"]),
    ("Perturbation (amplified)", r["perturb"], None),
    ("FGSM adversarial", r["adv"], r["adv_pred"]),
]
if "defended_adv" in r:
    panel_items.append((f"JPEG Q{r['jpeg_quality']}", r["defended_adv"], r["defended_adv_pred"]))

columns = st.columns(len(panel_items), gap="small")
for column, (heading, pixels, prediction) in zip(columns, panel_items):
    with column:
        st.markdown(f"**{heading}**")
        st.image(pixels, width=255)
        if prediction is not None:
            st.caption(label_of(prediction))
            if heading.startswith("JPEG"):
                recovered = attack_success and prediction["idx"] == r["true_idx"]
                if recovered:
                    st.success("Prediction recovered")
                elif prediction["idx"] == r["true_idx"]:
                    st.info("Correct after JPEG")
                else:
                    st.warning("Still incorrect")
        else:
            st.caption("Colors rescaled; not the visible image noise")

if "defended_clean_pred" in r:
    st.caption(f"JPEG clean-image control: {label_of(r['defended_clean_pred'])}")

with st.expander("FGSM methodology"):
    st.latex(r"x_{adv} = \operatorname{clip}_{[0,1]}\left(x + \epsilon\,\operatorname{sign}(\nabla_x L(\theta,x,y))\right)")
    st.write("Untargeted white-box FGSM on the resized/cropped RGB model input; ε bounds each pixel channel before JPEG compression. The perturbation panel exaggerates the changes for visibility.")

with st.expander("Dataset-wide experimental results (not this single image)", expanded=True):
    results_summary()

st.download_button(
    "Download PPT-ready comparison PNG",
    data=slide_png(r),
    file_name=f"fgsm_demo_eps{r['epsilon']:g}.png",
    mime="image/png",
    use_container_width=True,
)
st.caption("Everything runs locally; the app does not upload Imagenette images. A JPEG recovery example does not imply robustness to adaptive attacks.")
