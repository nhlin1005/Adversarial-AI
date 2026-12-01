# Adversarial AI Security Lab

**CSE 425 — Computer Security | Adversarial Machine Learning**

This project studies **classification-integrity attacks** against an image classifier. We use a pretrained ImageNet-1K **ResNet18** model, create **white-box Fast Gradient Sign Method (FGSM)** adversarial examples, compare them with random pixel noise, and evaluate **JPEG compression** as a simple input-preprocessing defense.

The security question is: **Can an attacker make an AI system misclassify an image using small, deliberately chosen pixel changes, and how much does JPEG preprocessing help?**

## Security threat model

- **Protected asset:** Correct predictions from the image-classification system.
- **Attacker objective:** Cause an incorrect prediction (an **integrity violation**).
- **Attacker knowledge:** White-box access to the trained model and input gradients.
- **Attacker capability:** Modify each RGB input pixel by at most `epsilon/255` in the model's `[0, 1]` pixel space.
- **Scope:** Untargeted FGSM attacks on the resized/cropped input to ResNet18. This is an offline model-security evaluation, not an attack against a network or Wi-Fi system.

FGSM generates an adversarial input using

$$
x_{\mathrm{adv}} = \operatorname{clip}_{[0,1]}\left(x + \epsilon\,\operatorname{sign}\left(\nabla_x \mathcal{L}(\theta, x, y)\right)\right).
$$

Here, `x` is the original image, `y` is the true class, `theta` denotes model parameters, `L` is classification loss, and `epsilon` controls the allowed perturbation. `clip` keeps RGB values in `[0, 1]`.

## Dataset and model

- **Dataset:** [Imagenette](https://github.com/fastai/imagenette), 160-pixel edition, **3,925 validation images** across 10 classes.
- **Classifier:** `torchvision.models.resnet18` with `ResNet18_Weights.IMAGENET1K_V1` pretrained ImageNet-1K weights.
- **Evaluation:** Predictions are compared with the corresponding ImageNet-1K class indices for the 10 Imagenette classes.
- **Hardware:** Runs on CPU or CUDA; the experiments here were conducted with an NVIDIA RTX 5060 Ti.

**The `data/` dataset and pretrained model weights are intentionally excluded from GitHub.** Model weights are downloaded automatically by TorchVision when required.

## Main results

Measured on the full Imagenette validation set (`n = 3,925`), with FGSM perturbation budget **epsilon = 2/255** unless noted otherwise:

| Condition | Top-1 accuracy |
| --- | ---: |
| Clean images | 66.80% |
| Uniform random noise, same maximum per-pixel bound (3-seed mean) | 67.63% |
| FGSM attack | 1.50% |
| FGSM followed by JPEG quality 50 | 12.97% |
| FGSM followed by JPEG quality 75 | 6.24% |
| FGSM followed by JPEG quality 90 | 3.01% |

Of the **2,622** originally correctly classified images, FGSM at `2/255` caused **2,563** to become incorrect: **97.75% attack success rate**. JPEG quality 50 recovered correct predictions for **450** of those 2,563 attacked examples, but it did not reliably prevent misclassification.

**Interpretation:** Carefully chosen, gradient-guided perturbations were much more damaging than random noise. JPEG compression provided partial protection against this particular attack, but is **not** a general guarantee of adversarial robustness. The JPEG test is **non-adaptive**: attacks were generated against the original model, not against a JPEG-aware defense pipeline.

### Demonstration examples

- **Defense fails:** A *tench* image is predicted as *reel* after FGSM at `2/255`; JPEG quality 50 still predicts *reel*.
- **Defense succeeds:** `ILSVRC2012_val_00001440.JPEG` (*parachute*) is predicted as *airship* after FGSM; JPEG quality 50 restores *parachute*.

## Repository structure

```text
Adversarial-AI/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── baseline_classification.py      # Clean-image baseline
│   ├── fgsm_attack.py                  # FGSM evaluation across epsilon values
│   ├── random_noise_comparison.py      # Gradient-guided vs. random perturbations
│   ├── defense_evaluation.py           # JPEG defense evaluation
│   ├── visualize_attack.py             # Perturbation figure
│   └── demo_app.py                     # Interactive Streamlit dashboard
├── results/                           # Measured experiment CSVs
├── figures/                           # Saved visualizations
└── data/                              # Imagenette (local only; Git-ignored)
```

## Installation (Windows PowerShell)

Open PowerShell in the cloned repository directory.

### 1. Create and activate a Conda environment

```powershell
conda create -n CSE425_Adversarial python=3.11 -y
conda activate CSE425_Adversarial
```

If the environment already exists, activate it instead of creating it again.

### 2. Install dependencies

**For an NVIDIA GPU:** First install a compatible CUDA-enabled PyTorch and TorchVision pair using the commands provided by the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your operating system and GPU. Then run:

```powershell
python -m pip install -r requirements.txt
```

If you already have a working CUDA-enabled PyTorch/TorchVision installation, the second command should normally leave it in place. To check GPU availability:

```powershell
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

A CPU-only installation can also run the project, but full-dataset evaluation will be slower.

### 3. Download Imagenette (not tracked in Git)

From the repository root:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz" -OutFile "data/imagenette2-160.tgz"
tar -xzf "data/imagenette2-160.tgz" -C data
```

The expected validation directory is:

```text
data/imagenette2-160/val/
```

The archive may be deleted after extraction to save disk space:

```powershell
Remove-Item "data/imagenette2-160.tgz"
```

### 4. Launch the live demonstration

```powershell
python -m streamlit run src/demo_app.py
```

Open `http://localhost:8501`. Choose an image, adjust the FGSM epsilon and optional JPEG quality, then click **Generate demonstration**. The dashboard also includes a **Find JPEG recovery (Q50)** mode to locate a real example where compression restores the correct label.

The current demo uses the existing `results/baseline_3925.csv` to select originally correctly classified images. This CSV is included in the repository; the actual Imagenette images must be downloaded locally.

## Experiment scripts and outputs

| Script | Purpose | Main output |
| --- | --- | --- |
| `src/baseline_classification.py` | Measure clean-image performance | `results/baseline_*.csv` |
| `src/fgsm_attack.py` | Evaluate FGSM across attack budgets | `results/fgsm_*.csv` |
| `src/random_noise_comparison.py` | Compare FGSM to random perturbations | `results/noise_vs_fgsm_*.csv` |
| `src/defense_evaluation.py` | Measure JPEG preprocessing effects | `results/jpeg_defense_*.csv` |
| `src/visualize_attack.py` | Save visual explanation of FGSM | `figures/attack_vis_*.png` |
| `src/demo_app.py` | Interactive attack-and-defense dashboard | Browser demo and downloadable image |

The checked-in `results/` files contain the recorded experiment measurements; rerunning every evaluation is unnecessary just to use the interactive demonstration.

## Limitations and responsible use

- Results apply to **one pretrained model** and the Imagenette validation subset; they do not establish universal model vulnerability.
- FGSM is a **single-step white-box** method; stronger, targeted, transfer, or adaptive attacks were not evaluated.
- JPEG is applied **after** creating the adversarial example, so the reported gains do not establish robustness to an adversary who knows and optimizes through the defense.
- Random noise is matched by maximum pixel-change budget, not necessarily by mean perturbation magnitude.
- This repository is intended for **educational security analysis and controlled experimentation**.

## References

- Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572).
- [PyTorch/TorchVision pretrained ResNet18 documentation](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
- [Imagenette dataset](https://github.com/fastai/imagenette).
- [Streamlit documentation](https://docs.streamlit.io/).
