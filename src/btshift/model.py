"""Model and threshold loading. The deployment model is ConvNeXt-Tiny (timm), 3 output classes, seed 42."""
import json
import torch
import timm

ARCH = "convnext_tiny"


def load_model(weights_path, device="cpu"):
    m = timm.create_model(ARCH, pretrained=False, num_classes=3)
    sd = torch.load(weights_path, map_location=device)
    if isinstance(sd, dict) and "model" in sd:          # resume-style checkpoint
        sd = sd["model"]
    m.load_state_dict(sd)
    return m.to(device).eval()


def load_thresholds(path):
    """deployment_thresholds.json written by the lock step (T, w, rejection thresholds, conformal thresholds)."""
    with open(path) as f:
        return json.load(f)
