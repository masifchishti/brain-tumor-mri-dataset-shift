"""Grad-CAM for the deployment model (same recipe as scripts/explain.py: last ConvNeXt stage, class score, ReLU, bilinear upsampling)."""
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from .preprocess import prepare_slice
from .predict import CLASSES

SIZE = 224


def gradcam_slice(model, path_or_array):
    """One slice -> (class index the map is for, slice logits, Grad-CAM map 224x224 scaled to 0-1 inside the brain, processed image).
    The map is for the class the model gives this slice. Returns None if the slice is unusable."""
    x, g = prepare_slice(path_or_array)
    if x is None:
        return None
    xt = torch.from_numpy(x[None]).float()
    acts = {}
    h = model.stages[-1].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    try:
        with torch.enable_grad():
            lg = model(xt)
            pred = int(lg.argmax(1))
            grad = torch.autograd.grad(lg[0, pred], acts["a"])[0]
    finally:
        h.remove()
    a = acts["a"].detach()
    cam = F.relu((grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
    brain = g > g.min() + 1e-6
    cam = np.where(brain, cam, 0.0)
    m = cam.max()
    cam = cam / m if m > 0 else cam
    return pred, lg.detach()[0].numpy(), cam.astype(np.float32), g


def overlay(g, cam, alpha=0.45):
    """Colour the Grad-CAM map (blue = low, red = high) over the processed slice. Returns an RGB uint8 image."""
    base = (np.clip((g + 3) / 9, 0, 1) * 255).astype(np.uint8)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    rgb = np.repeat(base[:, :, None], 3, 2).astype(np.float32)
    w = (alpha * (cam > 0.05))[:, :, None]
    return (rgb * (1 - w) + heat.astype(np.float32) * w).astype(np.uint8)
