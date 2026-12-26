"""Smoke test with a randomly initialised network (no trained weights needed). Checks shapes and the decision logic only."""
import numpy as np, torch, timm, tempfile, os, json
from btshift import load_model, predict_patient
from btshift.preprocess import prepare_slice, SIZE


def fake_slice(seed=0):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[:256, :256]
    brain = ((yy - 128) ** 2 / 100 ** 2 + (xx - 128) ** 2 / 80 ** 2) < 1
    return (brain * (200 + 30 * r.standard_normal((256, 256)))).clip(0, 255).astype(np.float32)


def test_preprocess():
    x, g = prepare_slice(fake_slice())
    assert x.shape == (3, SIZE, SIZE) and g.shape == (SIZE, SIZE)
    assert g.min() == -3.0 and g.max() <= 6.0


def test_predict():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.pt")
    torch.save(timm.create_model("convnext_tiny", pretrained=False, num_classes=3).state_dict(), p)
    m = load_model(p)
    thr = {"T_deploy": 1.0, "w": 0.0, "accept_tau": {"0.8": 0.5},
           "conformal_patient": {"0.1": {str(c): {"qhat": None} for c in range(3)}}}
    r = predict_patient(m, [fake_slice(1), fake_slice(2)], thr)
    assert abs(r["patient_probabilities"].sum() - 1) < 1e-6
    assert r["conformal_set"] == ["meningioma", "glioma", "pituitary"]   # full set when no threshold exists
    assert r["n_slices_used"] == 2
