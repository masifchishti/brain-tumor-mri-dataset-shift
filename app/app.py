"""Research demo: upload brain MRI slice(s) of ONE patient and see the study's prediction, reliability check and conformal set.
Run locally:  python app/app.py        (needs weights, see weights/README.md)
"""
import os, sys
import numpy as np
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from btshift import load_model, load_thresholds, predict_patient, prepare_slice, CLASSES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W_NAME, T_NAME = "convnext_tiny_deploy_s42.pt", "deployment_thresholds.json"
MODEL_REPO = os.environ.get("MODEL_REPO", "Maciiii221/brain-tumor-mri-shift-convnext-tiny")


def _find(name):
    for d in (HERE, os.path.join(HERE, "weights"), os.path.join(HERE, "..", "weights"),
              os.path.join(HERE, "thresholds"), os.path.join(HERE, "..", "thresholds")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL_REPO, name)


MODEL = load_model(_find(W_NAME))
try:
    THR = load_thresholds(_find(T_NAME))
except Exception:
    THR = None

BANNER = (
    "**Research demo only. Not a medical device and not for diagnosis or patient care.** "
    "The model was trained on 233 patients from one public dataset (T1 contrast-enhanced, axial). "
    "In our study it lost accuracy on other cohorts, and on UCL pituitary tumors it mostly chose the glioma class. "
    "A confident answer here does not promise the same accuracy on your image."
)


def run(files, accept_r, alpha):
    if not files:
        return None, None, "Upload at least one slice."
    paths = [f if isinstance(f, str) else getattr(f, "name", f) for f in files]
    try:
        res = predict_patient(MODEL, paths, THR, accept_r=accept_r, alpha=alpha)
    except Exception as e:                       # show a plain message instead of a stack trace
        return None, None, f"Could not read the image(s): {e}"
    probs = {c: float(p) for c, p in zip(CLASSES, res["patient_probabilities"])}
    _, g = prepare_slice(paths[0])
    img = None if g is None else (np.clip((g + 3) / 9, 0, 1) * 255).astype(np.uint8)
    lines = [f"**Predicted class: {res['predicted_class']}**  ",
             f"Slices used: {res['n_slices_used']} (skipped: {res['n_slices_skipped']}). "
             f"Uncertainty score U = {res['U']:.3f}."]
    if res["n_slices_used"] == 1:
        lines.append("Only one slice: the study averages many slices of a patient into one decision.")
    if THR is None:
        lines.append("*Threshold file not found: probabilities only (no reliability check).*")
    else:
        verdict = "accepted" if res["accepted"] else "**rejected: send to a human reader**"
        lines.append(f"Reliability rule (accept {int(float(accept_r) * 100)}% of calibration patients, "
                     f"threshold {res['accept_threshold']:.3f}): {verdict}.")
        lines.append(f"Conformal set (alpha = {alpha}): {', '.join(res['conformal_set'])}. "
                     "The coverage guarantee holds only when new data look like the calibration data, "
                     "and it did not transfer to our external cohorts.")
    return probs, img, "\n\n".join(lines)


with gr.Blocks(title="Brain tumor MRI: dataset-shift research demo") as demo:
    gr.Markdown("# Brain tumor MRI classification: research demo")
    gr.Markdown(BANNER)
    with gr.Row():
        with gr.Column():
            files = gr.File(label="Slice(s) of ONE patient (PNG, JPG, TIF or .npy)", file_count="multiple",
                            type="filepath")
            accept_r = gr.Dropdown(["0.7", "0.8", "0.9", "0.95"], value="0.8", label="Calibration acceptance level")
            alpha = gr.Dropdown(["0.1", "0.05"], value="0.1", label="Conformal alpha")
            btn = gr.Button("Predict", variant="primary")
        with gr.Column():
            lab = gr.Label(label="Patient-level class probabilities", num_top_classes=3)
            im = gr.Image(label="Model input (first slice, after brain crop and brightness scaling)", interactive=False)
            txt = gr.Markdown()
    btn.click(run, [files, accept_r, alpha], [lab, im, txt])
    gr.Markdown("Code, data sources and the preregistration: see the GitHub repository and the OSF record "
                "(https://doi.org/10.17605/OSF.IO/WSJBA).")

if __name__ == "__main__":
    demo.launch()
