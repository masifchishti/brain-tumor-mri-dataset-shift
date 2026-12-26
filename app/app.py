"""Research demo: upload brain MRI slice(s) of ONE patient and see the study's prediction, reliability check,
conformal set, Grad-CAM map and a PDF report.  Research use only.
Run locally:  python app/app.py        (needs weights, see weights/README.md)
"""
import os, sys, tempfile, datetime
import numpy as np
import cv2
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from btshift import load_model, load_thresholds, predict_patient, CLASSES, gradcam_slice, overlay, expand_inputs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
W_NAME, T_NAME = "convnext_tiny_deploy_s42.pt", "deployment_thresholds.json"
MODEL_REPO = os.environ.get("MODEL_REPO", "Maciiii221/brain-tumor-mri-shift-convnext-tiny")
NAMES = {"meningioma": "Meningioma", "glioma": "Glioma", "pituitary": "Pituitary tumor"}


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

try:                                    # Hugging Face free tier runs Gradio Spaces on ZeroGPU
    import spaces
    _gpu = spaces.GPU
except ImportError:                     # running locally: no-op
    def _gpu(f):
        return f

BANNER = (
    "**Research demo only. Not a medical device and not for diagnosis or patient care.** "
    "The model was trained on 233 patients from one public dataset (axial T1 contrast-enhanced MRI, three tumor "
    "types: meningioma, glioma, pituitary; there is no 'no tumor' class). In our study it lost accuracy on other "
    "cohorts, and on UCL pituitary tumors it mostly chose the glioma class. A confident answer here does not "
    "promise the same accuracy on your image."
)
DESCRIPTIONS = {
    "meningioma": "Meningiomas arise from the meninges, the membranes around the brain. On contrast-enhanced T1 they "
                  "are often well-defined masses attached to the brain surface that enhance strongly.",
    "glioma": "Gliomas arise from glial cells inside the brain tissue. On contrast-enhanced T1 their borders are "
              "often less sharp and the enhancement is more variable.",
    "pituitary": "Pituitary tumors arise in or next to the pituitary gland, in the sella at the base of the skull, "
                 "behind the nose.",
}
BACKGROUND = "General background about the predicted class, not a finding about this image."
CAM_NOTE = ("The map (Grad-CAM) shows where the model's score for the class given to the first slice is most "
            "sensitive: red = high, blue = low. It is not a tumor outline or a segmentation, and it can highlight "
            "areas that do not matter for the decision.")
INPUT_NOTE = ("Accepted files: PNG, JPG/JPEG/JFIF, BMP, WEBP, TIF, GIF, DICOM (.dcm), NumPy (.npy) and PDF (each page is read "
              "as one image, so use a PDF whose pages are the scan only). Use axial T1 contrast-enhanced slices. Other planes (sagittal, coronal), other sequences or CT are "
              "outside what the model was trained on. 8-bit PNG/JPG exports also lose intensity range compared with "
              "the raw data used in the study.")

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
#title h1 {font-size: 1.9rem; margin-bottom: 0.2rem;}
.res-card {border-radius: 12px; padding: 14px 18px; margin-bottom: 8px; border: 1px solid #cfd8e3;}
.res-ok {background: #e3f4e8; border-color: #9fd3b0;}
.res-warn {background: #fff3d9; border-color: #e8c26b;}
.res-card h2 {margin: 0 0 4px 0; font-size: 1.35rem;}
.res-card p {margin: 2px 0; font-size: 0.95rem;}
"""


def _card(pred, res, alpha, accept_r):
    name = NAMES[pred]
    if THR is None:
        return (f'<div class="res-card"><h2>Prediction: {name}</h2>'
                '<p>Threshold file not found: probabilities only (no reliability check).</p></div>')
    ok = res["accepted"]
    cls = "res-ok" if ok else "res-warn"
    verdict = ("Accepted by the study's reliability rule" if ok
               else "Rejected by the study's reliability rule: send to a human reader")
    cset = ", ".join(NAMES[c] for c in res["conformal_set"]) or "empty set"
    return (f'<div class="res-card {cls}"><h2>Prediction: {name}</h2>'
            f'<p><b>{verdict}.</b></p>'
            f'<p>Uncertainty score U = {res["U"]:.3f} (accept if U &le; {res["accept_threshold"]:.3f}, '
            f'level: {int(float(accept_r) * 100)}% of calibration patients).</p>'
            f'<p>Conformal set (alpha = {alpha}): {cset}.</p>'
            f'<p style="color:#555">The coverage guarantee holds only when new data look like the calibration data; '
            f'it did not transfer to our external cohorts.</p></div>')


def _pdf(path, pred, res, probs, alpha, accept_r, imgs):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    W, H = A4
    c = canvas.Canvas(path, pagesize=A4)
    y = H - 20 * mm
    c.setFont("Helvetica-Bold", 16); c.drawString(20 * mm, y, "Brain tumor MRI: research demo report"); y -= 7 * mm
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, y, "Research use only. Not a medical device. Not for diagnosis or patient care."); y -= 5 * mm
    c.drawString(20 * mm, y, datetime.datetime.now().strftime("Created %Y-%m-%d %H:%M")
                 + "   |   Model: ConvNeXt-Tiny, seed 42 (deployment model of the study)"); y -= 10 * mm
    c.setFont("Helvetica-Bold", 13); c.drawString(20 * mm, y, f"Prediction: {NAMES[pred]}"); y -= 7 * mm
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, y, f"Slices used: {res['n_slices_used']} (skipped: {res['n_slices_skipped']})"); y -= 6 * mm
    for k in CLASSES:
        c.drawString(24 * mm, y, f"{NAMES[k]}: {probs[k] * 100:.2f} %"); y -= 5.5 * mm
    y -= 2 * mm
    if THR is not None:
        verdict = "accepted" if res["accepted"] else "REJECTED (send to a human reader)"
        c.drawString(20 * mm, y, f"Reliability rule ({int(float(accept_r) * 100)}% level): {verdict}; "
                     f"U = {res['U']:.3f}, threshold {res['accept_threshold']:.3f}"); y -= 5.5 * mm
        c.drawString(20 * mm, y, f"Conformal set (alpha = {alpha}): "
                     + ", ".join(NAMES[s] for s in res["conformal_set"])); y -= 8 * mm
    x = 20 * mm
    for title, im in imgs:
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
        cv2.imwrite(tmp, im[:, :, ::-1] if im.ndim == 3 else im)
        c.drawImage(ImageReader(tmp), x, y - 52 * mm, 52 * mm, 52 * mm)
        c.setFont("Helvetica", 8); c.drawString(x, y - 56 * mm, title)
        x += 57 * mm
        os.remove(tmp)
    y -= 66 * mm
    c.setFont("Helvetica", 8.5)
    def para(text, y, width=95):
        import textwrap
        for line in textwrap.wrap(text, width * 1):
            c.drawString(20 * mm, y, line); y -= 4.2 * mm
        return y - 2 * mm
    y = para(BACKGROUND + " " + DESCRIPTIONS[pred], y)
    y = para(CAM_NOTE, y)
    y = para("In the study the model lost accuracy on other cohorts (patient accuracy 0.666 on BraTS-MEN meningioma, "
             "0.837 on Gazi glioma, 0.109 on UCL pituitary tumors for the 15 ConvNeXt-Tiny runs). A confident answer "
             "does not promise the same accuracy on this image.", y)
    c.showPage(); c.save()


@_gpu
def run(files, accept_r, alpha):
    empty = (None, None, None, None, None, None, None, None, None, None)
    if not files:
        return ("<div class='res-card res-warn'><h2>Upload at least one slice.</h2></div>",) + empty[1:]
    paths = [f if isinstance(f, str) else getattr(f, "name", f) for f in files]
    try:
        paths, labels = expand_inputs(paths)      # images, DICOM, NumPy, PDF pages -> slices
        res = predict_patient(MODEL, paths, THR, accept_r=accept_r, alpha=alpha)
    except Exception as e:                       # show a plain message instead of a stack trace
        return (f"<div class='res-card res-warn'><h2>Could not read the image(s)</h2><p>{e}</p></div>",) + empty[1:]
    probs = {c: float(p) for c, p in zip(CLASSES, res["patient_probabilities"])}
    pred = res["predicted_class"]
    table = [[NAMES[c], round(probs[c] * 100, 2)] for c in CLASSES]
    card = _card(pred, res, alpha, accept_r)
    notes = []
    if res["n_slices_used"] == 1:
        notes.append("Only one slice: the study averages many slices of a patient into one decision.")
    notes.append(f"**About {NAMES[pred].lower()}.** {DESCRIPTIONS[pred]} *({BACKGROUND})*")
    orig = heat = over = None
    f_orig = f_heat = f_over = f_pdf = None
    try:
        cg = next((r for r in (gradcam_slice(MODEL, a) for a in paths) if r is not None), None)
        if cg is not None:
            cls_i, _, cam, g0 = cg
            orig = np.repeat((np.clip((g0 + 3) / 9, 0, 1) * 255).astype(np.uint8)[:, :, None], 3, 2)
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].copy()
            heat[cam <= 0.0] = 0
            over = overlay(g0, cam)
            notes.append(f"Grad-CAM for the first usable slice, class **{NAMES[CLASSES[cls_i]]}**. " + CAM_NOTE)
    except Exception as e:
        notes.append(f"*Grad-CAM could not be computed: {e}*")
    d = tempfile.mkdtemp()
    if orig is not None:
        f_orig, f_heat, f_over = (os.path.join(d, n) for n in ("original.png", "cam_heatmap.png", "cam_overlay.png"))
        cv2.imwrite(f_orig, orig[:, :, ::-1]); cv2.imwrite(f_heat, heat[:, :, ::-1]); cv2.imwrite(f_over, over[:, :, ::-1])
    try:
        f_pdf = os.path.join(d, "report.pdf")
        imgs = [] if orig is None else [("Model input", orig), ("Grad-CAM map", heat), ("Overlay", over)]
        _pdf(f_pdf, pred, res, probs, alpha, accept_r, imgs)
    except Exception as e:
        f_pdf = None
        notes.append(f"*PDF report could not be created: {e}*")
    return card, table, orig, heat, over, f_orig, f_heat, f_over, f_pdf, "\n\n".join(notes)


with gr.Blocks(title="Brain tumor MRI: dataset-shift research demo") as demo:
    gr.HTML(f"<style>{CSS}</style>")   # inline style works in every Gradio version
    gr.Markdown("# Brain tumor MRI classification under dataset shift: research demo", elem_id="title")
    gr.Markdown(BANNER)
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### MRI input")
            files = gr.File(label="Slice(s) of ONE patient (image, DICOM, .npy or PDF)", file_count="multiple",
                            type="filepath")
            accept_r = gr.Dropdown(["0.7", "0.8", "0.9", "0.95"], value="0.8", label="Calibration acceptance level")
            alpha = gr.Dropdown(["0.1", "0.05"], value="0.1", label="Conformal alpha")
            btn = gr.Button("Analyze MRI", variant="primary")
            gr.Markdown(INPUT_NOTE)
        with gr.Column(scale=1):
            gr.Markdown("### Results")
            card = gr.HTML()
            gr.Markdown("### Class probabilities (patient level)")
            tbl = gr.Dataframe(headers=["Class", "Probability (%)"], datatype=["str", "number"],
                               interactive=False)
            rep = gr.File(label="PDF report", interactive=False)
    gr.Markdown("### Explainability (first slice)")
    with gr.Row():
        im_o = gr.Image(label="Model input (after brain crop and brightness scaling)", interactive=False)
        im_h = gr.Image(label="Grad-CAM map", interactive=False)
        im_v = gr.Image(label="Grad-CAM overlay", interactive=False)
    with gr.Row():
        d_o = gr.File(label="Model input PNG", interactive=False)
        d_h = gr.File(label="Grad-CAM PNG", interactive=False)
        d_v = gr.File(label="Overlay PNG", interactive=False)
    txt = gr.Markdown()
    btn.click(run, [files, accept_r, alpha], [card, tbl, im_o, im_h, im_v, d_o, d_h, d_v, rep, txt])
    gr.Markdown("Code, data sources and the preregistration: see the GitHub repository and the OSF record "
                "(https://doi.org/10.17605/OSF.IO/WSJBA).")

if __name__ == "__main__":
    demo.launch()
