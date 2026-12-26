# Brain Tumor MRI Classification Under Dataset Shift

Code, figures, result tables and a demo for the paper
**"Brain Tumor MRI Classification Under Dataset Shift: Patient-Level Reliability and Selective Prediction"**
(M Asif Chishti, Department of Computer Science, UET Lahore; ORCID [0009-0001-8043-4858](https://orcid.org/0009-0001-8043-4858)).

> **Research use only.** This is not a medical device and must not be used for diagnosis or patient care.

## What the study did
- Trained a three-class tumor-type model (meningioma, glioma, pituitary) on single T1 contrast-enhanced slices of the Figshare dataset (233 patients, 3,064 slices) and combined slices into **one decision per patient** (mean probability).
- Scored three external one-class cohorts once, never pooled: BraTS-MEN (944 patients), Gazi (50 glioma + 12 tumor-free), UCL pituitary (133).
- Measured the accuracy drop, calibration, rejection of uncertain patients, split-conformal sets, Grad-CAM tests and an image-level versus patient-level leakage check.
- The protocol is registered on OSF: <https://doi.org/10.17605/OSF.IO/WSJBA>. A lock manifest (SHA-256 `8e85d7750a1b87fc77041b3a11f1d226cb47ecf9b2b1028c58e06a371c2595f0`) froze weights, thresholds and scripts before external scoring.

| Cohort (ConvNeXt-Tiny, 15 runs) | Internal patient accuracy | External patient accuracy | Drop |
|---|---|---|---|
| BraTS-MEN (meningioma) | 0.943 | 0.666 | 0.277 |
| Gazi (glioma) | 0.963 | 0.837 | 0.125 |
| UCL (pituitary) | 0.973 | 0.109 | 0.864 |

These numbers describe the trained models in this study. They are not a promise of performance on other data.

## Repository layout
| Folder | Content |
|---|---|
| `src/btshift/` | Preprocessing, model loading and patient-level prediction (same preprocessing as the study code, checked to give identical arrays) |
| `app/app.py` | Gradio demo: upload slice(s) of one patient (image, DICOM, NumPy or PDF), get probabilities, the reliability decision, the conformal set, a Grad-CAM map and a PDF report |
| `notebooks/` | The study notebooks in order (code only, outputs removed): data preparation, training, lock, external scoring, analysis, figures |
| `scripts/` | The original study scripts (training, lock, external scoring, analysis, figures). They read data from Kaggle paths; set `SHARED_ROOT` to your copy of the prepared data |
| `figures/` | Paper figures (`fig1`-`fig6`) and supplementary figures (`figS1`-`figS4`) |
| `tables/` | Result tables as CSV (accuracy drops, calibration, rejection, conformal, size analysis, leakage, exploratory checks) |
| `thresholds/` | `deployment_thresholds.json`, the frozen temperature, rejection and conformal thresholds |
| `weights/`, `docs/` | Where to put the weights; model card |

## Figures
![Study pipeline](figures/fig1_pipeline.png)
![Accuracy drop on external cohorts](figures/fig2_main_result.png)
![Calibration](figures/fig3_calibration.png)
![Rejection and conformal sets](figures/fig4_selective_and_conformal.png)
![Explanation tests](figures/fig5_explanations.png)
![Image-level versus patient-level split](figures/fig6_leakage.png)

### Supplementary figures
![S1 Preprocessing layers](figures/figS1_preprocessing_layers.png)
![S2 Robustness](figures/figS2_robustness.png)
![S3 Example slices](figures/figS3_example_slices.png)
![S4 Grad-CAM examples](figures/figS4_gradcam_examples.png)

Result tables are in `tables/`.

### Demo examples
Output of the demo for one Figshare calibration patient of each class (all slices of the patient uploaded together). The patient probabilities match the study notebook to two decimals. For the pituitary patient the reliability rule rejects the case because the model is torn between glioma and pituitary. Research use only; these are three examples, not a measure of accuracy.

![Demo: meningioma patient](figures/demo_example_meningioma.png)
![Demo: glioma patient](figures/demo_example_glioma.png)
![Demo: pituitary patient](figures/demo_example_pituitary.png)

Images come from the public Figshare brain tumor dataset (Cheng et al., 2015, CC BY 4.0).

## Run the demo
Online (Hugging Face Space, research use only): https://huggingface.co/spaces/Maciiii221/brain-tumor-mri-shift-demo . Model files: https://huggingface.co/Maciiii221/brain-tumor-mri-shift-convnext-tiny .
The demo output was checked against the study notebook on three calibration patients (one per class): the patient probabilities agree to the second decimal of a percent.

Run it yourself:
```bash
git clone https://github.com/Maciiii221/brain-tumor-mri-dataset-shift.git
cd brain-tumor-mri-dataset-shift
pip install -r requirements.txt
# thresholds/deployment_thresholds.json is already here.
# Download convnext_tiny_deploy_s42.pt from the Zenodo record into weights/ (see weights/README.md)
python app/app.py          # opens http://127.0.0.1:7860
```
Smoke test (no trained weights needed): `PYTHONPATH=src pytest tests`.

Use from Python:
```python
from btshift import load_model, load_thresholds, predict_patient
model = load_model("weights/convnext_tiny_deploy_s42.pt")
thr = load_thresholds("thresholds/deployment_thresholds.json")
print(predict_patient(model, ["slice1.png", "slice2.png"], thr))   # slices of ONE patient
```
Inputs should be axial T1 contrast-enhanced slices. 8-bit PNG/JPG exports lose intensity range compared with the raw data used in the study, so results on such exports can differ.

## Data
No dataset files are redistributed here; the figures show a few example slices from the public datasets. Get each dataset from its source and follow its terms:
Figshare brain tumor dataset (Cheng et al., 2015, doi:10.1371/journal.pone.0140381), Gazi Brains 2020 (Sagiroglu et al., 2025, doi:10.7717/peerj-cs.2920), BraTS-MEN (LaBella et al., 2024, doi:10.1038/s41597-024-03350-9) and UCL pituitary (Pandit et al., 2025, doi:10.1038/s41597-024-04218-8).

## Cite
See `CITATION.cff`. Archived release: Zenodo DOI 10.5281/zenodo.25656648.

## License
Code: MIT. Figures and tables: CC BY 4.0. Datasets keep their own licenses.
