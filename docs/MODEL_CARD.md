# Model card: ConvNeXt-Tiny deployment model (seed 42)

**Intended use:** research demonstration of patient-level prediction, rejection and conformal sets under dataset shift. **Not** for diagnosis, triage or any patient-care decision.

**Model:** timm `convnext_tiny`, ImageNet-pretrained, three outputs (0 meningioma, 1 glioma, 2 pituitary). Input: one axial T1 contrast-enhanced slice, brain crop, 224 x 224, median/IQR brightness scaling, grey copied to three channels.

**Training data:** Figshare brain tumor dataset, 163 fit / 35 validation / 35 calibration patients. Temperature scaling is fitted on validation patients; rejection and conformal thresholds on calibration patients.

**Decision:** slice probabilities (temperature scaled) are averaged per patient. Uncertainty score U = 1 - maximum patient probability (the registered weight w came out as 0). A patient is rejected when U exceeds the threshold set for 80% (or 90%) acceptance of calibration patients. Class-conditional split-conformal sets use alpha 0.10 or 0.05.

**Known limits (from the study):** accuracy fell on external cohorts (see README); on UCL pituitary tumors the model mostly chose the glioma class; coverage guarantees do not transfer under dataset shift; each external cohort contains one tumor class, so the results say nothing about mixed populations; a single deployment seed was used, and run-to-run spread on external data was large; pointing-game scores for Grad-CAM maps were low on the external cohorts (0.359, 0.250, 0.053), so maps should not be read as proof that the model looks at the tumor.

**Not covered:** other sequences, other planes, 3D input, children, post-treatment images, other scanners not represented in the four datasets.
