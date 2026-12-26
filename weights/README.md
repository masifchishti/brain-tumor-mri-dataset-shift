# Weights and thresholds

The demo needs two files from the study's own deployment run (ConvNeXt-Tiny, seed 42, 163/35/35 patient split):

| File | Put it at | Where it comes from |
|---|---|---|
| `convnext_tiny_deploy_s42.pt` | `weights/` | the `best.pt` of run `convnext_tiny_deploy_s42` (SHA-256 is listed in `run_inventory.csv` of the lock step) |
| `deployment_thresholds.json` | `thresholds/` (already included) | written by `scripts/lock.py` (temperature, w, rejection and conformal thresholds) |

They are published in the Zenodo record and the Hugging Face model repo. The weights file is about 111 MB, above GitHub's 100 MB limit, so it is not stored in this GitHub repository. The lock manifest hash in the main README lets you check that you hold the frozen files.
