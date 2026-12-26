"""Turn uploaded files of many types into 2-D slices for the model.
Images (PNG, JPG/JPEG/JFIF/JPE, BMP, WEBP, TIF/TIFF, GIF), NumPy (.npy), DICOM (.dcm) and PDF (each page is read as an image).
The study preprocessing (btshift.preprocess) is applied afterwards and is not changed here."""
import os
import numpy as np
from PIL import Image, ImageSequence

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".jfif", ".jpe", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
MAX_FRAMES = 64          # frames / pages taken from one file
NOT_SUPPORTED = {".nii", ".gz", ".mha", ".mhd", ".nrrd", ".mp4", ".avi", ".zip"}


def _frames_pil(path):
    im = Image.open(path)
    out = []
    for fr in ImageSequence.Iterator(im):
        out.append(np.asarray(fr.copy()))
        if len(out) >= MAX_FRAMES:
            break
    return out


def _dicom(path):
    import pydicom
    ds = pydicom.dcmread(path)
    a = ds.pixel_array.astype(np.float32)
    a = a * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)
    if a.ndim == 3 and a.shape[-1] not in (3, 4):      # multi-frame DICOM: one slice per frame
        return [f for f in a[:MAX_FRAMES]]
    return [a]


def _pdf(path):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    out = []
    for i in range(min(len(pdf), MAX_FRAMES)):
        out.append(np.asarray(pdf[i].render(scale=2.0).to_pil().convert("RGB")))
    return out


def read_slices(path):
    """One uploaded file -> list of 2-D/3-channel arrays (one per slice, page or frame)."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".npy":
        a = np.load(path)
        return [x for x in a] if a.ndim == 3 and a.shape[-1] not in (3, 4) else [a]
    if ext in (".dcm", ".dicom", ".ima"):
        return _dicom(path)
    if ext == ".pdf":
        return _pdf(path)
    if ext in NOT_SUPPORTED:
        raise ValueError(f"{ext} files are not supported. Export axial slices as PNG, JPG, DICOM or TIF.")
    try:                                   # any other name (or none): let Pillow look at the content
        return _frames_pil(path)
    except Exception:
        try:                               # DICOM files often have no extension
            return _dicom(path)
        except Exception:
            raise ValueError(f"Could not read '{os.path.basename(str(path))}' as an image, DICOM, NumPy or PDF file.")


def expand_inputs(paths):
    """List of uploaded files -> (list of slice arrays, list of labels like 'file.pdf p2')."""
    arrs, labels = [], []
    for p in paths:
        sl = read_slices(p)
        name = os.path.basename(str(p))
        for i, a in enumerate(sl):
            arrs.append(a)
            labels.append(name if len(sl) == 1 else f"{name} #{i + 1}")
    return arrs, labels
