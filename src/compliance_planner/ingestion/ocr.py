from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import subprocess
import tempfile
import pymupdf

_MULTI_SPACE_RE = re.compile(r" {2,}")


def run_tesseract(png_bytes: bytes, psm: int) -> str:
    """OCR a PNG; returns "" if tesseract is not installed (image-only text is then skipped)."""
    if shutil.which("tesseract") is None:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        tf.write(png_bytes)
        tf.flush()
        out = subprocess.check_output(
            ["tesseract", tf.name, "stdout", "--psm", str(psm)],
            stderr=subprocess.DEVNULL,
        )
    return out.decode("utf-8", errors="ignore").strip()


def extract_patch_ocr_items(
    page: pymupdf.Page,
    words: list[tuple],
) -> tuple[list[tuple[float, float, str]], int]:
    tasks: list[tuple[int, float, float, bytes]] = []
    for img in page.get_image_info(xrefs=True):
        r = pymupdf.Rect(img["bbox"])
        if r.y0 > 95.0 and r.width > 30.0 and r.height > 8.0:
            word_hits = sum(
                1 for w in words if r.contains(((w[0] + w[2]) * 0.5, (w[1] + w[3]) * 0.5))
            )
            if word_hits == 0:
                psm = 6 if r.height > 28.0 else 7
                pix = page.get_pixmap(clip=r, dpi=300)
                tasks.append((psm, r.y0, r.x0, pix.tobytes("png")))

    if not tasks:
        return [], 0

    with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
        outputs = list(pool.map(lambda t: run_tesseract(t[3], psm=t[0]), tasks))

    items: list[tuple[float, float, str]] = []
    patch_count = 0
    for (_, y0, x0, _), ocr_text in zip(tasks, outputs):
        if ocr_text:
            patch_count += 1
            for idx, line in enumerate(ocr_text.splitlines()):
                clean = _MULTI_SPACE_RE.sub(" ", line).strip()
                if clean:
                    items.append((y0 + idx * 0.1, x0, clean))
    return items, patch_count


def extract_low_text_page_ocr(page: pymupdf.Page) -> list[str]:
    has_large_body_image = any(
        im["bbox"][1] > 50.0
        and (im["bbox"][2] - im["bbox"][0]) > 150.0
        and (im["bbox"][3] - im["bbox"][1]) > 80.0
        for im in page.get_image_info(xrefs=True)
    )
    if not has_large_body_image:
        return []
    pix = page.get_pixmap(dpi=220)
    full_ocr = run_tesseract(pix.tobytes("png"), psm=6)
    return [
        _MULTI_SPACE_RE.sub(" ", ln).strip()
        for ln in full_ocr.splitlines()
        if ln.strip()
    ]
