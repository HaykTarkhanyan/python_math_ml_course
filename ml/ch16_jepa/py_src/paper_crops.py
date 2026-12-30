"""Cuts the figures that L40 and L51 borrow out of the papers' PDFs (page, box as fractions of the page) into fig/borrowed/papers/.

The PDFs are not in the repo: pass the folder that holds them (arXiv 2603.19312 lewm.pdf, 2610.06805 hjepa_ami.pdf,
2604.03208 hier_latent_wm.pdf, 2506.09985 vjepa2.pdf; the page numbers are those of the versions of 30 December 2026).
Run (about 10 s):  ./ma/.venv/Scripts/python.exe ml/ch16_jepa/py_src/paper_crops.py FOLDER
"""
import sys
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parents[1] / "fig" / "borrowed" / "papers"
CROPS = {                                       # name: (pdf, page, x0, y0, x1, y1)
    "lewm_worlds": ("lewm", 6, .205, .090, .795, .202),
    "lewm_rollout": ("lewm", 8, .205, .088, .805, .238),
    "lewm_surprise": ("lewm", 9, .185, .088, .815, .226),
    "hjepa_levels": ("hjepa_ami", 1, .170, .545, .5655, .762),
    "hjepa_views": ("hjepa_ami", 5, .5475, .098, .835, .275),
    "hwm_robot": ("hier_latent_wm", 5, .165, .082, .835, .238),
    "vjepa2_pick": ("vjepa2", 14, .105, .072, .895, .306),
    "vjepa2_energy": ("vjepa2", 13, .545, .190, .895, .450),
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (pdf, page, x0, y0, x1, y1) in CROPS.items():
        p = pymupdf.open(Path(sys.argv[1]) / f"{pdf}.pdf")[page - 1]
        w, h = p.rect.width, p.rect.height
        p.get_pixmap(dpi=300, clip=pymupdf.Rect(x0 * w, y0 * h, x1 * w, y1 * h)).save(OUT / f"{name}.png")
    print(f"{len(CROPS)} crops in {OUT}")
