"""Supplementary plant-gallery figure: one representative view per captured plant,
with caption (plant id, #petioles, GT length range, etiolated flag).

For each data/ablation/plantNN/, picks the frame in which the MOST endpoints were
clicked (best-framed view), maps it to its image via transforms.json, and tiles all
plants into a labelled grid. Serif / despined academic style; PNG + PDF.

Run:  .venv/Scripts/python.exe -m vision.plant_gallery
"""
from __future__ import annotations
import json, sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ABL = Path("data/ablation")
OUT = ABL / "plant_gallery.png"


def _best_view(clicks: dict, n_frames: int) -> int:
    """Frame index with the most non-null clicked endpoints across all petioles."""
    best_i, best_c = 0, -1
    for i in range(n_frames):
        c = 0
        for pid in clicks:
            for key in ("crown", "junction"):
                arr = clicks[pid].get(key, [])
                if i < len(arr) and arr[i]:
                    c += 1
        if c > best_c:
            best_i, best_c = i, c
    return best_i


def _plant_info(pdir: Path):
    gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8"))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    tf = json.loads((pdir / "transforms.json").read_text(encoding="utf-8"))
    frames = tf["frames"]
    idx = _best_view(clicks, len(frames))
    fp = frames[idx]["file_path"]
    img_path = pdir / fp
    if not img_path.exists():                     # fallback: match by basename
        img_path = pdir / "images" / Path(fp).name
    gtmm = {k: float(v) for k, v in gt.get("gt_mm", {}).items()}
    lens = sorted(gtmm.values())
    return {
        "name": pdir.name,
        "n": gt.get("n_petioles", len(gtmm)),
        "range": (min(lens), max(lens)) if lens else (0, 0),
        "etio": len(gt.get("etiolated", [])),
        "img": img_path,
    }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    from vision import figstyle
    figstyle.apply(base=15)
    plt.rcParams.update({"savefig.dpi": 300})

    plants = sorted(p for p in ABL.glob("plant*") if p.is_dir())
    infos = [_plant_info(p) for p in plants]
    n = len(infos)
    ncol = 4 if n > 3 else n
    nrow = -(-n // ncol)

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.0, nrow * 2.7))
    axes = np.atleast_1d(axes).ravel()
    for ax, info in zip(axes, infos):
        try:
            im = plt.imread(str(info["img"]))
            ax.imshow(im)
        except Exception as e:
            ax.text(0.5, 0.5, f"[no image]\n{e}", ha="center", va="center", fontsize=7)
        lo, hi = info["range"]
        num = info["name"].replace("plant", "").lstrip("0") or "0"
        tag = f"  ·  {info['etio']} etiolated" if info["etio"] else ""
        ax.set_title(f"Plant {int(num)}  ({info['n']} petioles, {lo:.0f}–{hi:.0f} mm){tag}",
                     fontsize=10, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#444444"); s.set_linewidth(0.8)
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(f"Supplementary: captured strawberry seedlings "
                 f"(N = {n} plants, {sum(i['n'] for i in infos)} petioles)",
                 fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(str(OUT)); fig.savefig(str(OUT.with_suffix(".pdf")))
    plt.close(fig)
    print(f"wrote {OUT} and {OUT.with_suffix('.pdf')}  ({n} plants)")
    for i in infos:
        print(f"  {i['name']}: {i['n']} pet, {i['range'][0]:.0f}-{i['range'][1]:.0f} mm, "
              f"etio {i['etio']}, img {i['img'].name}")


if __name__ == "__main__":
    main()
