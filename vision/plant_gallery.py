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


def _best_view(clicks: dict, n_frames: int, frames=None) -> int:
    """Frame that shows the plant best: most clicked endpoints, but preferring a LEVEL camera.

    Ranking by click count alone lands on frames whose optical axis is almost vertical (axis_z
    close to 1.0), i.e. looking straight down into the pot, where the petioles are foreshortened.
    Among the frames that still see most of the endpoints, take the one whose optical axis is
    closest to a slight downward tilt (|axis_z| ~ 0.35). A fully horizontal camera goes too
    far the other way: the plant stops filling the frame and foreground leaves block it.
    """
    import numpy as _np
    counts = []
    for i in range(n_frames):
        c = 0
        for pid in clicks:
            for key in ("crown", "junction"):
                arr = clicks[pid].get(key, [])
                if i < len(arr) and arr[i]:
                    c += 1
        counts.append(c)
    if not counts:
        return 0
    keep = max(counts) * 0.7
    cand = [i for i, c in enumerate(counts) if c >= keep] or [int(_np.argmax(counts))]
    if frames:
        cand.sort(key=lambda i: abs(abs(float(_np.array(frames[i]["transform_matrix"])[2][2])) - 0.35))
    return cand[0]


def _plant_info(pdir: Path):
    gt = json.loads((pdir / "gt.json").read_text(encoding="utf-8"))
    clicks = json.loads((pdir / "mv_clicks.json").read_text(encoding="utf-8"))
    tf = json.loads((pdir / "transforms.json").read_text(encoding="utf-8"))
    frames = tf["frames"]
    idx = _best_view(clicks, len(frames), frames)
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
        # Identify the plant only. Petiole counts, length ranges and etiolation scores are
        # tabulated in the supplementary tables; repeating them here duplicated the table.
        ax.set_title(f"Plant {int(num)}",
                     fontsize=10, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#444444"); s.set_linewidth(0.8)
    for ax in axes[n:]:
        ax.axis("off")

    # no in-figure title: the supplementary caption names the cohort
    fig.tight_layout()
    fig.savefig(str(OUT)); fig.savefig(str(OUT.with_suffix(".pdf")))
    plt.close(fig)
    print(f"wrote {OUT} and {OUT.with_suffix('.pdf')}  ({n} plants)")
    for i in infos:
        print(f"  {i['name']}: {i['n']} pet, {i['range'][0]:.0f}-{i['range'][1]:.0f} mm, "
              f"etio {i['etio']}, img {i['img'].name}")


if __name__ == "__main__":
    main()
