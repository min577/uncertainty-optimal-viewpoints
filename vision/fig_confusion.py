"""Classification-performance figure — two confusion matrices that add substance:
  (a) VLM crown-visibility trigger (visible vs occluded) at its operating threshold.
  (b) Etiolation screening: threshold the MEASURED petiole length -> normal/etiolated,
      confusion vs the human etiolation label (descriptive; no treatment).

Run:  .venv/Scripts/python.exe -m vision.fig_confusion
Reads _vlm_validation.csv + _results.csv (etiolated flag on scored plants).
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

from vision import figstyle

ABL = Path("data/ablation")


def _cm(a_true, a_pred):
    """2x2 counts [[TN,FP],[FN,TP]] with class 1 = positive."""
    t = np.asarray(a_true, int); p = np.asarray(a_pred, int)
    return np.array([[int(((t == 0) & (p == 0)).sum()), int(((t == 0) & (p == 1)).sum())],
                     [int(((t == 1) & (p == 0)).sum()), int(((t == 1) & (p == 1)).sum())]])


def _metrics(cm):
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1


def _vlm():
    rows = list(csv.DictReader(open(ABL / "_vlm_validation.csv", encoding="utf-8")))
    thr = json.loads((ABL / "_vlm_sensitivity.json").read_text(encoding="utf-8")).get("operating_thresh", 6.0)
    true = [int(r["human_visible"]) for r in rows]
    pred = [1 if float(r["vlm_score"]) >= thr else 0 for r in rows]
    return _cm(true, pred), thr, len(rows)


def _etiolation():
    scored = {g.parent.name for g in ABL.glob("plant*/gt.json")
              if "etiolated" in json.loads(g.read_text(encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(ABL / "_results.csv", encoding="utf-8"))
            if r["plant"] in scored and r["L_full_mm"]]
    L = np.array([float(r["L_full_mm"]) for r in rows])
    y = np.array([1 if r["etiolated"] == "True" else 0 for r in rows])
    # Youden-optimal threshold on measured length
    ths = np.unique(L)
    best_t, best_j = ths[0], -1
    for t in ths:
        p = (L >= t).astype(int)
        acc, prec, rec, f1 = _metrics(_cm(y, p))
        tnr = 1 - _cm(y, p)[0, 1] / max(1, (y == 0).sum())
        j = rec + tnr - 1
        if j > best_j:
            best_j, best_t = j, t
    pred = (L >= best_t).astype(int)
    return _cm(y, pred), best_t, len(rows)


def _draw(ax, cm, labels, title, note):
    acc, prec, rec, f1 = _metrics(cm)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=17,
                    color="white" if cm[i, j] > cm.max() * 0.55 else "#1a1a1a", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels([f"pred\n{labels[0]}", f"pred\n{labels[1]}"], fontsize=10.5)
    ax.set_yticklabels([f"true {labels[0]}", f"true {labels[1]}"], fontsize=10.5, rotation=90, va="center")
    ax.set_title(title, fontsize=12.5, pad=8)
    ax.text(0.5, -0.30, note, transform=ax.transAxes, ha="center", va="top", fontsize=10.5,
            color=figstyle.GREY)
    ax.text(0.5, -0.44, f"acc {acc:.2f} · prec {prec:.2f} · rec {rec:.2f} · F1 {f1:.2f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=figstyle.NAVY)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=13)
    cmV, thrV, nV = _vlm()
    cmE, thrE, nE = _etiolation()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.6))
    _draw(a, cmV, ["occluded", "visible"], "(a) VLM crown-visibility trigger",
          f"threshold = {thrV:.0f}/10  (n = {nV} views, vs human)")
    _draw(b, cmE, ["normal", "etiolated"], "(b) Etiolation screening (measured length)",
          f"threshold = {thrE:.0f} mm  (n = {nE} petioles, vs label)")
    fig.subplots_adjust(bottom=0.26, wspace=0.45, top=0.9)
    fig.savefig(str(ABL / "fig_confusion.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "fig_confusion.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_confusion.png/.pdf  | VLM {cmV.tolist()} thr{thrV} | etio {cmE.tolist()} thr{thrE:.0f}")


if __name__ == "__main__":
    build()
