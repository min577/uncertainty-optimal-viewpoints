"""Etiolation SCREENING figure (richer than a lone 2x2): three panels —
  (a) measured-length distribution, normal vs etiolated, with the decision threshold,
  (b) confusion matrix at that threshold (vs human label),
  (c) F1 / accuracy across candidate thresholds (why this threshold).
Descriptive screening on measured length; no light/density treatment (that is future work).

Run:  .venv/Scripts/python.exe -m vision.fig_screening
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

from vision import figstyle

ABL = Path("data/ablation")


def _cm(y, p):
    y = np.asarray(y, int); p = np.asarray(p, int)
    return np.array([[int(((y == 0) & (p == 0)).sum()), int(((y == 0) & (p == 1)).sum())],
                     [int(((y == 1) & (p == 0)).sum()), int(((y == 1) & (p == 1)).sum())]])


def _mx(cm):
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1


def _load():
    """Prefer the combined lab+greenhouse table if present; else lab-only. Lab rows are kept
    only if the plant was scored for etiolation (gt.json); greenhouse rows are all scored."""
    combined = ABL / "_results_combined.csv"
    scored = {g.parent.name for g in ABL.glob("plant*/gt.json")
              if "etiolated" in json.loads(g.read_text(encoding="utf-8"))}
    src = combined if combined.exists() else (ABL / "_results.csv")
    rows = []
    for r in csv.DictReader(open(src, encoding="utf-8")):
        if not r["L_full_mm"]:
            continue
        site = r.get("site", "lab")
        if site == "lab" and r["plant"] not in scored:
            continue
        rows.append(r)
    L = np.array([float(r["L_full_mm"]) for r in rows])
    y = np.array([1 if r["etiolated"] == "True" else 0 for r in rows])
    return L, y


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figstyle.apply(base=17)
    L, y = _load()
    NORMAL, ETIO, NAVY = figstyle.NORMAL, figstyle.ETIO, figstyle.NAVY
    ths = np.linspace(L.min() + 2, L.max() - 2, 120)
    f1s = np.array([_mx(_cm(y, (L >= t).astype(int)))[3] for t in ths])
    accs = np.array([_mx(_cm(y, (L >= t).astype(int)))[0] for t in ths])
    t_best = float(ths[int(np.argmax(f1s))])
    cm = _cm(y, (L >= t_best).astype(int)); acc, prec, rec, f1 = _mx(cm)

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16.5, 5.4),
                                        gridspec_kw={"width_ratios": [1.2, 0.85, 1.05]})

    # (a) distribution + threshold
    bins = np.linspace(L.min(), L.max(), 16)
    axA.hist(L[y == 0], bins=bins, color=NORMAL, alpha=0.72, label=f"Normal (n={int((y==0).sum())})", edgecolor="white")
    axA.hist(L[y == 1], bins=bins, color=ETIO, alpha=0.72, label=f"Etiolated (n={int((y==1).sum())})", edgecolor="white")
    axA.set_ylim(top=axA.get_ylim()[1] * 1.16)                     # headroom so legend clears the bars
    axA.axvline(t_best, color="#222", ls="--", lw=1.8)
    axA.text(t_best + 3, axA.get_ylim()[1] * 0.72, f"threshold\n{t_best:.0f} mm", fontsize=13, va="top", fontweight="bold")
    axA.set_xlabel("Measured petiole length (mm)"); axA.set_ylabel("Petioles")
    axA.set_title("Length distribution by class", fontweight="bold")
    figstyle.legend(axA, loc="upper left", fontsize=13); figstyle.panel_tag(axA, "a", x=-0.16, size=18)

    # (b) confusion matrix
    axB.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            axB.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=24,
                     color="white" if cm[i, j] > cm.max() * 0.55 else "#1a1a1a", fontweight="bold")
    axB.set_xticks([0, 1]); axB.set_yticks([0, 1])
    axB.set_xticklabels(["pred\nnormal", "pred\netiol."], fontsize=13)
    axB.set_yticklabels(["normal", "etiol."], fontsize=13, rotation=90, va="center")
    axB.set_title("Confusion at threshold", fontweight="bold")
    axB.text(0.5, -0.30, f"acc {acc:.2f} · prec {prec:.2f} · rec {rec:.2f} · F1 {f1:.2f}",
             transform=axB.transAxes, ha="center", va="top", fontsize=13.5, color=NAVY, fontweight="bold")
    for sp in axB.spines.values():
        sp.set_visible(False)
    axB.tick_params(length=0); figstyle.panel_tag(axB, "b", x=-0.05, y=1.12, size=18)

    # (c) F1 / accuracy vs threshold
    axC.plot(ths, f1s, color=NAVY, lw=2.6, label="F1")
    axC.plot(ths, accs, color=figstyle.OCHRE, lw=2.6, ls=(0, (4, 2)), label="accuracy")
    axC.axvline(t_best, color="#222", ls="--", lw=1.6)
    axC.scatter([t_best], [f1s.max()], s=90, color=NAVY, edgecolor="white", lw=1, zorder=5)
    axC.set_xlabel("Length threshold (mm)"); axC.set_ylabel("Score"); axC.set_ylim(0, 1.03)
    axC.set_title("Threshold selection", fontweight="bold")
    figstyle.legend(axC, loc="lower center", fontsize=13.5); figstyle.panel_tag(axC, "c", x=-0.15, size=18)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(str(ABL / "fig_screening.png"), bbox_inches="tight", dpi=200)
    fig.savefig(str(ABL / "fig_screening.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_screening.png/.pdf | thr {t_best:.0f}mm | cm {cm.tolist()} | F1 {f1:.2f}")


if __name__ == "__main__":
    build()
