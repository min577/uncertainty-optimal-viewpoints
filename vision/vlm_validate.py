"""Validate the VLM crown-visibility TRIGGER against human occlusion labels.

The active-viewpoint trigger fires when the VLM crown-visibility score is below a
threshold (crown under-observed). To defend this in the paper we must show the VLM
agrees with a human judgment of occlusion, not an arbitrary number. This tool:

  label : sample frames from data/ablation/plant*/images, show each (shadow-lifted,
          = exactly what the VLM sees), and let a human key v=visible / o=occluded.
          Saved to data/ablation/_vlm_labels.json (resumable).
  eval  : VLM-score every labelled frame, then compute — at the operating threshold —
          precision/recall/F1/accuracy of OCCLUSION detection, ROC AUC (threshold-free),
          and a threshold-sensitivity table. Writes _vlm_validation.csv + vlm_roc.png.

Run:
  .venv/Scripts/python.exe -m vision.vlm_validate label [--per-plant 6] [--seed 0]
  .venv/Scripts/python.exe -m vision.vlm_validate eval  [--thresh 6]
"""
from __future__ import annotations
import argparse, csv, json, random, sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ABL = Path("data/ablation")
LABELS = ABL / "_vlm_labels.json"
SAMPLE = ABL / "_vlm_sample.json"


def _all_frames():
    frames = []
    for pdir in sorted(ABL.glob("plant*")):
        idir = pdir / "images"
        if idir.is_dir():
            frames.append((pdir.name, sorted(str(p) for p in idir.glob("*.png")) +
                           sorted(str(p) for p in idir.glob("*.jpg"))))
    return frames


def _build_sample(per_plant, seed):
    rng = random.Random(seed)
    sample = []
    for plant, imgs in _all_frames():
        pick = imgs if len(imgs) <= per_plant else rng.sample(imgs, per_plant)
        sample.extend(sorted(pick))
    SAMPLE.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    return sample


def cmd_label(args):
    import cv2
    import vlm_observe as vo
    sample = (json.loads(SAMPLE.read_text(encoding="utf-8")) if SAMPLE.exists()
              else _build_sample(args.per_plant, args.seed))
    labels = json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}
    todo = [p for p in sample if p not in labels]
    print(f"{len(sample)} sampled | {len(labels)} labelled | {len(todo)} remaining")
    print("keys:  v=밑동 보임(visible)   o=가림(occluded)   u=skip   b=back   q=save&quit")
    i = 0
    order = list(todo)
    while 0 <= i < len(order):
        p = order[i]
        img = cv2.imread(p)
        if img is None:
            i += 1; continue
        disp = vo.shadow_lift(img)                       # show what the VLM sees
        h, w = disp.shape[:2]
        sc = min(1.0, 1100 / w)
        disp = cv2.resize(disp, None, fx=sc, fy=sc)
        bar = f"[{i+1}/{len(order)}]  {Path(p).parent.parent.name}/{Path(p).name}   v=visible o=occluded u=skip b=back q=quit"
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(disp, bar, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow("vlm-validate", disp)
        cv2.setWindowProperty("vlm-validate", cv2.WND_PROP_TOPMOST, 1)
        k = cv2.waitKey(0) & 0xFF
        ch = chr(k).lower() if 0 <= k < 128 else ""
        if ch == "q":
            break
        elif ch in ("v", "1"):                           # visible / clickable
            labels[p] = 1; i += 1
        elif ch in ("o", "0"):                           # occluded
            labels[p] = 0; i += 1
        elif ch in ("u", " ", "\r", "\n"):               # skip (space/enter too)
            i += 1
        elif ch in ("b", "\x08"):                        # back (backspace too)
            i = max(0, i - 1); labels.pop(order[i], None)
        else:
            continue                                     # unrecognised key → stay on frame
        LABELS.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    cv2.destroyAllWindows()
    v = sum(1 for x in labels.values() if x == 1); o = sum(1 for x in labels.values() if x == 0)
    print(f"saved {LABELS}: {len(labels)} labelled (visible {v}, occluded {o})")


def _auc(scores, ys):
    """AUC for classifying VISIBLE (y=1) by score (higher=more visible), via Mann-Whitney U.
    Handles ties (0.5 credit)."""
    pos = [s for s, y in zip(scores, ys) if y == 1]
    neg = [s for s, y in zip(scores, ys) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((sp > sn) + 0.5 * (sp == sn) for sp in pos for sn in neg)
    return wins / (len(pos) * len(neg))


def cmd_eval(args):
    import cv2
    import vlm_observe as vo
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    items = [(p, y) for p, y in labels.items() if y in (0, 1) and Path(p).exists()]
    if len(items) < 4:
        print("need >=4 labelled frames; run `label` first"); return
    rows = []
    print(f"scoring {len(items)} frames with VLM (shadow-lift on)...")
    for p, y in items:
        img = cv2.imread(p)
        s, _ = vo.score_bgr(img)
        rows.append({"img": p, "human_visible": y, "vlm_score": s})
        print(f"  {Path(p).parent.parent.name}/{Path(p).name}: human={'vis' if y else 'occ'} vlm={s}")
    scores = [r["vlm_score"] for r in rows]
    ys = [r["human_visible"] for r in rows]
    nvis, nocc = sum(ys), len(ys) - sum(ys)
    auc = _auc(scores, ys)

    # occlusion detection = positive class is OCCLUDED (y=0). VLM predicts occluded if score<T.
    def metrics(T):
        tp = sum(1 for s, y in zip(scores, ys) if s < T and y == 0)   # correctly flagged occluded
        fp = sum(1 for s, y in zip(scores, ys) if s < T and y == 1)   # flagged but visible
        fn = sum(1 for s, y in zip(scores, ys) if s >= T and y == 0)  # missed occlusion
        tn = sum(1 for s, y in zip(scores, ys) if s >= T and y == 1)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec and prec == prec and rec == rec else float("nan")
        acc = (tp + tn) / len(ys)
        return tp, fp, fn, tn, prec, rec, f1, acc

    print(f"\n=== VLM occlusion-trigger validation (n={len(ys)}: {nvis} visible, {nocc} occluded) ===")
    print(f"ROC AUC (threshold-free, visible vs occluded) : {auc:.3f}")
    T0 = args.thresh
    tp, fp, fn, tn, prec, rec, f1, acc = metrics(T0)
    print(f"\nOperating threshold score < {T0:g} → 'occluded':")
    print(f"  confusion: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"  precision={prec:.2f}  recall={rec:.2f}  F1={f1:.2f}  accuracy={acc:.2f}")
    print(f"\nThreshold sensitivity:")
    print(f"  {'T':>4} {'prec':>6} {'recall':>7} {'F1':>6} {'acc':>6}")
    sens = []
    for T in (4, 5, 6, 7, 8):
        _t, _f, _n, _tn, pr, rc, f_, ac = metrics(T)
        print(f"  {T:>4} {pr:6.2f} {rc:7.2f} {f_:6.2f} {ac:6.2f}")
        sens.append({"thresh": T, "precision": round(pr, 3), "recall": round(rc, 3),
                     "f1": round(f_, 3), "accuracy": round(ac, 3)})

    with open(ABL / "_vlm_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["img", "human_visible", "vlm_score"]); w.writeheader()
        w.writerows(rows)
    (ABL / "_vlm_sensitivity.json").write_text(
        json.dumps({"auc": auc, "n": len(ys), "n_visible": nvis, "n_occluded": nocc,
                    "operating_thresh": T0, "sensitivity": sens}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    _figure(scores, ys, auc, T0)
    print(f"\nwrote _vlm_validation.csv, _vlm_sensitivity.json, vlm_roc.png")


def _figure(scores, ys, auc, T0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from vision import figstyle
        figstyle.apply(base=15)
        s = np.array(scores); y = np.array(ys)
        fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.6))
        # (a) score distribution by human label (jittered strip)
        rng = np.random.default_rng(0)
        for val, c, lab in [(1, figstyle.NORMAL, "Visible"), (0, figstyle.OCHRE, "Occluded")]:
            m = y == val
            ax[0].scatter(rng.uniform(val - 0.12, val + 0.12, m.sum()), s[m], s=48,
                          facecolor=c, edgecolor="white", linewidth=0.6, label=lab, zorder=3)
        ax[0].axhline(T0, color=figstyle.BRICK, ls=(0, (5, 3)), lw=1.5, label=f"threshold {T0:g}")
        ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["Occluded", "Visible"])
        ax[0].set_ylabel("VLM crown-visibility score"); ax[0].set_xlim(-0.5, 1.5)
        ax[0].set_title("(a) Score by human label"); figstyle.legend(ax[0], loc="lower right")
        # (b) ROC
        thr = np.linspace(s.min() - 0.5, s.max() + 0.5, 100)
        tpr = [((s >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in thr]
        fpr = [((s >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in thr]
        ax[1].plot([0, 1], [0, 1], ls=(0, (4, 3)), color="#9a9a9a", lw=1.2)
        ax[1].plot(fpr, tpr, color=figstyle.NAVY, lw=2.4)
        ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate")
        ax[1].set_title(f"(b) ROC  (AUC = {auc:.3f})")
        ax[1].set_xlim(-0.02, 1.02); ax[1].set_ylim(-0.02, 1.02); ax[1].set_aspect("equal")
        fig.tight_layout()
        fig.savefig(str(ABL / "vlm_roc.png")); fig.savefig(str(ABL / "vlm_roc.pdf"))
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("label"); lp.add_argument("--per-plant", type=int, default=6)
    lp.add_argument("--seed", type=int, default=0)
    ep = sub.add_parser("eval"); ep.add_argument("--thresh", type=float, default=6.0)
    a = ap.parse_args()
    if a.cmd == "label":
        cmd_label(a)
    else:
        cmd_eval(a)
