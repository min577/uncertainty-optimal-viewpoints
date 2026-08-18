"""Fig 2 — materials & setup. Left: the lab montage (user photos) annotated with (a) petiole
definition, (b) caliper ground truth, (c) robot multi-view rig. Right: in-situ greenhouse
deployment, (d) the system among strawberry rows and (e) the FR5 arm acquiring multi-view images
of a plant. Reads data/image (5).png + robot/figureconc/*.jpg -> paper_assets-ready Fig2_setup.

Run:  .venv/Scripts/python.exe -m vision.fig_setup
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from vision import figstyle

SRC = Path(r"data/image (5).png")
GH = Path(r"C:\Users\admin\Desktop\robot\figureconc")
GH_SCENE = "KakaoTalk_20260727_134849141.jpg"     # greenhouse rows + rig
GH_ARM = "KakaoTalk_20260727_135255359.jpg"       # arm reaching a plant
ABL = Path("data/ablation")


def _gh(name):
    im = ImageOps.exif_transpose(Image.open(GH / name))
    return np.asarray(im.convert("RGB"))


def build():
    figstyle.apply(base=13)
    NAVY = figstyle.NAVY
    lab = plt.imread(str(SRC)); h, w = lab.shape[:2]
    scene = _gh(GH_SCENE); arm = _gh(GH_ARM)

    fig = plt.figure(figsize=(13.2, 7.4))
    # left ~56%: lab montage (its own data coords = image pixels, so the callouts land right)
    axL = fig.add_axes([0.005, 0.0, 0.555, 1.0]); axL.imshow(lab); axL.axis("off")
    axL.set_xlim(0, w); axL.set_ylim(h, 0)

    def tag(fx, fy, t):
        axL.text(fx * w, fy * h, t, fontsize=16, fontweight="bold", color="white", ha="center",
                 va="center", bbox=dict(boxstyle="circle,pad=0.35", fc=NAVY, ec="white", lw=1.2))

    def sub(fx, fy, t):
        axL.text(fx * w, fy * h, t, fontsize=12, fontweight="bold", color=NAVY, ha="left",
                 va="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, lw=1))

    def call(tx, ty, px, py, t, ha="left"):
        axL.annotate(t, xy=(px * w, py * h), xytext=(tx * w, ty * h), fontsize=10.5,
                     fontweight="bold", color="#111", ha=ha, va="center",
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444", lw=0.9),
                     arrowprops=dict(arrowstyle="-|>", color="#111", lw=1.6,
                                     connectionstyle="arc3,rad=0.15"))

    tag(0.045, 0.022, "a"); tag(0.545, 0.022, "b"); tag(0.075, 0.385, "c")
    sub(0.09, 0.022, "Petiole definition"); sub(0.59, 0.022, "Caliper ground truth")
    sub(0.13, 0.385, "Robot multi-view rig")
    call(0.015, 0.60, 0.40, 0.555, "RealSense D435\n(eye-in-hand)")
    call(0.015, 0.475, 0.30, 0.555, "Strawberry\n(specimen)")
    call(0.015, 0.71, 0.31, 0.675, "Scissor-lift stage")
    call(0.82, 0.55, 0.70, 0.585, "FR5 6-DoF\ncobot arm", ha="left")
    call(0.70, 0.86, 0.55, 0.84, "Control laptop", ha="left")

    # right column: greenhouse deployment (d) scene, (e) arm+plant
    def gtag(ax, letter, title):
        ax.text(0.03, 0.97, f"{letter}", transform=ax.transAxes, fontsize=16, fontweight="bold",
                color="white", va="top", ha="left",
                bbox=dict(boxstyle="circle,pad=0.3", fc=NAVY, ec="white", lw=1.2))
        ax.text(0.135, 0.955, title, transform=ax.transAxes, fontsize=12, fontweight="bold",
                color=NAVY, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, lw=1))

    axD = fig.add_axes([0.575, 0.505, 0.42, 0.49]); axD.imshow(scene); axD.axis("off")
    gtag(axD, "d", "In-situ greenhouse")
    axE = fig.add_axes([0.575, 0.005, 0.42, 0.49]); axE.imshow(arm); axE.axis("off")
    gtag(axE, "e", "Multi-view acquisition")

    fig.savefig(str(ABL / "fig_setup.png"), bbox_inches="tight", dpi=180)
    fig.savefig(str(ABL / "fig_setup.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote fig_setup.png/.pdf (lab montage + greenhouse deployment)")


if __name__ == "__main__":
    build()
