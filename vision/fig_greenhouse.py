"""Fig (greenhouse concept / in-situ setup) — two real photos from the greenhouse:
  (a) the greenhouse scene: strawberry rows + the robot rig deployed in-situ;
  (b) the FR5 arm with eye-in-hand RealSense reaching toward a strawberry plant.
Annotated for the "field application" impression the advisor asked for.
Photos read from robot/figureconc/ (EXIF-oriented). Writes Fig_greenhouse (png+pdf).

Run:  .venv/Scripts/python.exe -m vision.fig_greenhouse
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from vision import figstyle

SRC = Path(r"C:\Users\admin\Desktop\robot\figureconc")
ABL = Path("data/ablation")
SCENE = "KakaoTalk_20260727_134849141.jpg"     # greenhouse rows + rig
ARM = "KakaoTalk_20260727_135255359.jpg"       # arm reaching a plant


def _load(name):
    """EXIF-oriented RGB numpy image."""
    im = Image.open(SRC / name)
    im = ImageOps.exif_transpose(im)            # apply camera rotation
    return np.asarray(im.convert("RGB"))


def build():
    figstyle.apply(base=15)
    NAVY = figstyle.NAVY
    scene = _load(SCENE); arm = _load(ARM)
    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(1, 2, wspace=0.06)

    def tag(ax, letter):
        ax.text(0.02, 0.98, f"({letter})", transform=ax.transAxes, fontsize=19, fontweight="bold",
                color="white", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc=NAVY, ec="white", lw=1.4))

    def label(ax, tx, ty, text, px, py, ha="left"):
        ax.annotate(text, xy=(px, py), xytext=(tx, ty), fontsize=13.5, fontweight="bold",
                    color="#111", ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#333", lw=1.1),
                    arrowprops=dict(arrowstyle="-|>", color="#111", lw=2.0,
                                    connectionstyle="arc3,rad=0.15"))

    # (a) greenhouse scene
    axA = fig.add_subplot(gs[0, 0]); axA.imshow(scene); axA.axis("off")
    hA, wA = scene.shape[:2]
    axA.set_title("In-situ greenhouse deployment", fontsize=15, fontweight="bold", pad=6)
    tag(axA, "a")

    # (b) arm reaching a plant
    axB = fig.add_subplot(gs[0, 1]); axB.imshow(arm); axB.axis("off")
    hB, wB = arm.shape[:2]
    axB.set_title("Eye-in-hand multi-view acquisition", fontsize=15, fontweight="bold", pad=6)
    tag(axB, "b")

    fig.savefig(str(ABL / "fig_greenhouse.png"), bbox_inches="tight", dpi=170)
    fig.savefig(str(ABL / "fig_greenhouse.pdf"), bbox_inches="tight"); plt.close(fig)
    print(f"wrote fig_greenhouse.png/.pdf | scene {scene.shape[:2]} arm {arm.shape[:2]}")


if __name__ == "__main__":
    build()
