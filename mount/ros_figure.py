"""
Adım 5 görseli: Gazebo + RViz ekran görüntüleri ve ROS 2 düğüm/konu şeması.
Ekran görüntüleri docs/ros2/{gazebo,rviz}.png (launch dosyaları çalışırken alındı).

    .venv/bin/python mount/ros_figure.py   ->  docs/step5_ros2.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NODE, TOPIC, OFF, GZ = "#2b6cb0", "#555555", "#6b4fa0", "#d07a10"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc="white", ec=color, lw=2.2))
    ax.text(x, y + (0.022 if sub else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=color)
    if sub:
        ax.text(x, y - 0.03, sub, ha="center", va="center", fontsize=8, color="#444")


def arrow(ax, p0, p1, label="", color=TOPIC, rad=0.0, lpos=0.5, dy=0.018, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if label:
        x = p0[0] + (p1[0] - p0[0]) * lpos
        y = p0[1] + (p1[1] - p0[1]) * lpos + dy
        ax.text(x, y, label, ha="center", va="bottom", fontsize=8, family="monospace", color=color,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def graph(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # çevrimdışı boru hattı
    box(ax, 0.10, 0.80, 0.17, 0.12, "orbit/ + mount/", "tespit → kimlik →\ntahmin (Python)", OFF)
    box(ax, 0.10, 0.45, 0.17, 0.10, "example_track.json", "hedef + gerçek yol", OFF)
    arrow(ax, (0.10, 0.735), (0.10, 0.505), "", OFF)
    ax.text(0.10, 0.62, "SGP4 + gözlem\ndüzeltmesi", ha="center", fontsize=7.5, color=OFF)
    # ortak düğüm
    box(ax, 0.36, 0.45, 0.18, 0.12, "target_publisher", "100 Hz, zaman damgalı", NODE)
    arrow(ax, (0.19, 0.45), (0.27, 0.45), "", OFF)
    # RViz yolu (üst)
    ax.text(0.73, 0.965, "A) RViz + kendi fizik modelimiz   (track.launch.py)", ha="center", fontsize=9.5, weight="bold", color=NODE)
    box(ax, 0.62, 0.80, 0.17, 0.12, "mount_sim", "dinamik + PID\n100 Hz", NODE)
    box(ax, 0.88, 0.86, 0.20, 0.08, "robot_state_publisher", "", NODE)
    box(ax, 0.88, 0.70, 0.20, 0.08, "RViz2", "", NODE)
    arrow(ax, (0.42, 0.51), (0.555, 0.745), "/mount/target", rad=-0.1, lpos=0.45)
    arrow(ax, (0.705, 0.83), (0.775, 0.855), "/joint_states", lpos=0.5, dy=0.012)
    arrow(ax, (0.88, 0.82), (0.88, 0.74), "/tf", lpos=0.5, dy=-0.03)
    arrow(ax, (0.705, 0.775), (0.775, 0.71), "/mount/boresight", lpos=0.45, dy=-0.05)
    # Gazebo yolu (alt)
    ax.text(0.73, 0.33, "B) Gazebo fiziği + ros2_control   (gazebo.launch.py)", ha="center", fontsize=9.5, weight="bold", color=GZ)
    box(ax, 0.62, 0.17, 0.17, 0.12, "gazebo_tracker", "PID, her ölçümde\n500 Hz", NODE)
    box(ax, 0.89, 0.17, 0.19, 0.15, "Gazebo", "gazebo_ros2_control\njoint_state_broadcaster\neffort_controller", GZ)
    arrow(ax, (0.42, 0.39), (0.555, 0.23), "/mount/target", rad=0.1, lpos=0.45, dy=-0.04)
    arrow(ax, (0.705, 0.20), (0.795, 0.20), "", lpos=0.5)
    ax.text(0.75, 0.255, "/effort_controller/\ncommands (tork)", ha="center", fontsize=8, family="monospace", color=TOPIC)
    arrow(ax, (0.795, 0.13), (0.705, 0.13), "", lpos=0.5)
    ax.text(0.75, 0.085, "/joint_states", ha="center", fontsize=8, family="monospace", color=TOPIC)
    ax.text(0.89, 0.05, "fizik: kütle, eylemsizlik,\nsürtünme, 1 kHz", ha="center", fontsize=7.5, color=GZ)
    # gerçek konum ve hata
    arrow(ax, (0.36, 0.385), (0.36, 0.30), "", ls="--")
    ax.text(0.36, 0.27, "/satellite/true · /satellite/marker\n→ /mount/pointing_error (″)", ha="center", va="top",
            fontsize=7.5, family="monospace", color=TOPIC)
    ax.text(0.5, -0.02, "Kutular = ROS 2 düğümleri, oklar = konular (topic). Aynı hedef yayıncısı iki simülasyonu da besler; "
            "gerçek montürde Gazebo'nun yerine motor sürücüsü (ros2_control donanım eklentisi) takılır.",
            ha="center", fontsize=8, color="#333", wrap=True)


def main():
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.12, wspace=0.04)
    for k, (name, title) in enumerate((("gazebo", "Gazebo: fiziksel montür, ros2_control ile tork kontrolü"),
                                       ("rviz", "RViz: teleskobun baktığı yön (mavi) uyduya (sarı) kilitli"))):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(Image.open(ROOT / f"docs/ros2/{name}.png"))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    graph(fig.add_subplot(gs[1, :]))
    fig.suptitle("Adım 5 — ROS 2: kimliği bulunan uydunun alt-az montürle takibi (ONEWEB-0053)", fontsize=13, y=0.995)
    out = ROOT / "docs/step5_ros2.png"
    fig.savefig(out, dpi=80, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
