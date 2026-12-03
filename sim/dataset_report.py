"""
Üretilen veri setini diskten geri okuyup doğrular ve özetler.

    1. OBB doğrulaması: YOLO .txt etiketleri dosyadan okunup 8-bit görüntü
       üzerine çizilir, yanında 16-bit ham veriden üretilen sınıf maskesi.
       (Etiket formatı yanlışsa kutular izlere oturmaz.)
    2. İstatistik: split başına sınıf sayıları, SNR ve uzunluk dağılımları,
       piksel bazında sınıf dengesizliği.

Kullanım:
    python sim/dataset_report.py --data data/dataset --docs docs
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).parent))
import sky_sim  # noqa: E402
from make_dataset import YOLO_CLASSES, SPLITS  # noqa: E402

COLORS = [sky_sim.CLASS_COLORS[c] for c in YOLO_CLASSES]
TR = [sky_sim.CLASS_TR[c] for c in YOLO_CLASSES]


def read_obb(path: Path, size: int):
    boxes = []
    for line in path.read_text().splitlines():
        vals = line.split()
        if vals:
            boxes.append((int(vals[0]), np.array(vals[1:], float).reshape(4, 2) * size))
    return boxes


def pick_examples(data: Path, split: str, k: int):
    """Her sınıftan en az bir örnek içeren görüntüleri öne al."""
    rows = [json.loads(l) for l in open(data / "summary.jsonl")]
    stems = sorted((data / "labels" / split).glob("*.txt"))
    by_class = {c: [] for c in YOLO_CLASSES}
    for p in stems:
        for line in p.read_text().splitlines():
            by_class[YOLO_CLASSES[int(line.split()[0])]].append(p.stem)
    chosen = []
    for c in ("airplane", "meteor", "satellite_trail", "airplane", "meteor"):
        for s in by_class[c]:
            if s not in chosen:
                chosen.append(s)
                break
    empty = [p.stem for p in stems if not p.read_text().strip()]
    chosen += empty[:1]
    for p in stems:
        if len(chosen) >= k:
            break
        if p.stem not in chosen:
            chosen.append(p.stem)
    return chosen[:k]


def obb_check(data: Path, out: Path, split="val", k=6):
    stems = pick_examples(data, split, k)
    fig, axes = plt.subplots(2, k, figsize=(3.2 * k, 6.9))
    for j, stem in enumerate(stems):
        img8 = cv2.imread(str(data / "images" / split / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        raw = cv2.imread(str(data / "raw" / split / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        cls = cv2.imread(str(data / "masks_class" / split / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        size = img8.shape[0]
        ax = axes[0, j]
        ax.imshow(img8, cmap="gray")
        boxes = read_obb(data / "labels" / split / f"{stem}.txt", size)
        for c, poly in boxes:
            ax.add_patch(Polygon(poly, closed=True, fill=False, ec=COLORS[c], lw=1.2))
        ax.set_title(f"{stem}\n" + (", ".join(TR[c] for c, _ in boxes) or "iz yok"), fontsize=8)
        # Alt satır: 16-bit ham veriden kendi germemiz + sınıf maskesi
        axes[1, j].imshow(sky_sim.class_overlay(sky_sim.stretch(raw.astype(np.float32)), cls))
        axes[1, j].set_title(f"ham 16-bit: {raw.min()}–{raw.max()} e-", fontsize=8)
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axes[0, 0].set_ylabel("8-bit + YOLO-OBB\n(dosyadan okundu)", fontsize=9)
    axes[1, 0].set_ylabel("16-bit ham + sınıf maskesi", fontsize=9)
    fig.legend(handles=sky_sim.legend_handles(), loc="lower center", ncol=5,
               fontsize=9, frameon=False)
    fig.suptitle(f"Veri seti doğrulaması ({split}): etiketler diskten geri okunup çizildi",
                 fontsize=11)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.07, wspace=0.05, hspace=0.25)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def stats_figure(data: Path, out: Path):
    stats = json.load(open(data / "stats.json"))
    rows = [json.loads(l) for l in open(data / "summary.jsonl")]
    objs = [o for r in rows if r["split"] == "train" for o in r["objects"]]

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))

    # 1) Split başına nesne sayıları
    ax = axes[0]
    x = np.arange(len(SPLITS))
    w = 0.26
    for i, c in enumerate(YOLO_CLASSES):
        vals = [stats[s]["objects"][c] for s in SPLITS]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=COLORS[i], label=TR[i])
        ax.bar_label(bars, fontsize=7, padding=1)
    ax.set_xticks(x, [f"{s}\n({stats[s]['images']} görüntü)" for s in SPLITS])
    ax.set_yscale("log")
    ax.set_title("Nesne sayıları (log)")
    ax.legend(fontsize=8)

    # 2) SNR dağılımı
    ax = axes[1]
    bins = np.logspace(0, np.log10(80), 30)
    for i, c in enumerate(YOLO_CLASSES):
        v = [o["snr"] for o in objs if o["class"] == c]
        ax.hist(v, bins=bins, color=COLORS[i], alpha=0.7, label=TR[i])
    ax.set_xscale("log")
    ax.set_xlabel("piksel başına tepe SNR")
    ax.set_title("SNR dağılımı (train)")
    ax.legend(fontsize=8)

    # 3) Görünen uzunluk dağılımı
    ax = axes[2]
    bins = np.linspace(0, 730, 30)
    for i, c in enumerate(YOLO_CLASSES):
        v = [o["length"] for o in objs if o["class"] == c]
        ax.hist(v, bins=bins, color=COLORS[i], alpha=0.7, label=TR[i])
    ax.set_xlabel("görüntüdeki uzunluk (piksel)")
    ax.set_title("Uzunluk dağılımı (train)")
    ax.legend(fontsize=8)

    # 4) Piksel bazında sınıf oranı
    ax = axes[3]
    frac = stats["train"]["class_pixel_fraction"]
    names = list(frac)
    vals = [frac[n] * 100 for n in names]
    cols = ["#888888"] + [sky_sim.CLASS_COLORS[n] for n in names[1:]]
    bars = ax.barh([sky_sim.CLASS_TR.get(n, "arka plan") for n in names], vals, color=cols)
    ax.bar_label(bars, labels=[f"%{v:.3g}" for v in vals], fontsize=8, padding=2)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 400)
    ax.invert_yaxis()
    ax.set_title("Piksel oranı (train) — dengesizlik")

    tr = stats["train"]
    fig.suptitle(f"Veri seti özeti: {stats['_meta']['n']} görüntü · train'de "
                 f"%{100 * tr['images_with_trail'] / tr['images']:.0f} izli, "
                 f"%{100 * tr['images_empty'] / tr['images']:.0f} tamamen boş · "
                 f"nesnelerin %{100 * tr['truncated_fraction']:.0f}'i kenardan taşıyor",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--docs", type=Path, default=Path("docs"))
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    args.docs.mkdir(exist_ok=True)
    print("OBB doğrulama:", obb_check(args.data, args.docs / "step1_4_obb_check.png", args.split))
    print("İstatistik:", stats_figure(args.data, args.docs / "step1_4_stats.png"))


if __name__ == "__main__":
    main()
