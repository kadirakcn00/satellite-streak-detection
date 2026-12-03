"""
Sonuç görselleri.

    1. Hough boru hattı: tek görüntüde adım adım (ham -> z -> eşik -> yıldızsız ->
       Hough uzayı -> tespitler)
    2. Yöntem karşılaştırması: SNR'a göre recall + yanlış alarm dağılımı.
       results/*_test_metrics.json dosyalarındaki tüm yöntemleri çizer
       (YOLO eklenince otomatik karşılaştırma olur).

Kullanım:
    python detect/plot_results.py --pipeline sky_2000004
    python detect/plot_results.py --compare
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

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "sim"))
import evaluate as ev  # noqa: E402
import hough_baseline as hb  # noqa: E402
import sky_sim  # noqa: E402

METHOD_STYLE = {"hough": ("Hough (klasik)", "#888888"),
                "yolo": ("YOLO-OBB", "#ff4d4d"),
                "unet": ("U-Net", "#4d79ff")}


def hough_space(binary, n_theta=360):
    """Görselleştirme için Hough akümülatörü (ρ, θ)."""
    ys, xs = np.nonzero(binary)
    thetas = np.linspace(0, np.pi, n_theta, endpoint=False)
    diag = int(np.ceil(np.hypot(*binary.shape)))
    rhos = np.round(np.outer(xs, np.cos(thetas)) + np.outer(ys, np.sin(thetas))).astype(int) + diag
    acc = np.zeros((2 * diag + 1, n_theta), np.int32)
    np.add.at(acc, (rhos, np.broadcast_to(np.arange(n_theta), rhos.shape)), 1)
    return acc, diag


def pipeline_figure(data: Path, split: str, stem: str, out: Path):
    p = hb.HoughParams(**json.load(open("results/hough_params.json")))
    raw = cv2.imread(str(data / "raw" / split / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    segs, dbg = hb.detect(raw, p, debug=True)
    gts = ev.load_gt(data, split)[stem]
    match = ev.match_image(segs, gts)

    fig, axes = plt.subplots(1, 6, figsize=(24, 4.6))
    axes[0].imshow(sky_sim.stretch(raw.astype(np.float32)), cmap="gray")
    axes[0].set_title("1. Ham görüntü")
    axes[1].imshow(np.clip(dbg["z"], -2, 6), cmap="gray")
    axes[1].set_title("2. Arka plan çıkarıldı,\ntemizlendi, yumuşatıldı (z)")
    axes[2].imshow(dbg["binary_raw"], cmap="gray")
    axes[2].set_title(f"3. Eşik z > {p.z_thresh}")
    axes[3].imshow(dbg["binary"], cmap="gray")
    axes[3].set_title("4. Yıldızlar silindi")
    acc, diag = hough_space(dbg["binary"])
    axes[4].imshow(np.log1p(acc), cmap="magma", aspect="auto",
                   extent=(0, 180, diag, -diag))
    axes[4].set_xlabel("θ (derece)"); axes[4].set_ylabel("ρ (piksel)")
    axes[4].set_title("5. Hough uzayı:\nparlak nokta = doğru")
    axes[5].imshow(sky_sim.stretch(raw.astype(np.float32)), cmap="gray")
    for g in gts:
        axes[5].plot([g["start"][0], g["end"][0]], [g["start"][1], g["end"][1]], "-",
                     c=sky_sim.CLASS_COLORS[g["class"]], lw=7, alpha=0.35)
    for s, m in zip(segs, match):
        ok = m is not None and gts[m]["class"] == "satellite_trail"
        axes[5].plot([s["start"][0], s["end"][0]], [s["start"][1], s["end"][1]], "-",
                     c="lime" if ok else "red", lw=1.5)
    axes[5].set_title("6. Tespit (yeşil doğru, kırmızı yanlış)\nkalın: gerçek etiket")
    size = raw.shape[0]
    axes[5].set_xlim(0, size); axes[5].set_ylim(size, 0)
    for ax in axes[[0, 1, 2, 3, 5]]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Hough baseline boru hattı — {stem}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def compare_figure(results: Path, out: Path):
    metrics = {}
    for f in sorted(results.glob("*_test_metrics.json")):
        metrics[f.name.split("_")[0]] = json.load(open(f))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    ax = axes[0]
    for name, m in metrics.items():
        label, color = METHOD_STYLE.get(name, (name, None))
        bins = [b for b in m["recall_by_snr"] if b["recall"] is not None]
        x = [np.sqrt(b["snr_lo"] * b["snr_hi"]) for b in bins]
        ax.plot(x, [b["recall"] for b in bins], "o-", color=color, lw=2,
                label=f"{label}  (P={m['precision']:.2f}, R={m['recall']:.2f}, F1={m['f1']:.2f})")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50], ["1", "2", "3", "5", "10", "20", "50"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("piksel başına tepe SNR")
    ax.set_ylabel("recall (bulunan uydu izi oranı)")
    ax.set_title("SNR'a göre tespit oranı (test seti)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")

    ax = axes[1]
    names = list(metrics)
    cats = [("gürültü/yıldız", lambda m: m["fp_noise"], "#aaaaaa"),
            ("meteor → uydu", lambda m: m["fp_confused"]["meteor"], sky_sim.CLASS_COLORS["meteor"]),
            ("uçak → uydu", lambda m: m["fp_confused"]["airplane"], sky_sim.CLASS_COLORS["airplane"])]
    left = np.zeros(len(names))
    for lab, fn, col in cats:
        vals = np.array([fn(metrics[n]) for n in names])
        ax.barh([METHOD_STYLE.get(n, (n,))[0] for n in names], vals, left=left, color=col, label=lab)
        left += vals
    ax.set_xlabel("yanlış alarm sayısı (test, 500 görüntü)")
    ax.set_title("Yanlış alarmların kaynağı")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--pipeline", metavar="STEM")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--docs", type=Path, default=Path("docs"))
    args = ap.parse_args()
    if args.pipeline:
        print(pipeline_figure(args.data, args.split, args.pipeline,
                              args.docs / "step2a_hough_pipeline.png"))
    if args.compare:
        print(compare_figure(Path("results"), args.docs / "step2_compare.png"))


if __name__ == "__main__":
    main()
