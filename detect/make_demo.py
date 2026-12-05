"""
Demo GIF: test setinden seçilmiş sahnelerde Hough ve YOLO-OBB yan yana.

Her kare üç panel:
    Girdi  |  Hough (sınıf bilmez, her çizgi "uydu")  |  YOLO-OBB (sınıf + güven)
Altında gerçek etiketin özeti.

Model çalıştırmaz: önceden üretilmiş tahmin dosyalarını okur
(results/hough_test_preds.json, results/yolo_test_preds.json), bu yüzden
torch gerekmez, sistem Python'ıyla çalışır.

Kullanım:
    python3 detect/make_demo.py                  # docs/demo.gif
    python3 detect/make_demo.py --frames 10 --ms 2000
"""

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "sim"))
import evaluate as ev  # noqa: E402
import sky_sim  # noqa: E402

TR = sky_sim.CLASS_TR
COL = sky_sim.CLASS_COLORS


def pick_scenes(gt, hough, yolo, k):
    """Hikâyeyi anlatan sahneleri seç: her kriterden bir tane, sonra kalanlar."""
    def cls(stem):
        return [g["class"] for g in gt[stem]]

    def yolo_ok(stem):
        m = ev.match_image(yolo[stem], gt[stem])
        return all(j is not None for j in m) and \
            len({j for j in m if j is not None}) == len(gt[stem])

    def hough_confused(stem):
        m = ev.match_image(hough[stem], gt[stem])
        return any(j is not None and gt[stem][j]["class"] != "satellite_trail" for j in m)

    stems = sorted(gt)
    criteria = [
        ("meteor: Hough uydu sanıyor, YOLO ayırıyor",
         lambda s: "meteor" in cls(s) and "satellite_trail" in cls(s) and hough_confused(s)),
        ("uçak: paralel kesikli ışıklar",
         lambda s: "airplane" in cls(s) and hough_confused(s)),
        ("çok sönük iz (SNR < 2): gözle zor seçiliyor",
         lambda s: cls(s) == ["satellite_trail"] and gt[s][0]["snr"] < 2
         and gt[s][0]["length"] > 250),
        ("aynı karede birden fazla iz",
         lambda s: cls(s).count("satellite_trail") >= 3),
        ("boş gökyüzü: kozmik ışın ve sıcak piksel var, iz yok",
         lambda s: not gt[s] and not hough[s] and not yolo[s]),
        ("parlak uydu + meteor",
         lambda s: {"meteor", "satellite_trail"} <= set(cls(s))
         and max(g["snr"] for g in gt[s]) > 20),
        ("uçak + uydu",
         lambda s: {"airplane", "satellite_trail"} <= set(cls(s))),
        ("orta parlaklıkta tek iz",
         lambda s: cls(s) == ["satellite_trail"] and 3 < gt[s][0]["snr"] < 8),
    ]
    chosen = []
    for caption, fn in criteria:
        for s in stems:
            if s in [c[0] for c in chosen]:
                continue
            try:
                if fn(s) and (not gt[s] or yolo_ok(s)):
                    chosen.append((s, caption))
                    break
            except (KeyError, ValueError):
                continue
        if len(chosen) >= k:
            break
    return chosen


def draw_segment(ax, seg, color, text=None, lw=2.0):
    (x0, y0), (x1, y1) = seg["start"], seg["end"]
    ax.plot([x0, x1], [y0, y1], "-", c=color, lw=lw, solid_capstyle="round")
    if text:
        tx, ty = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(tx, ty, text, color=color, fontsize=8, ha="center", va="center",
                clip_on=True, bbox=dict(fc="black", alpha=0.6, pad=1.5, lw=0))


def render_frame(data: Path, stem, caption, gt, hough, yolo, idx, total):
    img = cv2.imread(str(data / "images" / "test" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    size = img.shape[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.75), dpi=80)
    fig.patch.set_facecolor("#111111")
    titles = ["Girdi (sentetik teleskop görüntüsü)",
              "Hough: çizgi bulur, ne olduğunu bilmez",
              "YOLO-OBB: çizgi + sınıf + güven"]
    for ax, t in zip(axes, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, color="white", fontsize=10)
        ax.set_xlim(0, size); ax.set_ylim(size, 0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#444444")

    # Hough: her tahmin "uydu"; yanlış sınıfla eşleşenleri işaretle
    m = ev.match_image(hough[stem], gt[stem])
    for seg, j in zip(hough[stem], m):
        wrong = j is not None and gt[stem][j]["class"] != "satellite_trail"
        draw_segment(axes[1], seg, "#ff9933", "uydu?" if wrong else None)
    if not hough[stem]:
        axes[1].text(size / 2, size - 20, "tespit yok", color="#aaaaaa", ha="center", fontsize=9)

    # YOLO: sınıf rengi + etiket
    for seg in yolo[stem]:
        draw_segment(axes[2], seg, COL[seg["class"]],
                     f"{TR[seg['class']]} {seg['score']:.2f}")
    if not yolo[stem]:
        axes[2].text(size / 2, size - 20, "tespit yok", color="#aaaaaa", ha="center", fontsize=9)

    counts = {}
    for g in gt[stem]:
        counts[g["class"]] = counts.get(g["class"], 0) + 1
    truth = ", ".join(f"{n} {TR[c]}" for c, n in counts.items()) or "iz yok"
    fig.text(0.5, 0.045, f"Gerçek: {truth}   ·   {caption}", color="white",
             ha="center", fontsize=10)
    fig.text(0.99, 0.015, f"{idx}/{total}", color="#777777", ha="right", fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.11, wspace=0.03)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--ms", type=int, default=2200, help="kare başına süre (ms)")
    ap.add_argument("--out", type=Path, default=Path("docs/demo.gif"))
    args = ap.parse_args()

    gt = ev.load_gt(args.data, "test")
    hough = json.load(open(args.results / "hough_test_preds.json"))
    yolo = json.load(open(args.results / "yolo_test_preds.json"))

    scenes = pick_scenes(gt, hough, yolo, args.frames)
    print(f"{len(scenes)} sahne seçildi:")
    frames = []
    for i, (stem, caption) in enumerate(scenes, 1):
        print(f"  [{i}/{len(scenes)}] {stem}: {caption}", flush=True)
        frames.append(render_frame(args.data, stem, caption, gt, hough, yolo, i, len(scenes)))

    # Ortak 256 renkli palet: GIF küçük kalsın
    pal = frames[0].quantize(colors=256, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
    args.out.parent.mkdir(exist_ok=True)
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=args.ms,
              loop=0, optimize=True)
    frame_dir = args.data.parent / "demo_frames"   # kontrol için tek tek kareler (git dışı)
    frame_dir.mkdir(exist_ok=True)
    for i, f in enumerate(frames, 1):
        f.save(frame_dir / f"frame{i}.png")
    print(f"GIF: {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB, "
          f"{frames[0].size[0]}x{frames[0].size[1]})")


if __name__ == "__main__":
    main()
