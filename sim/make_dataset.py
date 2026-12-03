"""
Adım 1.4 — Toplu veri seti üretimi.

Klasör yapısı (data/dataset/):
    raw/{split}/sky_XXXXXXX.png         16-bit ham görüntü (elektron, kayıpsız) -> U-Net, Hough
    images/{split}/sky_XXXXXXX.png      8-bit asinh germeli görüntü            -> YOLO, göz
    labels/{split}/sky_XXXXXXX.txt      YOLO-OBB etiketleri (yönlendirilmiş kutu)
    masks_class/{split}/...png          sınıf maskesi (0..5)                    -> U-Net
    masks_inst/{split}/...png           instance maskesi (0 = arka plan, k = nesne)
    meta/{split}/sky_XXXXXXX.json       tam etiket (uç noktalar, SNR, parametreler)
    dataset.yaml                        Ultralytics YOLO-OBB yapılandırması
    stats.json                          sınıf sayıları, SNR/uzunluk özetleri

Neden YOLO-OBB? Uzun, ince ve çapraz bir iz için eksene hizalı kutu neredeyse
boş bir kare olur. Yönlendirilmiş kutu (oriented bounding box) izin açısıyla
döner ve izi sıkıca sarar.

Kullanım:
    python sim/make_dataset.py --n 5000 --out data/dataset
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import sky_sim  # noqa: E402

SPLITS = ("train", "val", "test")
# Her split farklı seed aralığından üretilir -> aynı sahne iki split'e düşemez
SEED_BASE = {"train": 0, "val": 1_000_000, "test": 2_000_000}
# YOLO yalnızca çizgisel nesneleri tespit eder; kozmik ışın / sıcak piksel maskede kalır
YOLO_CLASSES = ["satellite_trail", "meteor", "airplane"]
SUBDIRS = ("raw", "images", "labels", "masks_class", "masks_inst", "meta")


def oriented_box(obj, inst_mask, pad=1.0):
    """
    Nesnenin maske piksellerini iz yönüne (u) ve dik yöne (v) izdüşürür;
    [u_min, u_max] x [v_min, v_max] dikdörtgeninin 4 köşesini döner (piksel).
    """
    ys, xs = np.nonzero(inst_mask == obj["id"])
    pts = np.stack([xs + 0.5, ys + 0.5], axis=1)
    a = np.radians(obj["angle_deg"])
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-u[1], u[0]])
    pu, pv = pts @ u, pts @ v
    u0, u1 = pu.min() - pad, pu.max() + pad
    v0, v1 = pv.min() - pad, pv.max() + pad
    return np.array([u0 * u + v0 * v, u1 * u + v0 * v,
                     u1 * u + v1 * v, u0 * u + v1 * v])


def yolo_obb_lines(label, inst_mask):
    """YOLO-OBB satırı: 'sınıf x1 y1 x2 y2 x3 y3 x4 y4' (0..1'e normalize)."""
    size = label["image_size"][0]
    lines = []
    for obj in label["objects"]:
        corners = np.clip(oriented_box(obj, inst_mask) / size, 0.0, 1.0)
        cls = YOLO_CLASSES.index(obj["class"])
        lines.append(f"{cls} " + " ".join(f"{c:.6f}" for c in corners.ravel()))
    return lines


def make_one(job):
    split, seed, out, ranges = job
    image, label, inst_mask, class_mask = sky_sim.generate(ranges, seed)
    stem = f"sky_{seed:07d}"
    label["split"] = split
    cv2.imwrite(str(out / "raw" / split / f"{stem}.png"),
                np.round(image).astype(np.uint16))
    cv2.imwrite(str(out / "images" / split / f"{stem}.png"),
                np.round(sky_sim.stretch(image) * 255).astype(np.uint8))
    cv2.imwrite(str(out / "masks_class" / split / f"{stem}.png"), class_mask)
    cv2.imwrite(str(out / "masks_inst" / split / f"{stem}.png"), inst_mask)
    (out / "labels" / split / f"{stem}.txt").write_text(
        "\n".join(yolo_obb_lines(label, inst_mask)) + ("\n" if label["objects"] else ""))
    with open(out / "meta" / split / f"{stem}.json", "w") as f:
        json.dump(label, f)

    # İstatistik için küçük özet döndür
    return {
        "split": split,
        "counts": label["counts"],
        "objects": [{"class": o["class"], "snr": o["peak_pixel_snr"],
                     "length": o["length_px"], "truncated": o["truncated"]}
                    for o in label["objects"]],
        "class_pixels": np.bincount(class_mask.ravel(), minlength=6).tolist(),
    }


def summarize(results):
    stats = {}
    for split in SPLITS:
        rs = [r for r in results if r["split"] == split]
        objs = [o for r in rs for o in r["objects"]]
        px = np.sum([r["class_pixels"] for r in rs], axis=0)
        stats[split] = {
            "images": len(rs),
            "images_with_trail": sum(r["counts"]["satellite_trail"] > 0 for r in rs),
            "images_empty": sum(not r["objects"] for r in rs),
            "objects": {c: sum(o["class"] == c for o in objs) for c in YOLO_CLASSES},
            "cosmic_rays": sum(r["counts"]["cosmic_ray"] for r in rs),
            "hot_pixels": sum(r["counts"]["hot_pixel"] for r in rs),
            "truncated_fraction": round(np.mean([o["truncated"] for o in objs]), 3)
            if objs else 0.0,
            # Sınıf dengesizliği: U-Net kaybını ağırlıklandırırken lazım olacak
            "class_pixel_fraction": {name: float(px[cid] / px.sum())
                                     for name, cid in sky_sim.CLASS_IDS.items()},
        }
    return stats


def main():
    ap = argparse.ArgumentParser(description="Sentetik veri seti üret")
    ap.add_argument("--n", type=int, default=5000, help="toplam görüntü sayısı")
    ap.add_argument("--split", type=float, nargs=3, default=(0.8, 0.1, 0.1),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--out", type=Path, default=Path("data/dataset"))
    ap.add_argument("--config", type=Path, default=sky_sim.DEFAULT_CONFIG)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    ranges = sky_sim.load_ranges(args.config)
    out = args.out.resolve()
    for d in SUBDIRS:
        for split in SPLITS:
            (out / d / split).mkdir(parents=True, exist_ok=True)

    n_train = int(round(args.n * args.split[0]))
    n_val = int(round(args.n * args.split[1]))
    sizes = {"train": n_train, "val": n_val, "test": args.n - n_train - n_val}
    jobs = [(split, SEED_BASE[split] + i, out, ranges)
            for split in SPLITS for i in range(sizes[split])]

    t0 = time.time()
    results = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(make_one, jobs, chunksize=8), 1):
            results.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)

    stats = summarize(results)
    stats["_meta"] = {"n": args.n, "sizes": sizes, "seed_base": SEED_BASE,
                      "yolo_classes": YOLO_CLASSES, "class_ids": sky_sim.CLASS_IDS,
                      "config": ranges, "seconds": round(time.time() - t0, 1)}
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    with open(out / "summary.jsonl", "w") as f:            # görsel/analiz için
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Ultralytics YOLO-OBB veri seti tanımı
    with open(out / "dataset.yaml", "w") as f:
        yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                        "test": "images/test",
                        "names": {i: c for i, c in enumerate(YOLO_CLASSES)}},
                       f, sort_keys=False)

    print(f"Bitti: {args.n} görüntü, {time.time() - t0:.0f} s -> {out}")
    for split in SPLITS:
        s = stats[split]
        print(f"  {split:5s}: {s['images']:5d} görüntü | izli {s['images_with_trail']:5d} | "
              f"boş {s['images_empty']:4d} | " +
              " ".join(f"{c}={n}" for c, n in s["objects"].items()))


if __name__ == "__main__":
    main()
