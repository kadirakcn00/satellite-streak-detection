"""
Eğitilmiş U-Net'i bir split üzerinde çalıştırır, piksel maskesini doğru
parçalarına çevirir ve evaluate.py ile Hough/YOLO ile aynı kurallarla puanlar.

Maske -> doğru parçası:
    1. Her çizgisel sınıf (uydu, meteor, uçak) için o sınıfa atanan pikseller
    2. Bu ikili maskede Hough ile iteratif doğru çıkarma (kesişen izler ayrılır)
    3. Aynı doğru üzerindeki parçaları birleştirme (çizgi NMS'i)
    Skor = parça üzerindeki ortalama sınıf olasılığı.

Kullanım (.venv içinde):
    .venv/bin/python detect/unet_predict.py --split val --tune
    .venv/bin/python detect/unet_predict.py --split test
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402
import hough_baseline as hb  # noqa: E402
from lines import merge_collinear  # noqa: E402
from unet import UNet, normalize  # noqa: E402

STREAK = {1: "satellite_trail", 2: "meteor", 3: "airplane"}
# Maske temiz olduğu için Hough'tan daha gevşek eşikler yeterli
MASK_HOUGH = hb.HoughParams(hough_votes=20, min_len=20.0, min_occupancy=0.3, min_signif=4.0)


def mask_to_segments(prob, pred):
    """prob: (C, H, W) olasılık, pred: (H, W) sınıf. Doğru parçaları listesi döner."""
    segs = []
    for cid, name in STREAK.items():
        binary = (pred == cid).astype(np.uint8)
        if binary.sum() < 15:
            continue
        for s in hb.hough_segments(binary, prob[cid], MASK_HOUGH):
            s["score"] = float(s["score"] / max(s["n_pixels"], 1))   # ortalama olasılık
            s["class"] = name
            segs.append(s)
    out = []
    for name in STREAK.values():
        part = [s for s in segs if s["class"] == name]
        # Uçağın paralel ışık izleri tek nesne: daha geniş birleştirme
        out += merge_collinear(part, off_tol=16.0 if name == "airplane" else 8.0)
    return out


@torch.no_grad()
def predict_split(weights: Path, data: Path, split: str, batch=8):
    ck = torch.load(weights, map_location="cuda", weights_only=True)
    model = UNet(base=ck["base"]).cuda().eval()
    model.load_state_dict(ck["model"])
    paths = sorted((data / "raw" / split).glob("*.png"))
    preds, t0 = {}, time.time()
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        x = torch.from_numpy(np.stack([normalize(cv2.imread(str(p), cv2.IMREAD_UNCHANGED))
                                       for p in chunk]))[:, None].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            prob = model(x).float().softmax(1)
        pred = prob.argmax(1).cpu().numpy()
        prob = prob.cpu().numpy()
        for j, p in enumerate(chunk):
            preds[p.stem] = mask_to_segments(prob[j], pred[j])
        if (i // batch) % 10 == 0:
            print(f"  {i + len(chunk)}/{len(paths)}", flush=True)
    return preds, (time.time() - t0) / len(paths)


def filter_conf(preds, thr):
    return {k: [p for p in v if p["score"] >= thr] for k, v in preds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("runs/unet/unet/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--tune", action="store_true", help="val'de en iyi skor eşiğini seç")
    ap.add_argument("--conf-file", type=Path, default=Path("results/unet_params.json"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    gt = ev.load_gt(args.data, args.split)
    preds, dt = predict_split(args.weights, args.data, args.split)

    if args.tune:
        best = None
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            m = ev.evaluate(filter_conf(preds, thr), gt)
            print(f"eşik={thr:.1f}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
            if best is None or m["f1"] > best[1]["f1"]:
                best = (thr, m)
        json.dump({"conf": best[0], "weights": str(args.weights)}, open(args.conf_file, "w"),
                  indent=2)
        print(f"En iyi eşik: {best[0]} -> {args.conf_file}")
        ev.print_metrics(f"unet/{args.split}", best[1])
        return

    thr = json.load(open(args.conf_file))["conf"] if args.conf_file.exists() else 0.5
    preds = filter_conf(preds, thr)
    m = ev.evaluate(preds, gt)
    m["seconds_per_image"] = round(dt, 4)
    m["conf"] = thr
    m["weights"] = str(args.weights)
    json.dump(preds, open(args.out / f"unet_{args.split}_preds.json", "w"))
    json.dump(m, open(args.out / f"unet_{args.split}_metrics.json", "w"), indent=2)
    ev.print_metrics(f"unet/{args.split}", m)
    print(f"   {1000 * dt:.1f} ms/görüntü (GPU + çizgi çıkarma)")


if __name__ == "__main__":
    main()
