"""
Eğitilmiş YOLO-OBB modelini bir split üzerinde çalıştırır, kutuları doğru
parçalarına çevirir ve evaluate.py ile Hough'la aynı kurallarla puanlar.

OBB -> doğru parçası: kutunun iki kısa kenarının orta noktaları izin uçlarıdır.
Etiket kutuları izin uçlarından yarım kutu genişliği kadar taştığı için uçlar
bu kadar içeri çekilir.

Kullanım (.venv içinde):
    .venv/bin/python detect/yolo_predict.py --weights runs/obb/obb_n/weights/best.pt --split val --tune
    .venv/bin/python detect/yolo_predict.py --weights runs/obb/obb_n/weights/best.pt --split test
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402

CLASSES = ["satellite_trail", "meteor", "airplane"]   # make_dataset.YOLO_CLASSES ile aynı


def obb_to_segment(corners):
    """corners: (4, 2) piksel. Uzun eksen boyunca uç noktaları döner."""
    c = np.asarray(corners, float)
    e01 = np.hypot(*(c[1] - c[0]))
    e12 = np.hypot(*(c[2] - c[1]))
    if e01 >= e12:      # 0-1 ve 2-3 uzun kenar -> kısa kenarlar 1-2 ve 3-0
        a, b, short = 0.5 * (c[1] + c[2]), 0.5 * (c[3] + c[0]), e12
    else:
        a, b, short = 0.5 * (c[0] + c[1]), 0.5 * (c[2] + c[3]), e01
    L = np.hypot(*(b - a))
    if L > short:       # kutu taşmasını geri al
        u = (b - a) / L
        a, b = a + 0.5 * short * u, b - 0.5 * short * u
    return a.tolist(), b.tolist()


def predict_split(weights, data: Path, split: str, conf=0.05, batch=32):
    model = YOLO(str(weights))
    paths = sorted((data / "images" / split).glob("*.png"))
    preds = {}
    t0 = time.time()
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        for p, r in zip(chunk, model.predict([str(x) for x in chunk], imgsz=512, conf=conf,
                                             verbose=False, half=True)):
            out = []
            if r.obb is not None:
                for corners, cls, score in zip(r.obb.xyxyxyxy.cpu().numpy(),
                                               r.obb.cls.cpu().numpy(),
                                               r.obb.conf.cpu().numpy()):
                    s, e = obb_to_segment(corners)
                    out.append({"start": s, "end": e, "score": float(score),
                                "class": CLASSES[int(cls)]})
            preds[p.stem] = out
    return preds, (time.time() - t0) / len(paths)


def merge_collinear(segs, ang_tol=3.0, off_tol=8.0, gap_tol=40.0):
    """
    Çizgi NMS'i: YOLO uzun izleri bazen birkaç parça/kopya hâlinde verir.
    İnce uzun kutuların IoU'su düşük olduğu için standart NMS bunları silmez.
    Aynı sınıftaki, aynı doğru üzerindeki ve aralarında büyük boşluk olmayan
    parçaları tek parçada birleştirir; skor = en yüksek skor.
    """
    segs = sorted(segs, key=lambda s: -s["score"])
    merged = []
    for s in segs:
        p0, p1 = np.array(s["start"]), np.array(s["end"])
        lp = np.hypot(*(p1 - p0))
        if lp < 1e-6:
            continue
        for m in merged:
            if m["class"] != s["class"]:
                continue
            q0, q1 = np.array(m["start"]), np.array(m["end"])
            L = np.hypot(*(q1 - q0))
            u = (q1 - q0) / L
            if np.degrees(np.arccos(min(1.0, abs(u @ ((p1 - p0) / lp))))) > ang_tol:
                continue
            n = np.array([-u[1], u[0]])
            if max(abs((p0 - q0) @ n), abs((p1 - q0) @ n)) > off_tol:
                continue
            a = sorted([(p0 - q0) @ u, (p1 - q0) @ u])
            if max(a[0] - L, -a[1], 0.0) > gap_tol:
                continue
            lo, hi = min(0.0, a[0]), max(L, a[1])
            m["start"], m["end"] = (q0 + lo * u).tolist(), (q0 + hi * u).tolist()
            break
        else:
            merged.append(dict(s))
    return merged


def filter_conf(preds, thr):
    return {k: merge_collinear([p for p in v if p["score"] >= thr]) for k, v in preds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=Path("runs/obb/obb_n/weights/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--tune", action="store_true", help="val'de en iyi güven eşiğini seç")
    ap.add_argument("--conf-file", type=Path, default=Path("results/yolo_params.json"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    gt = ev.load_gt(args.data, args.split)
    preds, dt = predict_split(args.weights, args.data, args.split)

    if args.tune:
        best = None
        for thr in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
            m = ev.evaluate(filter_conf(preds, thr), gt)
            print(f"conf={thr:.2f}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
            if best is None or m["f1"] > best[1]["f1"]:
                best = (thr, m)
        json.dump({"conf": best[0], "weights": str(args.weights)}, open(args.conf_file, "w"),
                  indent=2)
        print(f"En iyi güven eşiği: {best[0]} -> {args.conf_file}")
        ev.print_metrics(f"yolo/{args.split}", best[1])
        return

    thr = json.load(open(args.conf_file))["conf"] if args.conf_file.exists() else 0.25
    preds = filter_conf(preds, thr)
    m = ev.evaluate(preds, gt)
    m["seconds_per_image"] = round(dt, 4)
    m["conf"] = thr
    m["weights"] = str(args.weights)
    json.dump(preds, open(args.out / f"yolo_{args.split}_preds.json", "w"))
    json.dump(m, open(args.out / f"yolo_{args.split}_metrics.json", "w"), indent=2)
    ev.print_metrics(f"yolo/{args.split}", m)
    print(f"   {1000 * dt:.1f} ms/görüntü (GPU, batch)")


if __name__ == "__main__":
    main()
