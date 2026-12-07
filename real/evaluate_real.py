"""
Adım 4 — Gerçek teleskop görüntüleriyle test.

Veri: StreaksYoloDataset (Parisot & Jaziri, LIST; CC BY 4.0, doi:10.5281/zenodo.14047944).
Stellina akıllı teleskobu (80 mm, f/5, Sony IMX178) ile çekilmiş 640×640 JPEG
görüntüler + YOLO formatında iz etiketleri. Modellerimiz bu veriyi HİÇ görmedi:
yalnızca kendi sentetik verimizle eğitildiler. Soru: sentetikten gerçeğe ne
kadar genelleşiyorlar? (alan farkı / domain gap)

Etiketler eksene paralel kutu (class cx cy w h) ya da yönlü kutu (class x1 y1 ... x4 y4)
olabilir; ikisi de okunur. Bir tahmin (doğru parçası) bir gerçek kutuyla eşleşir:
    - parçanın en az %70'i (8 px pay bırakılmış) kutunun içinde, ve
    - parçanın uzunluğu kutunun köşegeninin en az %50'si
Her gerçek kutu en fazla bir tahminle eşleşir (yüksek skorlu önce).

Kullanım (.venv içinde):
    .venv/bin/python real/evaluate_real.py --data data/real                 # üç yöntem
    .venv/bin/python real/evaluate_real.py --data data/real --max 500
"""

import argparse
import json
import sys
import time as _time
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "detect"))
sys.path.insert(0, str(ROOT / "sim"))

PAD = 8.0
INSIDE_FRAC = 0.7
LEN_FRAC = 0.5
METHODS = {"hough": "Hough", "yolo": "YOLO11n-OBB", "unet": "U-Net"}
COLORS = {"hough": "#ffb84d", "yolo": "#4dff88", "unet": "#4dd2ff"}


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
def find_pairs(data: Path):
    imgs = {p.stem: p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG") for p in data.rglob(ext)}
    labs = {p.stem: p for p in data.rglob("*.txt") if p.stem in imgs}
    return [(imgs[s], labs.get(s)) for s in sorted(imgs)]


def read_boxes(lab: Path, w: int, h: int):
    """YOLO etiketi -> piksel kutuları [(x0, y0, x1, y1, poligon)]."""
    out = []
    if lab is None or not lab.exists():
        return out
    for line in open(lab):
        v = line.split()
        if len(v) == 5:
            _, cx, cy, bw, bh = map(float, v)
            x0, x1 = (cx - bw / 2) * w, (cx + bw / 2) * w
            y0, y1 = (cy - bh / 2) * h, (cy + bh / 2) * h
            out.append((x0, y0, x1, y1, None))
        elif len(v) == 9:
            pts = np.array(list(map(float, v[1:])), float).reshape(4, 2) * [w, h]
            out.append((*pts.min(0), *pts.max(0), pts))
    return out


# --------------------------------------------------------------------------
# Eşleştirme
# --------------------------------------------------------------------------
def frac_inside(p0, p1, box, pad=PAD, n=50):
    x0, y0, x1, y1 = box[:4]
    s = np.linspace(0, 1, n)[:, None]
    pts = np.asarray(p0) + s * (np.asarray(p1) - np.asarray(p0))
    ok = (pts[:, 0] >= x0 - pad) & (pts[:, 0] <= x1 + pad) & (pts[:, 1] >= y0 - pad) & (pts[:, 1] <= y1 + pad)
    return ok.mean()


def match(preds, boxes):
    used, tp, fp = set(), 0, 0
    for pr in sorted(preds, key=lambda d: -d.get("score", 1)):
        L = np.hypot(*(np.subtract(pr["end"], pr["start"])))
        best = None
        for j, b in enumerate(boxes):
            if j in used:
                continue
            diag = np.hypot(b[2] - b[0], b[3] - b[1])
            if frac_inside(pr["start"], pr["end"], b) >= INSIDE_FRAC and L >= LEN_FRAC * diag:
                best = j
                break
        if best is None:
            fp += 1
        else:
            used.add(best)
            tp += 1
    return tp, fp, len(boxes) - len(used)


# --------------------------------------------------------------------------
# Dedektörler (görüntü: gri tonlu float)
# --------------------------------------------------------------------------
class Detectors:
    def __init__(self, which):
        self.which = which
        if "hough" in which:
            import hough_baseline as hb
            self.hb = hb
            self.hp = hb.HoughParams(**json.load(open(ROOT / "results/hough_params.json")))
        if "yolo" in which:
            from ultralytics import YOLO
            from yolo_predict import obb_to_segment, CLASSES
            from lines import merge_collinear
            prm = json.load(open(ROOT / "results/yolo_params.json"))
            self.yolo, self.y_conf = YOLO(str(ROOT / prm["weights"])), prm["conf"]
            self.obb_to_segment, self.y_classes, self.merge = obb_to_segment, CLASSES, merge_collinear
        if "unet" in which:
            import torch
            from unet import UNet, normalize
            from unet_predict import mask_to_segments
            prm = json.load(open(ROOT / "results/unet_params.json"))
            ck = torch.load(ROOT / prm["weights"], map_location="cuda", weights_only=True)
            self.unet = UNet(base=ck["base"]).cuda().eval()
            self.unet.load_state_dict(ck["model"])
            self.torch, self.normalize, self.m2s, self.u_conf = torch, normalize, mask_to_segments, prm["conf"]

    def run(self, name, gray, path):
        if name == "hough":
            # Hough Poisson gürültü varsayar: 8-bit görüntüyü kaba bir e⁻ ölçeğine taşı
            return [{"start": s["start"], "end": s["end"], "score": s.get("score", 1.0)}
                    for s in self.hb.detect(gray.astype(np.float32) * 8.0, self.hp)]
        if name == "yolo":
            r = self.yolo.predict(str(path), imgsz=gray.shape[1], conf=self.y_conf, verbose=False, half=True)[0]
            segs = []
            if r.obb is not None:
                for c, cls, sc in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy(), r.obb.conf.cpu().numpy()):
                    s, e = self.obb_to_segment(c)
                    segs.append({"start": s, "end": e, "score": float(sc), "class": self.y_classes[int(cls)]})
            return [s for s in self.merge(segs) if s["class"] == "satellite_trail"]
        if name == "unet":
            torch = self.torch
            H, W = gray.shape
            ph, pw = (-H) % 16, (-W) % 16
            g = np.pad(gray.astype(np.float32), ((0, ph), (0, pw)), mode="reflect")
            x = torch.from_numpy(self.normalize(g))[None, None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                prob = self.unet(x).float().softmax(1)[:, :, :H, :W]
            segs = self.m2s(prob[0].cpu().numpy(), prob.argmax(1)[0].cpu().numpy())
            return [s for s in segs if s["class"] == "satellite_trail" and s["score"] >= self.u_conf]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/real")
    ap.add_argument("--methods", default="hough,yolo,unet")
    ap.add_argument("--max", type=int, default=0, help="en fazla bu kadar görüntü (0 = hepsi)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", type=Path, default=ROOT / "docs/step4_real.png")
    args = ap.parse_args()

    pairs = find_pairs(args.data)
    if not pairs:
        sys.exit(f"{args.data} altında görüntü bulunamadı")
    if args.max and len(pairs) > args.max:
        idx = np.random.default_rng(args.seed).choice(len(pairs), args.max, replace=False)
        pairs = [pairs[i] for i in sorted(idx)]
    n_lab = sum(l is not None for _, l in pairs)
    print(f"{len(pairs)} görüntü ({n_lab} etiket dosyası) | {args.data}", flush=True)

    methods = args.methods.split(",")
    det = Detectors(methods)
    stats = {m: {"tp": 0, "fp": 0, "fn": 0, "img_tp": 0, "img_fp": 0, "img_fn": 0, "img_tn": 0, "sec": 0.0}
             for m in methods}
    n_box, examples = 0, []
    for i, (ip, lp) in enumerate(pairs):
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        boxes = read_boxes(lp, gray.shape[1], gray.shape[0])
        n_box += len(boxes)
        preds = {}
        for m in methods:
            t0 = _time.time()
            preds[m] = det.run(m, gray, ip)
            st = stats[m]
            st["sec"] += _time.time() - t0
            tp, fp, fn = match(preds[m], boxes)
            st["tp"] += tp
            st["fp"] += fp
            st["fn"] += fn
            has, said = len(boxes) > 0, len(preds[m]) > 0
            st["img_tp" if has and said else "img_fn" if has else "img_fp" if said else "img_tn"] += 1
        if len(examples) < 400:
            examples.append((ip, boxes, preds))
        if i % 200 == 0:
            print(f"  {i + 1}/{len(pairs)}", flush=True)

    print(f"\nGerçek iz sayısı: {n_box} ({sum(1 for _, l in pairs if l and read_boxes(l, 1, 1))} görüntüde)")
    print(f"{'yöntem':14s} {'P':>6s} {'R':>6s} {'F1':>6s} | {'görüntü düzeyi: P':>18s} {'R':>6s} | {'ms/görüntü':>10s}")
    out = {}
    for m in methods:
        s = stats[m]
        P = s["tp"] / max(s["tp"] + s["fp"], 1)
        R = s["tp"] / max(s["tp"] + s["fn"], 1)
        F = 2 * P * R / max(P + R, 1e-9)
        iP = s["img_tp"] / max(s["img_tp"] + s["img_fp"], 1)
        iR = s["img_tp"] / max(s["img_tp"] + s["img_fn"], 1)
        out[m] = {**s, "precision": P, "recall": R, "f1": F, "img_precision": iP, "img_recall": iR,
                  "ms_per_image": 1000 * s["sec"] / len(pairs)}
        print(f"{METHODS[m]:14s} {P:6.3f} {R:6.3f} {F:6.3f} | {iP:18.3f} {iR:6.3f} | {out[m]['ms_per_image']:10.1f}")
    json.dump({"dataset": "StreaksYoloDataset (CC BY 4.0, doi:10.5281/zenodo.14047944)",
               "images": len(pairs), "boxes": n_box, "rule": {"pad": PAD, "inside": INSIDE_FRAC, "len": LEN_FRAC},
               "methods": out}, open(ROOT / "results/real_metrics.json", "w"), indent=1)

    # ---- Görsel: 6 örnek (iz olan, farklı sonuçlar) + metrik çubukları ----
    import sky_sim
    with_box = [e for e in examples if e[1]]
    rng = np.random.default_rng(1)
    pick = [with_box[i] for i in rng.choice(len(with_box), min(6, len(with_box)), replace=False)] if with_box else []
    fig = plt.figure(figsize=(18, 7.2))
    for k, (ip, boxes, preds) in enumerate(pick):
        ax = fig.add_subplot(2, 4, k + 1 + (k // 3))
        g = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        ax.imshow(sky_sim.stretch(g), cmap="gray")
        for b in boxes:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#ff4d4d", lw=1.2, ls="--"))
        for m in methods:
            for p in preds[m]:
                ax.plot([p["start"][0], p["end"][0]], [p["start"][1], p["end"][1]], c=COLORS[m], lw=1.6, alpha=0.85)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(ip.stem[:28], fontsize=8)
    ax = fig.add_subplot(1, 4, 4)
    x = np.arange(3)
    for j, m in enumerate(methods):
        v = [out[m]["precision"], out[m]["recall"], out[m]["f1"]]
        ax.bar(x + (j - 1) * 0.26, v, 0.25, color=COLORS[m], label=METHODS[m], edgecolor="k", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "F1"])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"Gerçek veri: {len(pairs)} görüntü, {n_box} iz\n(yalnız sentetik veriyle eğitildi)", fontsize=10)
    fig.text(0.01, 0.01, "kırmızı kesikli = gerçek etiket · turuncu = Hough · yeşil = YOLO · mavi = U-Net · "
             "Veri: StreaksYoloDataset (Parisot & Jaziri, CC BY 4.0)", fontsize=8)
    fig.suptitle("Adım 4 — sentetik veriyle eğitilen dedektörler gerçek akıllı teleskop görüntülerinde", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(args.fig, dpi=85, bbox_inches="tight")
    print(f"\nSonuç: results/real_metrics.json\nGörsel: {args.fig}")


if __name__ == "__main__":
    main()
