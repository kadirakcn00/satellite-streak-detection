"""
Adım 2a — Klasik baseline: Hough dönüşümü ile uydu izi tespiti.

Hough dönüşümü: her parlak piksel, kendisinden geçebilecek tüm doğrulara
(ρ, θ) "oy" verir. Aynı doğru üzerindeki pikseller aynı (ρ, θ) hücresinde
toplanır; en çok oy alan hücreler görüntüdeki doğrulardır.

Boru hattı (16-bit ham görüntü üzerinde):
    1. Arka plan : 32x32 blok medyanı -> yumuşak arka plan haritası, çıkar
    2. Temizlik  : 3x3 medyan filtre -> sıcak piksel ve ince kozmik ışınlar silinir
    3. Yumuşatma : Gauss (PSF boyutunda) -> sönük izlerin SNR'ı artar
    4. Eşik      : z = (değer / gürültü) > k -> ikili (binary) görüntü
    5. Yıldızlar : kompakt + parlak bileşenler maskelenir (Hough onları çizgiye bağlamasın)
    6. Hough     : en güçlü doğru -> üzerindeki en uzun dolu parça -> PCA ile
                   açıyı incelt -> pikselleri sil -> tekrarla
    7. Birleştir : aynı doğru üzerindeki parçaları birleştir

Kullanım:
    python detect/hough_baseline.py --split val --tune      # parametre taraması
    python detect/hough_baseline.py --split test            # son değerlendirme
    python detect/hough_baseline.py --demo sky_1000026      # boru hattı görseli
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict, replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402


@dataclass
class HoughParams:
    bg_block: int = 32          # arka plan blok boyutu (piksel)
    smooth_sigma: float = 1.5   # Gauss yumuşatma (piksel)
    z_thresh: float = 2.5       # eşik (yumuşatılmış gürültünün kaç katı)
    star_z: float = 5.0         # yıldız tohumu eşiği: bundan parlak + kompakt = yıldız
    star_max_elong: float = 2.5 # uzama oranı bunun altındaysa kompakt
    star_max_size: int = 40     # yıldız lekesi bundan büyük olamaz (piksel)
    hough_votes: int = 40       # bir doğru için gereken en az oy
    band: float = 3.0           # doğruya bu kadar yakın pikseller o doğruya ait
    max_gap: float = 25.0       # parça içinde izin verilen en büyük boşluk
    min_len: float = 30.0       # en kısa kabul edilen parça
    min_occupancy: float = 0.25 # parça boyunca dolu konumların oranı
    min_signif: float = 6.0     # banttaki piksel sayısı rastgele beklentiyi kaç σ aşmalı
    max_iter: int = 15


# --------------------------------------------------------------------------
# Ön işleme
# --------------------------------------------------------------------------
def estimate_background(img, block):
    h, w = img.shape
    grid = img.reshape(h // block, block, w // block, block)
    med = np.median(grid, axis=(1, 3)).astype(np.float32)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


def robust_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def preprocess(raw, p: HoughParams):
    img = raw.astype(np.float32)
    resid = img - estimate_background(img, p.bg_block)
    clean = cv2.medianBlur(resid, 3)                 # tek piksellik olayları sil
    smooth = cv2.GaussianBlur(clean, (0, 0), p.smooth_sigma)
    z = smooth / (robust_sigma(smooth) + 1e-6)
    return z


def _elongation(xs, ys):
    if len(xs) < 3:
        return 1.0
    l2, l1 = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)))
    return float(np.sqrt(l1 / max(l2, 1e-3)))


def _is_compact(xs, ys, w, h, area, p):
    """
    Yıldız gibi mi? Üç şart: uzamamış, küçük ve kutusunu dolu dolduruyor.
    Son iki şart kesişen izleri ("X" şekli: uzama düşük ama seyrek ve büyük) ayırır.
    """
    return (_elongation(xs, ys) < p.star_max_elong
            and max(w, h) <= p.star_max_size
            and area / float(w * h) >= 0.4)


def remove_stars(binary, z, p: HoughParams):
    """
    Yıldız tohumu: yüksek eşikte (z > star_z) kompakt bileşen. Tohumun düşük
    eşikteki bileşeni de kompaktsa tamamen silinir (yıldız + halesi). Düşük
    eşik bileşeni uzunsa (yıldızın üstünden iz geçiyor) yalnızca tohum
    çevresi silinir, iz korunur.
    """
    out = binary.copy()
    n_lo, lab_lo, st_lo, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    seeds = ((z > p.star_z) & (binary > 0)).astype(np.uint8)
    n_hi, lab_hi, st_hi, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8)
    lo_compact = {}
    H, W = binary.shape
    for i in range(1, n_hi):
        x, y, w, h, area = st_hi[i]
        sub = lab_hi[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sub)
        if not _is_compact(xs, ys, w, h, area, p):
            continue                                   # uzun/büyük parlak bileşen: iz
        j = int(np.bincount(lab_lo[y:y + h, x:x + w][sub]).argmax())
        if j not in lo_compact:
            X, Y, Wj, Hj, Aj = st_lo[j]
            yj, xj = np.nonzero(lab_lo[Y:Y + Hj, X:X + Wj] == j)
            lo_compact[j] = _is_compact(xj, yj, Wj, Hj, Aj, p)
        if lo_compact[j]:
            X, Y, Wj, Hj, _ = st_lo[j]
            out[Y:Y + Hj, X:X + Wj][lab_lo[Y:Y + Hj, X:X + Wj] == j] = 0
        else:
            r = int(max(w, h) / 2) + 3                 # tohum + biraz hale
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(out, (int(cx), int(cy)), r, 0, -1)
    return out


# --------------------------------------------------------------------------
# Hough + parça çıkarma
# --------------------------------------------------------------------------
def extract_segment(ys, xs, zs, rho, theta, p: HoughParams, fill=0.01):
    """(ρ, θ) doğrusu üzerindeki en uzun dolu parçayı bul; PCA ile incelt."""
    c, s = np.cos(theta), np.sin(theta)
    dist = xs * c + ys * s - rho
    near = np.abs(dist) <= p.band
    if near.sum() < 5:
        return None, near
    proj = -xs * s + ys * c
    idx = np.nonzero(near)[0]
    order = idx[np.argsort(proj[idx])]
    pr = proj[order]
    # Boşluklardan böl, en çok piksel içeren parçayı seç
    cuts = np.nonzero(np.diff(pr) > p.max_gap)[0] + 1
    runs = np.split(np.arange(len(pr)), cuts)
    run = max(runs, key=len)
    sel = order[run]
    length = pr[run].max() - pr[run].min()
    if length < p.min_len:
        return None, near
    occupancy = len(np.unique(np.round(pr[run]))) / (length + 1)
    if occupancy < p.min_occupancy:
        return None, near
    # Rastgele piksellerle bu bantta beklenen sayı (Poisson): E = doluluk * alan
    expected = fill * (2 * p.band + 1) * (length + 1)
    signif = (len(sel) - expected) / np.sqrt(expected + 1)
    if signif < p.min_signif:
        return None, near

    # PCA (z ağırlıklı): açıyı ve doğruyu piksellere en iyi oturt
    w = np.clip(zs[sel], 0, None) + 1e-3
    pts = np.stack([xs[sel] + 0.5, ys[sel] + 0.5], axis=1)
    mu = (pts * w[:, None]).sum(0) / w.sum()
    cov = np.cov((pts - mu).T, aweights=w)
    d = np.linalg.eigh(cov)[1][:, -1]
    t = (pts - mu) @ d
    seg = {"start": (mu + t.min() * d).tolist(), "end": (mu + t.max() * d).tolist(),
           "score": float(w.sum()), "n_pixels": int(len(sel)),
           "occupancy": round(float(occupancy), 3), "signif": round(float(signif), 1),
           "class": "satellite_trail"}
    return seg, sel


def merge_segments(segs, ang_tol=3.0, off_tol=12.0, gap_tol=150.0):
    """Aynı doğru üzerindeki (ya da çok yakın paralel) parçaları birleştir."""
    segs = sorted(segs, key=lambda s: -s["score"])
    merged = []
    for s in segs:
        p0, p1 = np.array(s["start"]), np.array(s["end"])
        for m in merged:
            q0, q1 = np.array(m["start"]), np.array(m["end"])
            u = (q1 - q0) / np.hypot(*(q1 - q0))
            v = (p1 - p0) / np.hypot(*(p1 - p0))
            if np.degrees(np.arccos(min(1.0, abs(u @ v)))) > ang_tol:
                continue
            n = np.array([-u[1], u[0]])
            if max(abs((p0 - q0) @ n), abs((p1 - q0) @ n)) > off_tol:
                continue
            a = sorted([(p0 - q0) @ u, (p1 - q0) @ u])
            L = np.hypot(*(q1 - q0))
            gap = max(a[0] - L, -a[1], 0.0)
            if gap > gap_tol:
                continue
            lo, hi = min(0.0, a[0]), max(L, a[1])
            m["start"], m["end"] = (q0 + lo * u).tolist(), (q0 + hi * u).tolist()
            m["score"] += s["score"]
            m["n_pixels"] += s["n_pixels"]
            break
        else:
            merged.append(dict(s))
    return merged


def hough_segments(binary, weight, p: HoughParams):
    """
    İkili görüntüden iteratif Hough ile doğru parçaları çıkarır (birleştirmeden önce).
    weight: piksel ağırlığı (Hough'ta z değeri, U-Net'te sınıf olasılığı).
    """
    work = binary.copy()
    fill = max(float(binary.mean()), 1e-4)      # yıldızsız görüntüde piksel doluluk oranı
    segs = []
    for _ in range(p.max_iter):
        lines = cv2.HoughLinesWithAccumulator(work, 1, np.pi / 360, p.hough_votes)
        if lines is None or lines.size == 0:           # OpenCV 5: None yerine boş dizi
            break
        rho, theta, votes = lines.reshape(-1, 3)[0]   # OpenCV 4 ve 5 farklı şekil döndürür
        ys, xs = np.nonzero(work)
        zs = weight[ys, xs]
        seg, used = extract_segment(ys.astype(float), xs.astype(float), zs, rho, theta, p, fill)
        if seg is not None:
            segs.append(seg)
            # İzin tüm genişliğini sil (parlak izler bantdan geniş olabilir)
            c, s = np.cos(theta), np.sin(theta)
            dist = xs[used] * c + ys[used] * s - rho
            width = np.percentile(np.abs(dist), 95) + 2
            proj = -xs * s + ys * c
            pr_used = proj[used]
            d_all = np.abs(xs * c + ys * s - rho)
            kill = (d_all <= max(width, p.band) + 2) & \
                   (proj >= pr_used.min() - 2) & (proj <= pr_used.max() + 2)
            work[ys[kill], xs[kill]] = 0
        else:
            # Zayıf doğru: bant pikselleri gürültü, sil ki tekrar seçilmesin
            work[ys[used], xs[used]] = 0
    return segs


def detect(raw, p: HoughParams = HoughParams(), debug=False):
    z = preprocess(raw, p)
    binary = (z > p.z_thresh).astype(np.uint8)
    binary = remove_stars(binary, z, p)
    segs = merge_segments(hough_segments(binary, z, p))
    if debug:
        return segs, {"z": z, "binary_raw": (z > p.z_thresh).astype(np.uint8), "binary": binary}
    return segs


# --------------------------------------------------------------------------
# Veri seti üzerinde çalıştırma
# --------------------------------------------------------------------------
def _run_one(path: Path, p: HoughParams):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return path.stem, detect(raw, p)


def run_split(data: Path, split: str, p: HoughParams, workers=None):
    paths = sorted((data / "raw" / split).glob("*.png"))
    with Pool(workers) as pool:
        return dict(pool.map(partial(_run_one, p=p), paths, chunksize=4))


def tune(data: Path, split: str):
    """Küçük ızgara taraması: val setinde en iyi F1'i veren eşik + oy sayısı."""
    gt = ev.load_gt(data, split)
    best = None
    for z_t in (2.5, 3.0):
        for votes in (30, 50):
            for sig in (4.0, 6.0, 9.0, 13.0):
                p = HoughParams(z_thresh=z_t, hough_votes=votes, min_signif=sig)
                m = ev.evaluate(run_split(data, split, p), gt)
                print(f"z={z_t} votes={votes} signif={sig}: P={m['precision']:.3f} "
                      f"R={m['recall']:.3f} F1={m['f1']:.3f}", flush=True)
                if best is None or m["f1"] > best[1]["f1"]:
                    best = (p, m)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/dataset"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--params", type=Path, default=Path("results/hough_params.json"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    if args.tune:
        p, m = tune(args.data, args.split)
        json.dump(asdict(p), open(args.params, "w"), indent=2)
        print("En iyi parametreler ->", args.params, asdict(p))
        ev.print_metrics(f"hough/{args.split}", m)
        return

    p = HoughParams(**json.load(open(args.params))) if args.params.exists() else HoughParams()
    t0 = time.time()
    preds = run_split(args.data, args.split, p)
    dt = (time.time() - t0) / len(preds)
    m = ev.evaluate(preds, ev.load_gt(args.data, args.split))
    m["seconds_per_image"] = round(dt, 4)
    m["params"] = asdict(p)
    json.dump(preds, open(args.out / f"hough_{args.split}_preds.json", "w"))
    json.dump(m, open(args.out / f"hough_{args.split}_metrics.json", "w"), indent=2)
    ev.print_metrics(f"hough/{args.split}", m)
    print(f"   {1000 * dt:.1f} ms/görüntü (paralel)")


if __name__ == "__main__":
    main()
