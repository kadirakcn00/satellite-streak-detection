"""
Modelden bağımsız değerlendirme: Hough, YOLO-OBB, U-Net... hepsi aynı formatta
tahmin üretir, aynı kurallarla puanlanır.

Tahmin formatı (JSON):
    { "sky_1000000": [ {"start": [x, y], "end": [x, y], "score": 0.9,
                        "class": "satellite_trail"}, ... ], ... }
Sınıf ayırt etmeyen yöntemler (Hough) her tahmini "satellite_trail" sayar.

Eşleşme kuralı (tahmin <-> gerçek iz), üçü birden sağlanmalı:
    1. açı farkı           <= 5°
    2. dik uzaklık          <= 6 px  (tahminin uç ve orta noktalarının gerçek doğruya uzaklığı)
    3. 1B örtüşme (IoU)     >= 0.5   (iki parçanın gerçek doğru üzerindeki izdüşümleri)
Her gerçek iz en fazla bir tahminle eşleşir; aynı ize ikinci tahmin yanlış alarmdır.
"""

import json
from pathlib import Path

import numpy as np

ANGLE_TOL = 5.0
DIST_TOL = 6.0
IOU_TOL = 0.5
SNR_BINS = [1, 2, 3, 5, 10, 20, 50]
STREAK_CLASSES = ("satellite_trail", "meteor", "airplane")


def load_gt(data: Path, split: str) -> dict:
    gt = {}
    for p in sorted((data / "meta" / split).glob("*.json")):
        lab = json.load(open(p))
        gt[p.stem] = [{"class": o["class"], "start": o["start"], "end": o["end"],
                       "snr": o["peak_pixel_snr"], "length": o["length_px"]}
                      for o in lab["objects"]]
    return gt


def segment_match(pred, gt):
    """Eşleşiyorsa 1B IoU'yu, eşleşmiyorsa None döner."""
    g0, g1 = np.asarray(gt["start"], float), np.asarray(gt["end"], float)
    p0, p1 = np.asarray(pred["start"], float), np.asarray(pred["end"], float)
    gd, pd = g1 - g0, p1 - p0
    gl, pl = np.hypot(*gd), np.hypot(*pd)
    if gl < 1e-6 or pl < 1e-6:
        return None
    u = gd / gl
    # 1) açı (yönsüz: 0..90)
    cosang = abs(u @ (pd / pl))
    if np.degrees(np.arccos(np.clip(cosang, 0, 1))) > ANGLE_TOL:
        return None
    # 2) dik uzaklık
    n = np.array([-u[1], u[0]])
    pts = np.stack([p0, p1, 0.5 * (p0 + p1)])
    if np.max(np.abs((pts - g0) @ n)) > DIST_TOL:
        return None
    # 3) izdüşüm örtüşmesi
    a0, a1 = sorted([(p0 - g0) @ u, (p1 - g0) @ u])
    inter = max(0.0, min(a1, gl) - max(a0, 0.0))
    union = max(a1, gl) - min(a0, 0.0)
    iou = inter / union
    return iou if iou >= IOU_TOL else None


def match_image(preds, gts):
    """
    Açgözlü eşleştirme: yüksek skorlu tahmin önce. Döner:
      pred_match[i] = eşleştiği gerçek iz indeksi ya da None
    Sınıf bakılmaksızın eşleştirilir; sınıf doğruluğu ayrıca raporlanır.
    """
    order = sorted(range(len(preds)), key=lambda i: -preds[i].get("score", 0))
    used = set()
    pred_match = [None] * len(preds)
    for i in order:
        best, best_iou = None, 0.0
        for j, g in enumerate(gts):
            if j in used:
                continue
            iou = segment_match(preds[i], g)
            if iou is not None and iou > best_iou:
                best, best_iou = j, iou
        if best is not None:
            used.add(best)
            pred_match[i] = best
    return pred_match


def evaluate(preds: dict, gt: dict) -> dict:
    """Uydu izi tespiti için metrikler (+ şaşırtmacalarla karışma analizi)."""
    tp = fp_noise = fp_dup = 0
    fp_by_class = {c: 0 for c in STREAK_CLASSES if c != "satellite_trail"}
    sat_found, sat_snr = [], []
    empty_imgs = empty_imgs_with_fp = 0
    any_streak_total = any_streak_found = 0

    for stem, gts in gt.items():
        ps = preds.get(stem, [])
        m = match_image(ps, gts)
        matched_gt = {j for j in m if j is not None}

        sat_preds = [i for i, p in enumerate(ps) if p.get("class", "satellite_trail")
                     == "satellite_trail"]
        for i in sat_preds:
            if m[i] is None:
                fp_noise += 1
            elif gts[m[i]]["class"] == "satellite_trail":
                tp += 1
            else:
                fp_by_class[gts[m[i]]["class"]] += 1   # meteor/uçağı uydu sandı
        for j, g in enumerate(gts):
            any_streak_total += 1
            any_streak_found += j in matched_gt
            if g["class"] == "satellite_trail":
                # uydu izi doğru sınıfla bulundu mu?
                found = any(m[i] == j for i in sat_preds)
                sat_found.append(found)
                sat_snr.append(g["snr"])
        if not gts:
            empty_imgs += 1
            empty_imgs_with_fp += len(sat_preds) > 0

    n_sat = len(sat_found)
    n_pred = tp + fp_noise + sum(fp_by_class.values())
    recall = tp / n_sat if n_sat else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    sat_found, sat_snr = np.array(sat_found), np.array(sat_snr)
    by_snr = []
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        sel = (sat_snr >= lo) & (sat_snr < hi)
        by_snr.append({"snr_lo": lo, "snr_hi": hi, "n": int(sel.sum()),
                       "recall": float(sat_found[sel].mean()) if sel.any() else None})

    return {
        "images": len(gt),
        "satellite_trails": n_sat,
        "predictions": n_pred,
        "tp": tp,
        "fp_noise": fp_noise,                       # yıldız/gürültüden uydurulmuş çizgi
        "fp_confused": fp_by_class,                 # meteor/uçak -> "uydu" dendi
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarm_rate_empty": round(empty_imgs_with_fp / empty_imgs, 4) if empty_imgs else None,
        "any_streak_recall": round(any_streak_found / any_streak_total, 4),
        "recall_by_snr": by_snr,
    }


def print_metrics(name, m):
    print(f"[{name}] P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} | "
          f"TP={m['tp']} FP(gürültü)={m['fp_noise']} FP(karışan)={m['fp_confused']} | "
          f"boş görüntüde alarm=%{100 * (m['false_alarm_rate_empty'] or 0):.1f}")
    print("   SNR   : " + "  ".join(f"{b['snr_lo']}-{b['snr_hi']}" .rjust(6) for b in m["recall_by_snr"]))
    print("   recall: " + "  ".join(f"{b['recall']:.2f}".rjust(6) if b["recall"] is not None
                                     else "   -  " for b in m["recall_by_snr"]))
