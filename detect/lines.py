"""
Doğru parçaları üzerinde ortak son işlemler (YOLO ve U-Net tahminleri için).
"""

import numpy as np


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
