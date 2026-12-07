"""
Adım 3.3 — Tespit edilen izden uydunun kimliği.

Elimizde yalnızca bir görüntü, çekim zamanı ve teleskobun yönelimi var
(3.2'nin meta dosyasındaki "doğru cevap" sadece puanlama için okunur).

    1. Dedektör (U-Net / YOLO / Hough) görüntüde uydu izlerini bulur.
    2. Aday listesi: o anda görüş alanının yakınındaki, Güneş ışığı alan
       bütün katalog uyduları. Her adayın pozlama boyunca nerede olması
       gerektiği SGP4 ile hesaplanıp piksele çevrilir -> "beklenen iz".
    3. Bulunan iz ile her beklenen iz karşılaştırılır:
         maliyet = (açı farkı / 1°)² + (dik uzaklık / 8 px)² + (iz boyu kayma / 300 px)²
       Açı ve dik uzaklık sert kapıdır (≤ 5°, ≤ 40 px). İz boyunca kayma
       yalnızca hafif cezalandırılır, çünkü TLE hatası çoğunlukla iz boyuncadır
       (uydu biraz erken/geç gelir) ama yörünge düzlemi yerinde durur.
    4. En düşük maliyetli eşleşmeler (Macar algoritması) -> NORAD numarası.

Hata dayanıklılığı taraması: gerçekte TLE hatası ve yönelim (pointing) hatası
vardır. Simülasyonda TLE ile görüntü birebir tutarlı olduğu için bu hataları
yapay olarak ekleyip kimlik doğruluğunun nasıl düştüğüne bakıyoruz:
    - zaman kayması δt: iz boyu TLE hatasıyla eşdeğer (LEO'da 1 s ≈ 7 km)
    - yönelim hatası: teleskobun gerçekte baktığı yer ile sandığımız yer farkı

Kullanım (.venv içinde, önce 3.2 kareleri üretilmiş olmalı):
    .venv/bin/python orbit/identify.py                    # U-Net ile
    .venv/bin/python orbit/identify.py --detector yolo
    .venv/bin/python orbit/identify.py --detector truth   # kusursuz dedektör (yalnız eşleştirmeyi ölçer)
"""

import argparse
import json
import sys
import time as _time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
for sub in ("orbit", "sim", "detect"):
    sys.path.insert(0, str(ROOT / sub))
import core  # noqa: E402
import sky_sim  # noqa: E402
import evaluate as ev  # noqa: E402

SEARCH_RADIUS_DEG = 25.0         # zaman kayması taramasında LEO 30 sn'de ~20° gidebilir
TIME_OFFSETS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0]         # saniye
POINTING_ERRORS = [0, 30, 60, 120, 180, 240, 300]            # yay saniyesi
SIG_ANG, SIG_PERP, SIG_ALONG = 1.0, 8.0, 300.0              # maliyet ölçekleri
GATE_ANG, GATE_PERP = 5.0, 40.0                             # sert kapılar
MIN_SNR = 1.0                    # bundan sönük gerçek izler "görünmesi beklenmez"
MIN_LEN = 20.0                   # px; daha kısası nokta gibi (GEO ~6 px, GPS ~14 px)
                                 # O3B (8000 km) ~37 px ve U-Net bunları buluyor


def visible_gt(s):
    """Görüntüde iz olarak görünmesi beklenen gerçek uydu."""
    return bool(s["visible"]) and s["snr"] >= MIN_SNR and s["visible"]["length_px"] >= MIN_LEN


# --------------------------------------------------------------------------
# Dedektörler: her biri {stem: [{"start","end","score"}]} döner (yalnız uydu sınıfı)
# --------------------------------------------------------------------------
def detect_truth(frames):
    return {m["stem"]: [{"start": s["visible"]["start"], "end": s["visible"]["end"], "score": 1.0}
                        for s in m["satellites"] if visible_gt(s)]
            for m in frames}


def detect_hough(frames, fdir):
    import hough_baseline as hb
    p = hb.HoughParams(**json.load(open(ROOT / "results/hough_params.json")))
    out = {}
    for m in frames:
        raw = cv2.imread(str(fdir / "raw" / f"{m['stem']}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        out[m["stem"]] = [{"start": s["start"], "end": s["end"], "score": s.get("score", 1.0)}
                          for s in hb.detect(raw, p)]
    return out


def detect_yolo(frames, fdir):
    from ultralytics import YOLO
    from yolo_predict import obb_to_segment, CLASSES
    from lines import merge_collinear
    prm = json.load(open(ROOT / "results/yolo_params.json"))
    model = YOLO(str(ROOT / prm["weights"]))
    out = {}
    for m in frames:
        r = model.predict(str(fdir / "images" / f"{m['stem']}.png"), imgsz=512, conf=prm["conf"],
                          verbose=False, half=True)[0]
        segs = []
        if r.obb is not None:
            for c, cls, sc in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.cls.cpu().numpy(),
                                  r.obb.conf.cpu().numpy()):
                s, e = obb_to_segment(c)
                segs.append({"start": s, "end": e, "score": float(sc), "class": CLASSES[int(cls)]})
        out[m["stem"]] = [s for s in merge_collinear(segs) if s["class"] == "satellite_trail"]
    return out


def detect_unet(frames, fdir):
    import torch
    from unet import UNet, normalize
    from unet_predict import mask_to_segments
    prm = json.load(open(ROOT / "results/unet_params.json"))
    ck = torch.load(ROOT / prm["weights"], map_location="cuda", weights_only=True)
    model = UNet(base=ck["base"]).cuda().eval()
    model.load_state_dict(ck["model"])
    out = {}
    with torch.no_grad():
        for m in frames:
            raw = cv2.imread(str(fdir / "raw" / f"{m['stem']}.png"), cv2.IMREAD_UNCHANGED)
            x = torch.from_numpy(normalize(raw))[None, None].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                prob = model(x).float().softmax(1)
            segs = mask_to_segments(prob[0].cpu().numpy(), prob.argmax(1)[0].cpu().numpy())
            out[m["stem"]] = [s for s in segs
                              if s["class"] == "satellite_trail" and s["score"] >= prm["conf"]]
    return out


# --------------------------------------------------------------------------
# Adaylar: görüş alanı yakınındaki aydınlık uyduların beklenen iz uçları (RA/Dec)
# --------------------------------------------------------------------------
def candidates_for_frame(meta, sats, obs, eph, ts):
    T = meta["exposure_s"]
    t0 = datetime.fromisoformat(meta["time_start_utc"].replace("Z", "+00:00"))
    t_start = ts.from_datetime(t0)
    t_mid = ts.tt_jd(t_start.tt + 0.5 * T / 86400)
    ra0, dec0 = meta["pointing"]["ra_deg"], meta["pointing"]["dec_deg"]
    # her zaman kayması için pozlamanın başı ve sonu; ± işaret ayrı ayrı
    offs = np.array([s * d for d in TIME_OFFSETS for s in (+1, -1)])
    rel = np.concatenate([offs, offs + T])                     # [başlar..., sonlar...]
    t_all = ts.tt_jd(t_start.tt + rel / 86400)
    cands = []
    for s in sats:
        topo = (s - obs).at(t_mid)
        if topo.altaz()[0].degrees < 0:
            continue
        ra, dec, _ = topo.radec()
        if core.angular_sep_deg(ra.hours * 15, dec.degrees, ra0, dec0) > SEARCH_RADIUS_DEG:
            continue
        if not s.at(t_mid).is_sunlit(eph):
            continue
        ra_a, dec_a, _ = (s - obs).at(t_all).radec()
        n = len(offs)
        ends = np.stack([np.stack([ra_a.hours[:n] * 15, dec_a.degrees[:n]], -1),
                         np.stack([ra_a.hours[n:] * 15, dec_a.degrees[n:]], -1)], 1)  # (n_off, 2, 2)
        cands.append({"norad": int(s.model.satnum), "name": s.name, "ends": ends})
    return cands, offs


def expected_segments(cands, offs, dt, sign, ra0, dec0, cam):
    """Seçilen zaman kayması (±dt) için her adayın beklenen piksel izi."""
    k = int(np.argmin(np.abs(offs - sign * dt)))
    segs = []
    for c in cands:
        (r0, d0), (r1, d1) = c["ends"][k]
        x, y = core.sky_to_pixel(np.array([r0, r1]), np.array([d0, d1]), ra0, dec0, cam)
        segs.append(((float(x[0]), float(y[0])), (float(x[1]), float(y[1]))))
    return segs


# --------------------------------------------------------------------------
# Eşleştirme
# --------------------------------------------------------------------------
def match_cost(det, exp):
    """Bulunan iz ile beklenen iz arasındaki maliyet (kapı dışında inf) + bileşenler."""
    p0, p1 = np.asarray(det["start"], float), np.asarray(det["end"], float)
    e0, e1 = np.asarray(exp[0], float), np.asarray(exp[1], float)
    ed, pd = e1 - e0, p1 - p0
    el, pl = np.hypot(*ed), np.hypot(*pd)
    if pl < 1e-6:
        return np.inf, None
    if el < 1e-3:                       # neredeyse duran uydu (GEO): yön yok
        return np.inf, None
    u = ed / el
    ang = np.degrees(np.arccos(np.clip(abs(u @ (pd / pl)), 0, 1)))
    nrm = np.array([-u[1], u[0]])
    perp = abs((0.5 * (p0 + p1) - e0) @ nrm)
    a0, a1 = sorted([(p0 - e0) @ u, (p1 - e0) @ u])
    gap = max(0.0, a0 - el, -a1)        # iki aralık arasındaki boşluk (iz boyunca)
    comp = {"ang": ang, "perp": perp, "gap": gap}
    if ang > GATE_ANG or perp > GATE_PERP:
        return np.inf, comp
    return (ang / SIG_ANG) ** 2 + (perp / SIG_PERP) ** 2 + (gap / SIG_ALONG) ** 2, comp


def identify(dets, exps):
    """Macar algoritmasıyla bulunan izler <-> adaylar. Döner: her iz için aday indeksi ya da None."""
    if not dets or not exps:
        return [None] * len(dets), [np.inf] * len(dets), [np.inf] * len(dets)
    C = np.array([[match_cost(d, e)[0] for e in exps] for d in dets])
    big = 1e9
    rows, cols = linear_sum_assignment(np.where(np.isfinite(C), C, big))
    assign, cost, second = [None] * len(dets), [np.inf] * len(dets), [np.inf] * len(dets)
    for r, c in zip(rows, cols):
        if np.isfinite(C[r, c]):
            assign[r], cost[r] = c, C[r, c]
            others = np.delete(C[r], c)
            second[r] = others.min() if len(others) else np.inf
    return assign, cost, second


def pointing_shift(meta, err_arcsec, seed):
    """Yönelim hatası: her kare için sabit rastgele yönde err kadar kayma."""
    rng = np.random.default_rng(seed * 7919 + meta["frame"])
    phi = rng.uniform(0, 2 * np.pi)
    dec0 = meta["pointing"]["dec_deg"] + err_arcsec / 3600 * np.sin(phi)
    ra0 = meta["pointing"]["ra_deg"] + err_arcsec / 3600 * np.cos(phi) / np.cos(np.radians(dec0))
    return ra0, dec0


def run(frames, dets, cand_cache, dt=0.0, perr=0.0, seed=0, keep=False):
    """Tüm karelerde kimlik bulma + puanlama."""
    st = {"gt": 0, "det_on_gt": 0, "id_ok": 0, "id_wrong": 0, "id_none": 0,
          "det_false": 0, "false_with_id": 0}
    details = []
    for m in frames:
        cands, offs = cand_cache[m["stem"]]
        sign = 1 if np.random.default_rng(seed * 104729 + m["frame"]).random() < 0.5 else -1
        ra0, dec0 = pointing_shift(m, perr, seed)
        exps = expected_segments(cands, offs, dt, sign, ra0, dec0, m["camera"])
        D = dets.get(m["stem"], [])
        assign, cost, second = identify(D, exps)
        gts = [s for s in m["satellites"] if visible_gt(s)]
        st["gt"] += len(gts)
        gmatch = ev.match_image(D, [{"start": g["visible"]["start"], "end": g["visible"]["end"]}
                                    for g in gts])
        for i, d in enumerate(D):
            got = cands[assign[i]]["norad"] if assign[i] is not None else None
            if gmatch[i] is None:
                st["det_false"] += 1
                st["false_with_id"] += got is not None
                truth = None
            else:
                truth = gts[gmatch[i]]["norad"]
                st["det_on_gt"] += 1
                st["id_ok" if got == truth else "id_none" if got is None else "id_wrong"] += 1
            if keep:
                details.append({"stem": m["stem"], "det": d, "got": got, "truth": truth,
                                "cost": cost[i], "second": second[i], "n_cand": len(cands)})
    st["id_acc"] = st["id_ok"] / max(st["det_on_gt"], 1)         # doğru tespit edilenlerde kimlik doğruluğu
    st["end2end"] = st["id_ok"] / max(st["gt"], 1)               # görünür izlerin kaçı doğru kimlikle bulundu
    return st, details


# --------------------------------------------------------------------------
# Görsel
# --------------------------------------------------------------------------
def plot(path, frames, fdir, dets, cand_cache, sweeps, det_name):
    fig = plt.figure(figsize=(17, 6.2))
    # 1) örnek kare: bulunan iz + adayların beklenen izleri
    best = max(frames, key=lambda m: (len(dets.get(m["stem"], [])), len(cand_cache[m["stem"]][0])))
    ax = fig.add_subplot(1, 3, 1)
    raw = cv2.imread(str(fdir / "raw" / f"{best['stem']}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    size = best["camera"]["size_px"]
    ax.imshow(sky_sim.stretch(raw), cmap="gray")
    cands, offs = cand_cache[best["stem"]]
    exps = expected_segments(cands, offs, 0.0, 1, best["pointing"]["ra_deg"], best["pointing"]["dec_deg"],
                             best["camera"])
    D = dets.get(best["stem"], [])
    assign, _, _ = identify(D, exps)
    chosen = {a for a in assign if a is not None}
    cx = cy = size / 2
    near = sorted(range(len(exps)), key=lambda j: np.hypot(np.mean([exps[j][0][0], exps[j][1][0]]) - cx,
                                                           np.mean([exps[j][0][1], exps[j][1][1]]) - cy))[:6]
    for j in set(near) | chosen:
        (x0, y0), (x1, y1) = exps[j]
        col = "#4dff88" if j in chosen else "#ffb84d"
        ax.plot([x0, x1], [y0, y1], "--", c=col, lw=1.2)
        xm, ym = np.clip((x0 + x1) / 2, 10, size - 140), np.clip((y0 + y1) / 2, 15, size - 15)
        ax.text(xm, ym, cands[j]["name"], color=col, fontsize=7,
                bbox=dict(fc="black", alpha=0.6, lw=0, pad=1))
    for d in D:
        ax.plot([d["start"][0], d["end"][0]], [d["start"][1], d["end"][1]], c="#ff4d4d", lw=2.5, alpha=0.7)
    ax.set_xlim(-size * 0.25, size * 1.25)
    ax.set_ylim(size * 1.25, -size * 0.25)
    ax.add_patch(plt.Rectangle((0, 0), size, size, fill=False, ec="w", lw=0.8))
    ax.set_facecolor("#0b0b1a")
    ax.set_title(f"{best['stem']}: {len(cands)} aday ({SEARCH_RADIUS_DEG:.0f}° içinde, aydınlık)\n"
                 f"kırmızı = {det_name} tespiti · yeşil = seçilen aday · turuncu = diğer adaylar",
                 fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    # 2) zaman kayması (iz boyu TLE hatası)
    for k, (key, xs, xlabel, title) in enumerate([
            ("dt", TIME_OFFSETS, "zaman kayması δt (s) — LEO'da 1 s ≈ 7 km iz boyu TLE hatası",
             "İz boyu hataya dayanıklılık"),
            ("perr", POINTING_ERRORS, "yönelim hatası (″) — 60″ = 12 px · kapı 40 px = 200″",
             "Yönelim hatasına dayanıklılık")]):
        ax = fig.add_subplot(1, 3, 2 + k)
        for name, res in sweeps[key].items():
            ax.plot(xs, [r["id_acc"] for r in res], "o-", lw=2, label=f"{name}: kimlik doğruluğu")
            ax.plot(xs, [r["end2end"] for r in res], "s--", lw=1.2, alpha=0.7,
                    label=f"{name}: uçtan uca (tespit × kimlik)")
        if key == "dt":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks(TIME_OFFSETS)
            ax.set_xticklabels([f"{x:g}" for x in TIME_OFFSETS])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower left")
    n_gt = sweeps["dt"][next(iter(sweeps["dt"]))][0]["gt"]
    fig.suptitle(f"Adım 3.3 — izden uydu kimliği ({len(frames)} kare, {n_gt} görünür iz, "
                 f"aday kataloğu {len(cand_cache)} karede SGP4)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=ROOT / "data/orbit/frames")
    ap.add_argument("--detector", default="unet", choices=["unet", "yolo", "hough", "truth"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", type=Path, help="varsayılan: docs/step3_3_identify[_<dedektör>].png")
    args = ap.parse_args()
    if args.fig is None:     # README görseli U-Net; diğerleri ayrı dosyaya
        suffix = "" if args.detector == "unet" else f"_{args.detector}"
        args.fig = ROOT / f"docs/step3_3_identify{suffix}.png"

    frames = []
    for p in sorted((args.frames / "meta").glob("*.json")):
        m = json.load(open(p))
        m["stem"] = p.stem
        m.pop("label", None)
        frames.append(m)
    print(f"{len(frames)} kare | dedektör: {args.detector}", flush=True)

    t0 = _time.time()
    fn = {"truth": lambda f, _: detect_truth(f), "hough": detect_hough,
          "yolo": detect_yolo, "unet": detect_unet}[args.detector]
    dets = fn(frames, args.frames)
    truth = detect_truth(frames)
    print(f"Tespit: {sum(map(len, dets.values()))} iz ({_time.time() - t0:.0f} s)", flush=True)

    cfg = core.load_config()
    sats, ts = core.load_satellites(cfg)
    eph, obs = core.ephemeris(cfg), core.observer(cfg)
    cand_cache, t0 = {}, _time.time()
    for i, m in enumerate(frames):
        cand_cache[m["stem"]] = candidates_for_frame(m, sats, obs, eph, ts)
        if i % 20 == 0:
            print(f"  adaylar: {i + 1}/{len(frames)} kare ({_time.time() - t0:.0f} s)", flush=True)
    nc = [len(c[0]) for c in cand_cache.values()]
    print(f"Aday sayısı / kare: medyan {np.median(nc):.0f}, maks {max(nc)}", flush=True)

    # Ana sonuç: hatasız
    names = {args.detector: dets} if args.detector == "truth" else {args.detector: dets, "kusursuz dedektör": truth}
    print("\nHatasız (δt = 0, yönelim hatası 0):")
    print(f"  {'dedektör':20s} {'görünür iz':>10s} {'iz bulundu':>10s} {'doğru ID':>9s} {'yanlış ID':>9s} "
          f"{'ID yok':>7s} {'ID doğr.':>8s} {'uçtan uca':>9s} {'yanlış alarm':>12s}")
    for name, D in names.items():
        st, det = run(frames, D, cand_cache, keep=True)
        print(f"  {name:20s} {st['gt']:10d} {st['det_on_gt']:10d} {st['id_ok']:9d} {st['id_wrong']:9d} "
              f"{st['id_none']:7d} {st['id_acc']:8.3f} {st['end2end']:9.3f} "
              f"{st['det_false']:5d} ({st['false_with_id']} ID'li)")
        for d in det:
            if d["truth"] is not None and d["got"] != d["truth"]:
                print(f"    hata: {d['stem']} gerçek {d['truth']} -> bulunan {d['got']} "
                      f"(maliyet {d['cost']:.2f}, ikinci {d['second']:.2f}, {d['n_cand']} aday)")

    # Dayanıklılık taramaları
    sweeps = {"dt": {}, "perr": {}}
    for name, D in names.items():
        sweeps["dt"][name] = [run(frames, D, cand_cache, dt=dt, seed=args.seed)[0] for dt in TIME_OFFSETS]
        sweeps["perr"][name] = [run(frames, D, cand_cache, perr=pe, seed=args.seed)[0] for pe in POINTING_ERRORS]
    for key, xs, unit in (("dt", TIME_OFFSETS, "s"), ("perr", POINTING_ERRORS, "″")):
        print(f"\nKimlik doğruluğu — {'zaman kayması' if key == 'dt' else 'yönelim hatası'}:")
        print("  " + f"{'':20s}" + "".join(f"{x:>8g}{unit}" for x in xs))
        for name, res in sweeps[key].items():
            print("  " + f"{name:20s}" + "".join(f"{r['id_acc']:9.3f}" for r in res))

    out = ROOT / f"results/identify_{args.detector}.json"
    json.dump({"detector": args.detector, "frames": len(frames),
               "no_error": {n: run(frames, D, cand_cache)[0] for n, D in names.items()},
               "time_offsets_s": TIME_OFFSETS, "pointing_errors_arcsec": POINTING_ERRORS,
               "sweeps": sweeps}, open(out, "w"), indent=1)
    plot(args.fig, frames, args.frames, dets, cand_cache, sweeps,
         {"unet": "U-Net", "yolo": "YOLO", "hough": "Hough", "truth": "gerçek"}[args.detector])
    print(f"\nSonuç: {out}\nGörsel: {args.fig}")


if __name__ == "__main__":
    main()
