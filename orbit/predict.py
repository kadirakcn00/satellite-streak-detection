"""
Adım 3.4 — Kimliği bulunan uydunun sonraki konumu.

Soru: 3.3'te izi bulup uyduyu tanıdık. Teleskobu uydunun önümüzdeki
saniyelerde/dakikalarda olacağı yere çevirebilir miyiz? (Adım 5'te montür
bu tahmini takip edecek.)

Üç yöntem:
    1. Doğrusal uzatma: uydunun gökteki anlık açısal hızını sabit kabul edip
       büyük daire boyunca uzatmak. Yörünge bilgisi yok. (En iyi durum:
       anlık hızı kusursuz bildiğimizi varsayıyoruz, ör. iki ardışık kareden.)
    2. TLE + SGP4: katalog yörüngesiyle hesaplamak.
    3. TLE + gözlem düzeltmesi: izin uç noktaları deklanşörün açılıp kapandığı
       anlarda uydunun nerede olduğunu söyler. Beklenen izle karşılaştırıp
       TLE'nin iz boyu (zaman) hatasını tahmin edip düzeltiriz.

Gerçekçi TLE hatası: 3.2 kareleri katalog TLE'siyle birebir üretildi, yani
"gerçek" yörünge = katalog. Katalog TLE'sinin eskimiş olduğunu taklit etmek
için tahmin edicinin kullandığı yörüngeyi iz boyunca kaydırıyoruz:
    P(t) = S(t + ε),   ε = N(0, σ) / v,   σ = 1 km + 2 km/gün × TLE yaşı
(S gerçek, v yörünge hızı). LEO'da baskın TLE hatası iz boyudur; dik hata
burada ihmal edildi.

Kullanım (.venv içinde, 3.2 kareleri hazır olmalı):
    .venv/bin/python orbit/predict.py
    .venv/bin/python orbit/predict.py --detector truth
İlk çalıştırmada tespit + kimlik (3.3) yapılıp önbelleğe yazılır
(data/orbit/identified_<dedektör>.json); sonrakiler hızlıdır.
"""

import argparse
import json
import sys
import time as _time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "orbit"))
import core  # noqa: E402
import identify as idf  # noqa: E402

HORIZONS_S = [10, 30, 60, 120, 300, 600]      # pozlama ortasından itibaren
TLE_AGES_DAYS = [1, 3, 7]
MAIN_AGE = 3                                   # ana tablo/grafik için
SIGMA0_KM, SIGMA_RATE_KM_DAY = 1.0, 2.0        # iz boyu TLE hatası modeli (varsayım)
EDGE_PX = 8.0                                  # uç noktası kenara bu kadar yakınsa "kesik"
METHODS = {"lin": "doğrusal uzatma", "tle": "TLE + SGP4", "fix": "TLE + gözlem düzeltmesi"}
COLORS = {"lin": "#999999", "tle": "#ff9933", "fix": "#2b9bd8"}


# --------------------------------------------------------------------------
def unit(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def sep_arcsec(u, v):
    return np.degrees(np.arccos(np.clip(np.sum(u * v, -1), -1, 1))) * 3600


def great_circle_extrapolate(u0, u1, dt1, h):
    """u0 -> u1 (dt1 saniye) hareketini sabit açısal hızla h saniyeye uzat."""
    axis = np.cross(u0, u1)
    axis /= np.linalg.norm(axis)
    rate = np.arccos(np.clip(u0 @ u1, -1, 1)) / dt1
    th = rate * np.asarray(h, float)[:, None]
    # Rodrigues dönüşümü (u0 ⟂ eksen)
    return u0 * np.cos(th) + np.cross(axis, u0) * np.sin(th)


def radec_at(sat, obs, ts, t_start, rel_s):
    t = ts.tt_jd(t_start.tt + np.asarray(rel_s, float) / 86400)
    topo = (sat - obs).at(t)
    ra, dec, _ = topo.radec()
    alt = topo.altaz()[0].degrees
    return ra.hours * 15, dec.degrees, alt


def estimate_offset(det, exp_seg, T, size):
    """
    İz boyu zaman hatası tahmini ε̂ (s). Beklenen iz (hatalı TLE ile) e0->e1,
    pozlama başı -> sonu; u = hareket yönü. Tespitin iki ucunu u boyunca
    sıralayınca geride kalan uç pozlama BAŞI, ilerideki SONU olur (yön bilgisi
    TLE'den gelir, tespitten değil). Görüntü içinde kalan (kenara değmeyen)
    her uç için beklenen karşılığıyla farkı ölçeriz.
    Döner: ε̂ ya da None (iki uç da kenardaysa: iz boyu bilgi yok).
    """
    e0, e1 = np.asarray(exp_seg[0], float), np.asarray(exp_seg[1], float)
    el = np.hypot(*(e1 - e0))
    if el < 1e-3:
        return None
    u = (e1 - e0) / el
    w = el / T                                         # px / s
    pts = sorted([np.asarray(det["start"], float), np.asarray(det["end"], float)],
                 key=lambda p: (p - e0) @ u)
    offs = []
    for p, ref in zip(pts, (0.0, el)):                 # (baş, 0), (son, el)
        if min(p[0], p[1], size - p[0], size - p[1]) < EDGE_PX:
            continue                                   # kenarda: gerçek uç değil
        offs.append((p - e0) @ u - ref)
    if not offs:
        return None
    # P(t) = S(t + ε) -> gerçek iz, beklenenin ε·w kadar gerisinde
    return -float(np.mean(offs)) / w


# --------------------------------------------------------------------------
def identified_trails(frames, args, sats, obs, eph, ts):
    """3.3 boru hattı: tespit + kimlik. Önbellekli."""
    cache = ROOT / f"data/orbit/identified_{args.detector}.json"
    if cache.exists() and not args.refresh:
        return json.load(open(cache))
    fn = {"truth": lambda f, _: idf.detect_truth(f), "hough": idf.detect_hough,
          "yolo": idf.detect_yolo, "unet": idf.detect_unet}[args.detector]
    dets = fn(frames, args.frames)
    out, t0 = [], _time.time()
    for i, m in enumerate(frames):
        D = dets.get(m["stem"], [])
        if not D:
            continue
        cands, offs = idf.candidates_for_frame(m, sats, obs, eph, ts)
        exps = idf.expected_segments(cands, offs, 0.0, 1, m["pointing"]["ra_deg"],
                                     m["pointing"]["dec_deg"], m["camera"])
        assign, _, _ = idf.identify(D, exps)
        gts = [s for s in m["satellites"] if idf.visible_gt(s)]
        gm = idf.ev.match_image(D, [{"start": g["visible"]["start"], "end": g["visible"]["end"]}
                                    for g in gts])
        for j, d in enumerate(D):
            if assign[j] is None:
                continue
            out.append({"stem": m["stem"], "det": {"start": list(map(float, d["start"])),
                                                   "end": list(map(float, d["end"]))},
                        "norad": cands[assign[j]]["norad"], "name": cands[assign[j]]["name"],
                        "truth_norad": gts[gm[j]]["norad"] if gm[j] is not None else None})
        if i % 20 == 0:
            print(f"  tespit + kimlik: {i + 1}/{len(frames)} kare ({_time.time() - t0:.0f} s)", flush=True)
    json.dump(out, open(cache, "w"), indent=1, ensure_ascii=False)
    return out


def predict_trail(tr, meta, sat, obs, ts, rng, cfg):
    T = meta["exposure_s"]
    cam = meta["camera"]
    t_start = ts.from_datetime(datetime.fromisoformat(meta["time_start_utc"].replace("Z", "+00:00")))
    mid = 0.5 * T
    H = np.array(HORIZONS_S, float)
    v_kms = float(np.linalg.norm(sat.at(ts.tt_jd(t_start.tt)).velocity.km_per_s))

    # Gerçek konumlar + doğrusal uzatma (gerçek anlık hızdan)
    ra, dec, alt = radec_at(sat, obs, ts, t_start, np.concatenate([[mid, mid + 1.0], mid + H]))
    u_true = unit(ra[2:], dec[2:])
    u_lin = great_circle_extrapolate(unit(ra[0], dec[0]), unit(ra[1], dec[1]), 1.0, H)
    trackable = alt[2:] >= cfg["visibility"]["min_altitude_deg"]
    res = {"lin": sep_arcsec(u_lin, u_true), "trackable": trackable, "by_age": {},
           "omega_deg_s": float(np.degrees(np.arccos(np.clip(unit(ra[0], dec[0]) @ unit(ra[1], dec[1]),
                                                              -1, 1))))}
    for age in TLE_AGES_DAYS:
        sigma_km = SIGMA0_KM + SIGMA_RATE_KM_DAY * age
        eps = float(rng.normal(0, sigma_km)) / v_kms
        # Hatalı TLE'nin bu pozlama için beklediği iz -> ε̂
        r_e, d_e, _ = radec_at(sat, obs, ts, t_start, [eps, eps + T])
        x, y = core.sky_to_pixel(r_e, d_e, meta["pointing"]["ra_deg"], meta["pointing"]["dec_deg"], cam)
        eps_hat = estimate_offset(tr["det"], ((x[0], y[0]), (x[1], y[1])), T, cam["size_px"])
        corr = eps - (eps_hat if eps_hat is not None else 0.0)
        r1, d1, _ = radec_at(sat, obs, ts, t_start, np.concatenate([mid + H + eps, mid + H + corr]))
        n = len(H)
        res["by_age"][age] = {"tle": sep_arcsec(unit(r1[:n], d1[:n]), u_true),
                              "fix": sep_arcsec(unit(r1[n:], d1[n:]), u_true),
                              "eps": eps, "eps_hat": eps_hat, "along_km": eps * v_kms}
    return res


# --------------------------------------------------------------------------
def summarize(results, age, fov_r):
    """Her yöntem ve ufuk için medyan / %90 hata ve kadrajda kalma oranı (izlenebilir olanlarda)."""
    out = {}
    for k in METHODS:
        med, p90, hit, n = [], [], [], []
        for hi in range(len(HORIZONS_S)):
            e = np.array([(r["lin"] if k == "lin" else r["by_age"][age][k])[hi]
                          for r in results if r["trackable"][hi]])
            n.append(len(e))
            med.append(float(np.median(e)) if len(e) else np.nan)
            p90.append(float(np.percentile(e, 90)) if len(e) else np.nan)
            hit.append(float(np.mean(e <= fov_r)) if len(e) else np.nan)
        out[k] = {"median_arcsec": med, "p90_arcsec": p90, "in_fov": hit, "n": n}
    return out


def fmt_err(a):
    return f"{a:7.0f}″" if a < 3600 else f"{a / 3600:6.1f}° "


def plot(path, results, trails, frames_by_stem, sats_by_norad, obs, ts, summ, fov_r, rng):
    fig = plt.figure(figsize=(17, 6.6))
    H = HORIZONS_S
    hlabels = ["10 s", "30 s", "1 dk", "2 dk", "5 dk", "10 dk"]
    # 1) medyan hata
    ax = fig.add_subplot(1, 3, 1)
    for k, name in METHODS.items():
        ax.plot(H, summ[k]["median_arcsec"], "o-", c=COLORS[k], lw=2, label=name)
        ax.fill_between(H, summ[k]["median_arcsec"], summ[k]["p90_arcsec"],
                        color=COLORS[k], alpha=0.12)
    ax.axhline(fov_r, c="k", ls="--", lw=1)
    ax.text(H[0], fov_r * 1.15, "görüş alanı yarıçapı (0.36°)", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(H)
    ax.set_xticklabels(hlabels)
    ax.set_ylabel("tahmin hatası (″) — çizgi: medyan, gölge: medyan → %90")
    ax.set_title(f"Konum tahmin hatası (TLE yaşı {MAIN_AGE} gün)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    # 2) kadrajda kalma
    ax = fig.add_subplot(1, 3, 2)
    for k, name in METHODS.items():
        ax.plot(H, [100 * x for x in summ[k]["in_fov"]], "o-", c=COLORS[k], lw=2, label=name)
    ax.set_xscale("log")
    ax.set_xticks(H)
    ax.set_xticklabels(hlabels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("uydu görüş alanında kalan tahmin (%)")
    ax.set_title("Teleskop tahmine dönerse uydu kadrajda mı?", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    # 3) örnek: 1 dk sonra teleskop tahmine dönünce kadrajda ne var? (gerçek konum merkezde)
    ax = fig.add_subplot(1, 3, 3)
    j60 = HORIZONS_S.index(60)
    ok = [i for i, r in enumerate(results) if r["trackable"][j60] and r["by_age"][MAIN_AGE]["eps_hat"] is not None
          and 500 < r["by_age"][MAIN_AGE]["tle"][j60] < 1800]
    i_ex = min(ok or range(len(results)), key=lambda i: abs(results[i]["omega_deg_s"] - 0.3))
    tr, r = trails[i_ex], results[i_ex]
    meta = frames_by_stem[tr["stem"]]
    sat = sats_by_norad[tr["norad"]]
    t_start = ts.from_datetime(datetime.fromisoformat(meta["time_start_utc"].replace("Z", "+00:00")))
    mid, h = 0.5 * meta["exposure_s"], 60.0
    b = r["by_age"][MAIN_AGE]
    ra, dec, _ = radec_at(sat, obs, ts, t_start, [mid, mid + 1, mid + h, mid + h + b["eps"],
                                                   mid + h + b["eps"] - b["eps_hat"]])
    ra0, dec0 = ra[2], dec[2]                                     # gerçek konum = merkez
    u = great_circle_extrapolate(unit(ra[0], dec[0]), unit(ra[1], dec[1]), 1.0, [h])[0]
    pts = {"tle": (ra[3], dec[3]), "fix": (ra[4], dec[4]),
           "lin": (np.degrees(np.arctan2(u[1], u[0])) % 360, np.degrees(np.arcsin(u[2])))}
    half = meta["camera"]["size_px"] * meta["camera"]["pixel_scale_arcsec"] / 3600 / 2
    # uydunun 60 s civarındaki yolu (±3 s)
    rr, dd, _ = radec_at(sat, obs, ts, t_start, mid + h + np.linspace(-3, 3, 13))
    px, py = core.gnomonic(rr, dd, ra0, dec0)
    ax.plot(-px, py, "-", c="k", lw=1, alpha=0.5, label="uydunun yolu (±3 s)")
    ax.plot(0, 0, "*", c="k", ms=14, label="gerçek konum (60 s sonra)")
    lim = 1.0
    for k in ("tle", "fix", "lin"):
        x, y = core.gnomonic(*pts[k], ra0, dec0)
        x, y = -float(x), float(y)
        err = r["lin"][j60] if k == "lin" else b[k][j60]
        lab = f"{METHODS[k]}: {fmt_err(err).strip()}"
        if max(abs(x), abs(y)) < lim:
            ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, fill=False,
                                       ec=COLORS[k], lw=2, ls="-" if k == "fix" else "--"))
            ax.plot(x, y, "+", c=COLORS[k], ms=10, mew=2, label=lab + " (kare = kadraj)")
        else:                                                     # panel dışında: ok ile göster
            d = np.array([x, y]) / np.hypot(x, y)
            ax.annotate("", xy=d * lim * 0.95, xytext=d * lim * 0.6,
                        arrowprops=dict(arrowstyle="->", color=COLORS[k], lw=2))
            ax.plot([], [], "->", c=COLORS[k], label=lab + " (panel dışında)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("doğu ← (°)")
    ax.set_ylabel("kuzey (°)")
    ax.set_title(f"Örnek: {tr['name']} ({r['omega_deg_s']:.2f}°/s), 1 dk sonra kadraj\n"
                 f"TLE {MAIN_AGE} gün, iz boyu hata {b['along_km']:+.1f} km", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.suptitle(f"Adım 3.4 — kimliği bulunan {len(results)} uydu için sonraki konum tahmini", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")   # alttaki lejant kesilmesin
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, default=ROOT / "data/orbit/frames")
    ap.add_argument("--detector", default="unet", choices=["unet", "yolo", "hough", "truth"])
    ap.add_argument("--refresh", action="store_true", help="tespit + kimlik önbelleğini yeniden üret")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", type=Path, default=ROOT / "docs/step3_4_predict.png")
    args = ap.parse_args()

    frames = []
    for p in sorted((args.frames / "meta").glob("*.json")):
        m = json.load(open(p))
        m["stem"] = p.stem
        m.pop("label", None)
        frames.append(m)
    by_stem = {m["stem"]: m for m in frames}
    cfg = core.load_config()
    sats, ts = core.load_satellites(cfg)
    eph, obs = core.ephemeris(cfg), core.observer(cfg)
    by_norad = {int(s.model.satnum): s for s in sats}

    trails = identified_trails(frames, args, sats, obs, eph, ts)
    wrong = sum(t["truth_norad"] is not None and t["truth_norad"] != t["norad"] for t in trails)
    print(f"{len(trails)} kimliği bulunmuş iz ({args.detector}; yanlış kimlik {wrong})", flush=True)

    rng = np.random.default_rng(args.seed)
    results = [predict_trail(t, by_stem[t["stem"]], by_norad[t["norad"]], obs, ts, rng, cfg) for t in trails]
    fov_r = cfg["camera"]["size_px"] * cfg["camera"]["pixel_scale_arcsec"] / 2   # ″

    # ε̂ doğruluğu
    for age in TLE_AGES_DAYS:
        have = [r["by_age"][age] for r in results if r["by_age"][age]["eps_hat"] is not None]
        err = np.abs([h["eps_hat"] - h["eps"] for h in have])
        print(f"TLE yaşı {age} gün: iz boyu hata medyan {np.median(np.abs([r['by_age'][age]['along_km'] for r in results])):.1f} km "
              f"(|ε| medyan {np.median(np.abs([r['by_age'][age]['eps'] for r in results])):.2f} s) | "
              f"uç noktası görünen iz {len(have)}/{len(results)} | |ε̂ − ε| medyan {np.median(err) * 1000:.1f} ms")

    summ_all = {age: summarize(results, age, fov_r) for age in TLE_AGES_DAYS}
    summ = summ_all[MAIN_AGE]
    hl = ["10 s", "30 s", "1 dk", "2 dk", "5 dk", "10 dk"]
    print(f"\nMedyan tahmin hatası (TLE yaşı {MAIN_AGE} gün) — görüş alanı yarıçapı {fov_r:.0f}″:")
    print(f"  {'':26s}" + "".join(f"{h:>9s}" for h in hl))
    print(f"  {'izlenebilir iz sayısı':26s}" + "".join(f"{n:9d}" for n in summ['lin']['n']))
    for k, name in METHODS.items():
        print(f"  {name:26s}" + "".join(f"{fmt_err(x):>9s}" for x in summ[k]["median_arcsec"]))
    print(f"\nGörüş alanında kalan tahmin (%):")
    for k, name in METHODS.items():
        print(f"  {name:26s}" + "".join(f"{100 * x:8.0f}%" for x in summ[k]["in_fov"]))
    print(f"\nTLE yaşının etkisi — 5 dk sonrası medyan hata:")
    i5 = HORIZONS_S.index(300)
    for age in TLE_AGES_DAYS:
        s = summ_all[age]
        print(f"  {age} gün: TLE {fmt_err(s['tle']['median_arcsec'][i5])}  |  "
              f"TLE + düzeltme {fmt_err(s['fix']['median_arcsec'][i5])}")

    out = ROOT / f"results/predict_{args.detector}.json"
    json.dump({"detector": args.detector, "n_trails": len(results), "wrong_id": wrong,
               "horizons_s": HORIZONS_S, "fov_radius_arcsec": fov_r,
               "tle_error_model": {"sigma0_km": SIGMA0_KM, "rate_km_per_day": SIGMA_RATE_KM_DAY},
               "summary_by_age": summ_all}, open(out, "w"), indent=1)
    plot(args.fig, results, trails, by_stem, by_norad, obs, ts, summ, fov_r, rng)
    print(f"\nSonuç: {out}\nGörsel: {args.fig}")


if __name__ == "__main__":
    main()
