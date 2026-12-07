"""
Adım 3.2 — Gerçek uydu geçişlerinden sentetik görüntü.

Her kare için:
    1. O anda görünür uydulardan birini hedef seç (LEO / MEO / GEO karışık).
    2. Teleskobu hedefin pozlama ortasındaki konumuna (küçük rastgele kaymayla)
       yönelt. Teleskop yıldızları takip eder: yönelim RA/Dec'te sabit.
    3. Görüş alanının yakınındaki TÜM katalog uydularını pozlama boyunca SGP4
       ile hesapla, gnomonik izdüşümle piksele çevir -> gerçek iz uçları.
       (Hedef dışında tesadüfen geçen uydular da görüntüye girer.)
    4. Uzaklık ve açısal hızdan izin parlaklığını (SNR) hesapla.
    5. Adım 1'in render'ı ile görüntüyü üret: yıldızlar, gürültü, kozmik ışın...
       Uydu izleri artık rastgele değil, gerçek yörüngelerden geliyor.

Çıktı (git dışı): data/orbit/frames/{raw,images,meta}/frame_XXX.*
    meta JSON = 3.3'ün "doğru cevabı": her izin NORAD numarası + piksel uçları,
    ayrıca karenin zamanı ve yönelimi (eşleştirme için gerekli tek bilgi).
Görsel: docs/step3_2_real_passes.png

Kullanım (.venv içinde):
    .venv/bin/python orbit/real_passes.py                    # bugün 18:30 yerel, 24 kare
    .venv/bin/python orbit/real_passes.py --time 2026-12-08T15:30 --n 40
"""

import argparse
import json
import sys
import time as _time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "orbit"))
sys.path.insert(0, str(ROOT / "sim"))
import core  # noqa: E402
import sky_sim  # noqa: E402
from sky_map import orbit_group  # noqa: E402

N_SAMPLES = 11            # pozlama boyunca SGP4 örnek sayısı
SEARCH_RADIUS_DEG = 2.5   # görüş alanı (0.36° yarıçap) + en hızlı LEO'nun 1 sn'de gittiği yol
# MEO/GEO 2 sn'lik pozlamada görünmez (SNR < 1) ama yine de az sayıda dursun:
# 3.3'te "görünmesi beklenmeyen" uydular olarak eşleştirmeyi zorlarlar
GROUP_WEIGHTS = {"LEO": 0.8, "MEO": 0.1, "GEO": 0.1}
GROUP_COLORS = {"Starlink": "#4dd2ff", "OneWeb": "#ffd24d", "Diğer LEO": "#66ff66",
                "MEO (GPS vb.)": "#ff9933", "GEO kuşağı": "#ff4d4d"}


def coarse_group(g):
    return "GEO" if g.startswith("GEO") else "MEO" if g.startswith("MEO") else "LEO"


def trail_snr(range_km, omega_arcsec_s, cfg_sim, cfg):
    """
    Kaba parlaklık modeli -> piksel başına tepe SNR.
    Uydu iz boyunca her pikselde pixscale/omega saniye kalır; o sürede biriken
    elektronlar PSF ile dik yönde yayılır (1B Gauss tepesi = toplam / (√(2π) σ)).
    Neredeyse duran uydu (GEO) için üst sınır: nokta kaynak tepesi.
    """
    b, cam = cfg["brightness"], cfg["camera"]
    mag = b["std_mag"] + 5 * np.log10(range_km / 1000.0)
    flux = 10 ** (-0.4 * (mag - b["zero_point"]))                 # e-/s
    sigma = sky_sim.fwhm_to_sigma(cfg_sim.psf_fwhm)
    dt_pix = cam["pixel_scale_arcsec"] / max(omega_arcsec_s, 1e-6)
    peak_trail = flux * min(dt_pix, cam["exposure_s"]) / (np.sqrt(2 * np.pi) * sigma)
    peak_point = flux * cam["exposure_s"] / (2 * np.pi * sigma**2)
    peak = min(peak_trail, peak_point)
    return float(min(peak / sky_sim.sky_noise(cfg_sim), b["snr_max"])), float(mag)


def snapshot_above(sats, obs, t):
    """Ufkun üstündeki uydular: indeks, yükseklik, RA/Dec (derece), uzaklık."""
    rows = []
    for i, s in enumerate(sats):
        topo = (s - obs).at(t)
        alt, _, dist = topo.altaz()
        if alt.degrees < 0:
            continue
        ra, dec, _ = topo.radec()
        rows.append((i, alt.degrees, ra.hours * 15.0, dec.degrees, dist.km))
    return np.array(rows)


def make_frame(k, t_start, sats, obs, eph, ts, cfg, ranges, period, rng, distractors):
    cam = cfg["camera"]
    T = cam["exposure_s"]
    t_mid = ts.tt_jd(t_start.tt + 0.5 * T / 86400.0)
    sun_alt = float(core.sun_altitude(eph, obs, t_mid))
    above = snapshot_above(sats, obs, t_mid)

    # --- hedef seçimi: görünür (≥ min yükseklik + aydınlık) uydulardan ---
    hi = above[above[:, 1] >= cfg["visibility"]["min_altitude_deg"]]
    groups = {}
    for row in hi:
        s = sats[int(row[0])]
        g = orbit_group(s.name, period[int(row[0])])
        groups.setdefault(coarse_group(g), []).append(row)
    target, tries = None, 0
    avail = [g for g in GROUP_WEIGHTS if groups.get(g)]
    w = np.array([GROUP_WEIGHTS[g] for g in avail])
    while target is None and tries < 50:
        g = rng.choice(avail, p=w / w.sum())
        row = groups[g][rng.integers(len(groups[g]))]
        if sats[int(row[0])].at(t_mid).is_sunlit(eph):
            target = row
        tries += 1
    if target is None:
        return None

    # --- yönelim: hedefin konumu + görüş alanının ±%30'u kadar kayma ---
    off = rng.uniform(-0.3, 0.3, 2) * cam["size_px"] * cam["pixel_scale_arcsec"] / 3600
    dec0 = float(target[3] + off[1])
    ra0 = float((target[2] + off[0] / np.cos(np.radians(dec0))) % 360)

    # --- görüş alanı yakınındaki tüm uydular: pozlama boyunca konum ---
    sep = core.angular_sep_deg(above[:, 2], above[:, 3], ra0, dec0)
    cand = above[sep < SEARCH_RADIUS_DEG]
    t_exp = ts.tt_jd(t_start.tt + np.linspace(0, T, N_SAMPLES) / 86400.0)
    sim_cfg = sky_sim.sample_config(ranges, rng)
    # Rastgele uydu izlerini at (yerlerine gerçekleri koyacağız); meteor/uçak isteğe bağlı
    sim_cfg.streaks = [s for s in sim_cfg.streaks
                       if distractors and s.kind != "satellite_trail"]
    truth, shadowed = [], []
    for row in cand:
        i = int(row[0])
        s = sats[i]
        ra, dec, _ = (s - obs).at(t_exp).radec()
        x, y = core.sky_to_pixel(ra.hours * 15.0, dec.degrees, ra0, dec0, cam)
        p0, p1 = [float(x[0]), float(y[0])], [float(x[-1]), float(y[-1])]
        if sky_sim.clip_segment(p0, p1, cam["size_px"]) is None:
            continue                                   # bu pozlamada kareye girmedi
        g = orbit_group(s.name, period[i])
        info = {"norad": int(s.model.satnum), "name": s.name, "group": g,
                "range_km": round(float(row[4]), 1), "alt_deg": round(float(row[1]), 2)}
        if not s.at(t_mid).is_sunlit(eph):
            shadowed.append(info)                      # gölgede: iz bırakmaz
            continue
        omega = float(core.angular_sep_deg(ra.hours[0] * 15, dec.degrees[0],
                                           ra.hours[-1] * 15, dec.degrees[-1])) / T * 3600
        snr, mag = trail_snr(row[4], omega, sim_cfg, cfg)
        # Eğrilik kontrolü: orta örneğin uç noktaları birleştiren doğruya uzaklığı
        d = np.array(p1) - np.array(p0)
        mid = np.array([x[N_SAMPLES // 2], y[N_SAMPLES // 2]]) - np.array(p0)
        bow = float(abs(d[0] * mid[1] - d[1] * mid[0]) / (np.hypot(*d) + 1e-9))
        info.update({"omega_arcsec_s": round(omega, 1), "mag": round(mag, 2),
                     "snr": round(snr, 2), "full_start": [round(v, 2) for v in p0],
                     "full_end": [round(v, 2) for v in p1], "bow_px": round(bow, 3),
                     "is_target": i == int(target[0])})
        truth.append(info)
        sim_cfg.streaks.append(sky_sim.StreakSpec("satellite_trail", p0, p1, snr))

    image, label, inst_mask, class_mask = sky_sim.render(sim_cfg, rng, seed=k)
    # render'ın "objects" listesi ile truth'u eşle (aynı sıra; sönük/boş maske atlanmış olabilir)
    objs = [o for o in label["objects"] if o["class"] == "satellite_trail"]
    for tr in truth:
        tr["visible"] = None
        for o in objs:
            fs, fe = np.array(tr["full_start"]), np.array(tr["full_end"])
            s_, e_ = sky_sim.clip_segment(fs, fe, cam["size_px"])
            if np.allclose(o["start"], s_, atol=0.02) and np.allclose(o["end"], e_, atol=0.02):
                tr["visible"] = {"start": o["start"], "end": o["end"],
                                 "length_px": o["length_px"], "truncated": o["truncated"]}
    meta = {
        "frame": k,
        "time_start_utc": t_start.utc_iso(places=3),
        "exposure_s": T,
        "pointing": {"ra_deg": round(ra0, 6), "dec_deg": round(dec0, 6)},
        "camera": cam,
        "sun_alt_deg": round(sun_alt, 2),
        "n_candidates_checked": int(len(cand)),
        "satellites": truth,                 # 3.3'ün doğru cevabı
        "in_field_shadowed": shadowed,
        "label": label,                      # Adım 1 formatındaki tam etiket
    }
    return image, meta


def pick_for_figure(frames, n=8, n_high=2):
    """Görsel için: görünür LEO izi olan kareler + örnek olarak birkaç MEO/GEO karesi."""
    def has_leo(m):
        return any(coarse_group(s["group"]) == "LEO" and s["snr"] >= 1 for s in m["satellites"])
    leo = [f for f in frames if has_leo(f[1])]
    high = sorted([f for f in frames if not has_leo(f[1])], key=lambda f: -len(f[1]["satellites"]))
    pick = leo[:n - min(n_high, len(high))]
    pick += high[:n - len(pick)]
    return sorted(pick, key=lambda f: f[1]["frame"])


def save_figure(path, frames, cfg, title):
    frames = pick_for_figure(frames)
    fig, axes = plt.subplots(2, 4, figsize=(16, 9.4))
    size = cfg["camera"]["size_px"]
    for ax in axes.flat:
        ax.axis("off")
    for ax, (img, meta) in zip(axes.flat, frames):
        ax.imshow(sky_sim.stretch(img), cmap="gray", origin="upper")
        lines = []
        for s in meta["satellites"]:
            col = GROUP_COLORS.get(s["group"], "w")
            if s["visible"]:
                (x0, y0), (x1, y1) = s["visible"]["start"], s["visible"]["end"]
                xm = np.clip((x0 + x1) / 2, 40, size - 120)
                ym = np.clip((y0 + y1) / 2 - 14, 20, size - 20)
                ax.text(xm, ym, s["name"], color=col, fontsize=8,
                        bbox=dict(fc="black", alpha=0.6, lw=0, pad=1.5))
            star = "★ " if s["is_target"] else ""
            lines.append(f"{star}{s['name']} · {s['omega_arcsec_s'] / 3600:.2f}°/s · SNR {s['snr']:.1f}")
        t_loc = datetime.fromisoformat(meta["time_start_utc"].replace("Z", "+00:00")) \
            + timedelta(hours=cfg["timezone_offset_h"])
        head = f"{t_loc:%H:%M:%S} · RA {meta['pointing']['ra_deg']:.2f}° Dec {meta['pointing']['dec_deg']:.2f}°"
        more = f" (+{len(lines) - 2} uydu daha)" if len(lines) > 2 else ""
        ax.set_title(head + more + "\n" + "\n".join(lines[:2]), fontsize=8, loc="left")
        ax.set_xlim(0, size)
        ax.set_ylim(size, 0)
    fig.suptitle(title + "\n★ = hedef · MEO/GEO 2 sn'de neredeyse hareketsiz ve SNR < 1: görünmez",
                 fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.86, wspace=0.05, hspace=0.22)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", help="ilk kare, UTC (ör. 2026-12-08T15:30); varsayılan bugün 18:30 yerel")
    ap.add_argument("--n", type=int, default=24, help="kare sayısı")
    ap.add_argument("--spacing", type=float, default=20.0, help="kareler arası saniye")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", action="store_true", help="meteor/uçak da ekle")
    ap.add_argument("--out", type=Path, default=ROOT / "data/orbit/frames")
    ap.add_argument("--fig", type=Path, default=ROOT / "docs/step3_2_real_passes.png")
    args = ap.parse_args()

    cfg = core.load_config()
    tz = timezone(timedelta(hours=cfg["timezone_offset_h"]))
    if args.time:
        when = datetime.fromisoformat(args.time).replace(tzinfo=timezone.utc)
    else:
        d = datetime.now(tz).date()
        when = datetime(d.year, d.month, d.day, 18, 30, tzinfo=tz).astimezone(timezone.utc)

    sats, ts = core.load_satellites(cfg)
    eph = core.ephemeris(cfg)
    obs = core.observer(cfg)
    ranges = sky_sim.load_ranges()
    period = [core.rough_period_min(s) for s in sats]
    for sub in ("raw", "images", "meta"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    print(f"Katalog: {len(sats)} uydu | ilk kare {when.astimezone(tz):%Y-%m-%d %H:%M:%S} yerel | "
          f"{args.n} kare, {args.spacing:.0f} sn arayla", flush=True)

    frames, t0 = [], _time.time()
    for k in range(args.n):
        t_start = ts.from_datetime(when + timedelta(seconds=k * args.spacing))
        rng = np.random.default_rng(args.seed * 100_000 + k)
        res = make_frame(k, t_start, sats, obs, eph, ts, cfg, ranges, period, rng, args.distractors)
        if res is None:
            print(f"  kare {k:3d}: görünür uydu yok (gündüz?) — atlandı", flush=True)
            continue
        img, meta = res
        stem = f"frame_{k:03d}"
        cv2.imwrite(str(args.out / "raw" / f"{stem}.png"), np.round(img).astype(np.uint16))
        cv2.imwrite(str(args.out / "images" / f"{stem}.png"),
                    np.round(sky_sim.stretch(img) * 255).astype(np.uint8))
        json.dump(meta, open(args.out / "meta" / f"{stem}.json", "w"), indent=1, ensure_ascii=False)
        frames.append((img, meta))
        sats_txt = ", ".join(f"{s['name']} ({s['omega_arcsec_s'] / 3600:.2f}°/s, SNR {s['snr']:.1f}, "
                             f"{s['visible']['length_px'] if s['visible'] else 0:.0f} px)"
                             for s in meta["satellites"])
        print(f"  kare {k:3d}: {len(meta['satellites'])} iz [{sats_txt}]"
              f"{' + ' + str(len(meta['in_field_shadowed'])) + ' gölgede' if meta['in_field_shadowed'] else ''}"
              f" ({_time.time() - t0:.0f} s)", flush=True)

    # Özet
    allsat = [s for _, m in frames for s in m["satellites"]]
    extra = sum(not s["is_target"] for s in allsat)
    by_g = {}
    for s in allsat:
        by_g.setdefault(coarse_group(s["group"]), []).append(s)
    print(f"\n{len(frames)} kare, {len(allsat)} iz (hedef dışı tesadüfi geçiş: {extra})")
    for g, lst in by_g.items():
        L = [s["visible"]["length_px"] for s in lst if s["visible"]]
        print(f"  {g}: {len(lst)} iz | açısal hız medyan {np.median([s['omega_arcsec_s'] for s in lst]) / 3600:.3f}°/s"
              f" | SNR medyan {np.median([s['snr'] for s in lst]):.1f}"
              f" | görünen uzunluk medyan {np.median(L) if L else 0:.0f} px"
              f" | eğrilik maks {max(s['bow_px'] for s in lst):.2f} px")
    json.dump([m | {"label": None} for _, m in frames],
              open(args.out / "frames.json", "w"), indent=1, ensure_ascii=False)
    save_figure(args.fig, frames, cfg,
                f"Adım 3.2 — gerçek TLE yörüngelerinden sentetik kareler "
                f"({cfg['camera']['size_px']} px × {cfg['camera']['pixel_scale_arcsec']:.0f}″, "
                f"{cfg['camera']['exposure_s']:.0f} sn pozlama, yıldız takipli)")
    print(f"Kareler: {args.out}\nGörsel: {args.fig}")


if __name__ == "__main__":
    main()
