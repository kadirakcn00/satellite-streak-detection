"""
Adım 3.1 — Belirli bir anda gökyüzünde hangi uydular görünür?

İki panel:
    1. Gökyüzü haritası (alt-az): merkez = başucu, kenar = ufuk. Görünür
       uydular takımyıldızına göre renkli; gölgedekiler gri.
    2. Gece boyunca görünür uydu sayısı: alacakaranlıkta tepe yapar, gece
       yarısı alçak yörüngedekiler Dünya'nın gölgesine girer.

Kullanım (.venv içinde):
    .venv/bin/python orbit/sky_map.py                          # bugün 18:30 yerel saat
    .venv/bin/python orbit/sky_map.py --time 2026-12-08T15:30  # UTC
"""

import argparse
import json
import sys
import time as _time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import core  # noqa: E402

COLORS = {"Starlink": "#4dd2ff", "OneWeb": "#ffd24d", "Diğer LEO": "#66ff66",
          "MEO (GPS vb.)": "#ff9933", "GEO kuşağı": "#ff4d4d"}


def orbit_group(name, period_min):
    """
    Yörünge sınıfı (periyoda göre):
      LEO  (alçak, < ~2 saat): Starlink, OneWeb... gökyüzünde hızlı, uzun izler
      MEO  (orta, ~12 saat): GPS, Galileo...
      GEO  (yer-durağan, ~24 saat): Dünya ile birlikte döner, gökyüzünde sabit
    """
    if period_min > 1200:
        return "GEO kuşağı"
    if period_min > 225:
        return "MEO (GPS vb.)"
    g = core.constellation(name)
    return g if g in ("Starlink", "OneWeb") else "Diğer LEO"


def night_curve(sats, obs, eph, ts, cfg, start, end, step_min=10):
    """[start, end] arasında her step_min dakikada görünür uydu sayısı (LEO / yüksek ayrı)."""
    n = int((end - start).total_seconds() / 60 / step_min) + 1
    dts = [start + timedelta(minutes=step_min * i) for i in range(n)]
    t = ts.from_datetimes(dts)
    sun_alt = core.sun_altitude(eph, obs, t)
    v = cfg["visibility"]
    dark = sun_alt <= v["max_sun_altitude_deg"]
    leo, high = np.zeros(n, int), np.zeros(n, int)
    t0 = _time.time()
    for k, s in enumerate(sats):
        alt = (s - obs).at(t).altaz()[0].degrees
        ok = (alt >= v["min_altitude_deg"]) & dark
        if ok.any():                      # pahalı gölge hesabını yalnız gerekirse yap
            ok &= s.at(t).is_sunlit(eph)
            if core.rough_period_min(s) < 225:
                leo += ok
            else:
                high += ok
        if k % 2000 == 0:
            print(f"  gece eğrisi: {k}/{len(sats)} uydu ({_time.time() - t0:.0f} s)", flush=True)
    return dts, leo, high, sun_alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", help="UTC, ör. 2026-12-08T15:30 (varsayılan: bugün 18:30 yerel)")
    ap.add_argument("--refresh", action="store_true", help="TLE önbelleğini yenile")
    ap.add_argument("--out", type=Path, default=Path("docs/step3_1_sky_map.png"))
    args = ap.parse_args()

    cfg = core.load_config()
    tz = timezone(timedelta(hours=cfg["timezone_offset_h"]))
    if args.time:
        when = datetime.fromisoformat(args.time).replace(tzinfo=timezone.utc)
    else:
        today = datetime.now(tz).date()
        when = datetime(today.year, today.month, today.day, 18, 30, tzinfo=tz).astimezone(timezone.utc)

    sats, ts = core.load_satellites(cfg, refresh=args.refresh)
    eph = core.ephemeris(cfg)
    obs = core.observer(cfg)
    t = ts.from_datetime(when)
    print(f"Katalog: {len(sats)} uydu | an: {when.astimezone(tz):%Y-%m-%d %H:%M} yerel")

    sun_alt = float(core.sun_altitude(eph, obs, t))
    t0 = _time.time()
    above = core.sky_snapshot(sats, obs, t, eph, min_alt=0.0)
    vis = core.visible(above, cfg, sun_alt)
    print(f"Güneş yüksekliği {sun_alt:.1f}° | ufkun üstünde {len(above)} | "
          f"aydınlık {sum(s.sunlit for s in above)} | görünür {len(vis)} ({_time.time() - t0:.0f} s)")
    period0 = {sat.model.satnum: core.rough_period_min(sat) for sat in sats}
    by_group = Counter(orbit_group(s.name, period0[s.norad]) for s in vis)
    print("Görünürler: " + ", ".join(f"{k} {v}" for k, v in by_group.most_common()))
    for s in sorted(vis, key=lambda s: s.range_km)[:8]:
        print(f"  {s.name:28s} NORAD {s.norad:6d} | yükseklik {s.alt_deg:5.1f}° "
              f"azimut {s.az_deg:5.1f}° | uzaklık {s.range_km:6.0f} km")

    # Gece penceresi: o akşam 16:00'dan ertesi sabah 08:00'e (yerel)
    day = when.astimezone(tz).date()
    start = datetime(day.year, day.month, day.day, 16, 0, tzinfo=tz)
    dts, leo, high, sun_curve = night_curve(sats, obs, eph, ts, cfg, start, start + timedelta(hours=16))
    period = {sat.model.satnum: core.rough_period_min(sat) for sat in sats}

    # ---- Görsel ----
    fig = plt.figure(figsize=(14, 6.2))
    ax = fig.add_subplot(1, 2, 1, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    vis_ids = {s.norad for s in vis}
    shadow = [s for s in above if s.norad not in vis_ids]
    ax.scatter(np.radians([s.az_deg for s in shadow]), [90 - s.alt_deg for s in shadow],
               s=3, c="#555555", label=f"gölgede / çok alçak ({len(shadow)})")
    for g, col in COLORS.items():
        pts = [s for s in vis if orbit_group(s.name, period[s.norad]) == g]
        if pts:
            ax.scatter(np.radians([s.az_deg for s in pts]), [90 - s.alt_deg for s in pts],
                       s=10, c=col, label=f"{g} ({len(pts)})")
    ax.set_ylim(0, 90)
    ax.set_yticks([15, 30, 60, 90])
    ax.set_yticklabels(["75°", "60°", "30°", "ufuk"], fontsize=8)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["K", "D", "G", "B"])
    ax.set_facecolor("#0b0b1a")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.25, -0.12), fontsize=8)
    ax.set_title(f"{when.astimezone(tz):%d %b %Y %H:%M} yerel · Güneş {sun_alt:.0f}°\n"
                 f"{len(vis)} görünür uydu (ufkun ≥{cfg['visibility']['min_altitude_deg']}° üstü, "
                 f"aydınlık)", fontsize=10)

    ax2 = fig.add_subplot(1, 2, 2)
    local = [d.astimezone(tz) for d in dts]
    ax2.plot(local, leo, "-", c="#4dd2ff", lw=2, label="LEO (alçak yörünge)")
    ax2.plot(local, high, "-", c="#ff4d4d", lw=2, label="MEO + GEO (yüksek yörünge)")
    ax2.axvline(when.astimezone(tz), c="#ff4d4d", ls="--", lw=1, label="haritadaki an")
    ax2.set_ylabel("görünür uydu sayısı")
    ax2.set_xlabel("yerel saat")
    ax2b = ax2.twinx()
    ax2b.plot(local, sun_curve, ":", c="#ffaa00", lw=1.2, label="Güneş yüksekliği")
    ax2b.axhline(0, c="#ffaa00", lw=0.5, alpha=0.5)
    ax2b.set_ylabel("Güneş yüksekliği (°)", color="#cc8800")
    ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M", tz=tz))
    ax2.set_title("Gece boyunca görünür uydu sayısı\n"
                  "LEO alacakaranlıkta tepe yapar, gece yarısı Dünya'nın gölgesine girer", fontsize=10)
    ax2.grid(alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.suptitle(f"Adım 3.1 — gerçek TLE kataloğu ({len(sats)} aktif uydu) ile görünürlük",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.parent.mkdir(exist_ok=True)
    fig.savefig(args.out, dpi=100)
    print(f"Görsel: {args.out}")

    snap = Path(cfg["tle"]["cache_dir"]) / "snapshot.json"
    json.dump({"time_utc": when.isoformat(), "sun_alt_deg": sun_alt,
               "visible": [s.__dict__ for s in vis]}, open(snap, "w"), indent=1)
    print(f"Anlık görüntü: {snap}")


if __name__ == "__main__":
    main()
