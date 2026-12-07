"""
Adım 5 — Montür takibi (çevrimdışı deney).

3.3'te kimliği bulunan her uydu için:
    hedef yol  = 3.4'ün tahmini (TLE, isteğe bağlı gözlem düzeltmesiyle), alt-az
    gerçek yol = SGP4 ile gerçek konum
Montür (ros2/src/telescope_mount/telescope_mount/mount_model.py) hedef yolu
PID ile takip eder; teleskobun baktığı yer ile GERÇEK uydu arasındaki açı
ölçülür. Dört durum karşılaştırılır:

    PD                     : Ki = 0, ileri besleme yok
    PID                    : ileri besleme yok
    PID + ileri besleme    : hedefin hız/ivmesi önceden uygulanır
    PID + ib, düzeltmesiz  : aynı kontrolcü ama hedef = ham TLE (3 gün)

Kullanım (.venv içinde, önce orbit/predict.py çalışmış olmalı):
    .venv/bin/python mount/track_sim.py
"""

import argparse
import json
import sys
import time as _time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "orbit"))
sys.path.insert(0, str(ROOT / "ros2/src/telescope_mount/telescope_mount"))
import core  # noqa: E402
import predict as pr  # noqa: E402
from mount_model import AltAzMount, PIDGains, pointing_error, reference_from_samples, ARCSEC  # noqa: E402

DURATION_S = 60.0
SAMPLE_S = 0.1
AGE = pr.MAIN_AGE
CASES = {
    "pd": ("PD", PIDGains(ki=0.0, feedforward=False), "fix"),
    "pid": ("PID", PIDGains(feedforward=False), "fix"),
    "pidff": ("PID + ileri besleme", PIDGains(), "fix"),
    "tle": ("PID + ib, düzeltmesiz TLE", PIDGains(), "tle"),
}
COLORS = {"pd": "#999999", "pid": "#e07b00", "pidff": "#2b9bd8", "tle": "#d63c3c"}


def paths_for_trail(tr, meta, sat, obs, ts, eps, eps_hat):
    """Gerçek ve hedef (TLE / düzeltilmiş) alt-az yolları, pozlama ortasından itibaren."""
    t_start = ts.from_datetime(datetime.fromisoformat(meta["time_start_utc"].replace("Z", "+00:00")))
    mid = 0.5 * meta["exposure_s"]
    rel = np.arange(0, DURATION_S + 1e-9, SAMPLE_S)
    out = {"t": rel}
    for key, shift in (("true", 0.0), ("tle", eps), ("fix", eps - (eps_hat or 0.0))):
        t = ts.tt_jd(t_start.tt + (mid + rel + shift) / 86400)
        alt, az, _ = (sat - obs).at(t).altaz()
        out[key] = (alt.radians, az.radians)
    return out


def simulate(args):
    paths, case = args
    _, gains, target = CASES[case]
    t = paths["t"]
    true_alt, true_az = paths["true"]
    tgt_alt, tgt_az = paths[target]
    tgt_az = np.unwrap(tgt_az)
    tgt_az += 2 * np.pi * np.round((true_az[0] - tgt_az[0]) / (2 * np.pi))   # 0/360 sınırında aynı tura hizala
    ref = reference_from_samples(t, tgt_alt, tgt_az)
    m = AltAzMount(gains=gains)
    m.reset(true_alt[0], true_az[0])          # tespit anında teleskop uyduya bakıyor, montür duruyor
    n = int(round(DURATION_S * m.control_hz))
    tc = np.arange(n) / m.control_hz
    err, cerr, rate_az = np.empty(n), np.empty(n), np.empty(n)
    true_az_u = np.unwrap(true_az)
    for k, tk in enumerate(tc):
        alt, az = m.control(ref(tk))
        tn = tk + 1.0 / m.control_hz                          # montür artık bu andaki konumda
        err[k] = pointing_error(alt, az, np.interp(tn, t, true_alt), np.interp(tn, t, true_az_u))
        rn = ref(tn)
        cerr[k] = pointing_error(alt, az, rn[0], rn[1])        # kontrol hatası: montür − hedef
        rate_az[k] = m.az.omega
    return tc[::10], err[::10] / ARCSEC, np.degrees(np.abs(rate_az[::10])), cerr[::10] / ARCSEC


def summarize(err_s, t, fov_r):
    steady = err_s[t >= 5.0]
    settle = next((t[i] for i in range(len(t)) if np.all(err_s[i:] < 60)), np.nan)
    return {"rms_steady": float(np.sqrt(np.mean(steady ** 2))), "max_steady": float(steady.max()),
            "in_fov": float(np.mean(err_s <= fov_r)), "settle_s": float(settle)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="unet")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fig", type=Path, default=ROOT / "docs/step5_tracking.png")
    args = ap.parse_args()

    cfg = core.load_config()
    sats, ts = core.load_satellites(cfg)
    obs = core.observer(cfg)
    by_norad = {int(s.model.satnum): s for s in sats}
    frames = {}
    for p in sorted((ROOT / "data/orbit/frames/meta").glob("*.json")):
        m = json.load(open(p))
        m.pop("label", None)
        frames[p.stem] = m
    trails = json.load(open(ROOT / f"data/orbit/identified_{args.detector}.json"))

    # 3.4 ile aynı TLE hatası örnekleri (aynı rastgele sıra)
    rng = np.random.default_rng(0)
    pred = [pr.predict_trail(t, frames[t["stem"]], by_norad[t["norad"]], obs, ts, rng, cfg) for t in trails]

    t0 = _time.time()
    items = []
    for tr, r in zip(trails, pred):
        b = r["by_age"][AGE]
        P = paths_for_trail(tr, frames[tr["stem"]], by_norad[tr["norad"]], obs, ts, b["eps"], b["eps_hat"])
        if np.degrees(P["true"][0]).min() < cfg["visibility"]["min_altitude_deg"]:
            continue                                         # 60 s boyunca izlenebilir olanlar
        items.append((tr, r, P))
    print(f"{len(items)} uydu 60 s boyunca ufkun ≥15° üstünde (yollar {_time.time() - t0:.0f} s)", flush=True)

    jobs = [(P, c) for _, _, P in items for c in CASES]
    has_fix = {id(P): r["by_age"][AGE]["eps_hat"] is not None for _, r, P in items}
    t0 = _time.time()
    with Pool(args.workers) as pool:
        sims = pool.map(simulate, jobs, chunksize=4)
    print(f"Simülasyon: {len(jobs)} koşu ({_time.time() - t0:.0f} s)", flush=True)

    fov_r = cfg["camera"]["size_px"] * cfg["camera"]["pixel_scale_arcsec"] / 2
    res = {c: [] for c in CASES}
    for (P, c), (t, e, rz, ce) in zip(jobs, sims):
        s = summarize(e, t, fov_r)
        s["ctrl_rms_steady"] = float(np.sqrt(np.mean(ce[t >= 5.0] ** 2)))
        s["ctrl_peak_transient"] = float(ce[t < 5.0].max())
        s["max_alt_deg"] = float(np.degrees(P["true"][0]).max())
        s["has_fix"] = bool(has_fix[id(P)])
        s["max_az_rate"] = float(rz.max())
        res[c].append(s)

    print(f"\n{'durum':28s} {'kontrol RMS':>12s} {'ilk 5 s tepe':>12s} {'toplam RMS':>11s} {'kadrajda':>9s}")
    print(f"{'':28s} {'(montür−hedef)':>12s} {'(kontrol)':>12s} {'(−gerçek)':>11s}")
    summary = {}
    for c, (name, _, _) in CASES.items():
        R = res[c]
        summary[c] = {"name": name,
                      "rms_steady_median_arcsec": float(np.median([x["rms_steady"] for x in R])),
                      "max_steady_median_arcsec": float(np.median([x["max_steady"] for x in R])),
                      "in_fov_mean": float(np.mean([x["in_fov"] for x in R])),
                      "ctrl_rms_median_arcsec": float(np.median([x["ctrl_rms_steady"] for x in R])),
                      "ctrl_peak_median_arcsec": float(np.median([x["ctrl_peak_transient"] for x in R]))}
        S = summary[c]
        print(f"{name:28s} {S['ctrl_rms_median_arcsec']:11.2f}″ {S['ctrl_peak_median_arcsec']:11.1f}″ "
              f"{S['rms_steady_median_arcsec']:10.1f}″ {100 * S['in_fov_mean']:8.1f}%")

    nofix = [x for x in res["pidff"] if not x["has_fix"]]
    print(f"\nUç noktası görünmeyen (düzeltilemeyen, TLE'ye düşen) {len(nofix)} iz: kararlı RMS medyan "
          f"{np.median([x['rms_steady'] for x in nofix]):.0f}″" if nofix else "")
    hi = [x for x in res["pidff"] if x["max_alt_deg"] > 80 and x["has_fix"]]
    lo = [x for x in res["pidff"] if x["max_alt_deg"] <= 60 and x["has_fix"]]
    if hi:
        print(f"\nBaşucu etkisi (PID + ib): maks yükseklik > 80° olan {len(hi)} geçişte kararlı RMS medyan "
              f"{np.median([x['rms_steady'] for x in hi]):.1f}″ (az hızı maks {max(x['max_az_rate'] for x in hi):.1f}°/s), "
              f"≤ 60° olan {len(lo)} geçişte {np.median([x['rms_steady'] for x in lo]):.1f}″")

    json.dump({"duration_s": DURATION_S, "tle_age_days": AGE, "n": len(items), "summary": summary,
               "per_trail": res}, open(ROOT / "results/tracking.json", "w"), indent=1)

    # ROS 2 demosu için örnek iz (paket içine, küçük)
    ex = int(np.argmin([abs(np.degrees(P["true"][0]).max() - 60) for _, _, P in items]))
    tr, r, P = items[ex]
    track = {"name": tr["name"], "norad": tr["norad"], "dt": SAMPLE_S,
             "target_alt_deg": np.round(np.degrees(P["fix"][0]), 5).tolist(),
             "target_az_deg": np.round(np.degrees(np.unwrap(P["fix"][1])), 5).tolist(),
             "true_alt_deg": np.round(np.degrees(P["true"][0]), 5).tolist(),
             "true_az_deg": np.round(np.degrees(np.unwrap(P["true"][1])), 5).tolist()}
    tp = ROOT / "ros2/src/telescope_mount/tracks/example_track.json"
    tp.parent.mkdir(exist_ok=True)
    json.dump(track, open(tp, "w"))

    # ---- Görsel ----
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    ax = axes[0]
    ex_jobs = [i for i, (P_, c) in enumerate(jobs) if P_ is P]
    for i in ex_jobs:
        c = jobs[i][1]
        t, e, _, ce = sims[i]
        ax.plot(t, np.maximum(e, 0.1), c=COLORS[c], lw=1.6, label=CASES[c][0] + " (−gerçek)")
        if c in ("pd", "pidff"):
            ax.plot(t, np.maximum(ce, 0.01), c=COLORS[c], lw=1, ls=":", label=CASES[c][0] + " (−hedef)")
    ax.axhline(fov_r, c="k", ls="--", lw=1)
    ax.text(30, fov_r * 1.2, "görüş alanı yarıçapı", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("tespitten sonra (s)")
    ax.set_ylabel("teleskop yönü − gerçek uydu (″)")
    ax.set_title(f"Örnek: {tr['name']} (maks yükseklik {np.degrees(P['true'][0]).max():.0f}°)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axes[1]
    keys = ["pd", "pid", "pidff"]
    data = [[max(x["ctrl_rms_steady"], 0.01) for x in res[c]] for c in keys]
    bp = ax.boxplot(data, tick_labels=[CASES[c][0].replace(", ", ",\n") for c in keys], showfliers=False, patch_artist=True)
    for patch, c in zip(bp["boxes"], keys):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.5)
    ax.set_yscale("log")
    ax.set_ylabel("kontrol hatası: montür − hedef, RMS (″, 5–60 s)")
    ax.set_title(f"{len(items)} uydu, 60 s takip (TLE {AGE} gün)", fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.3, axis="y", which="both")

    ax = axes[2]
    x = [s["max_alt_deg"] for s in res["pidff"]]
    for flag, col, lab in ((True, COLORS["pidff"], "toplam hata: düzeltilmiş hedef"),
                           (False, "#d63c3c", "toplam hata: iz uçsuz → ham TLE")):
        sel = [s for s in res["pidff"] if s["has_fix"] == flag]
        ax.scatter([s["max_alt_deg"] for s in sel], [s["rms_steady"] for s in sel], s=14, c=col, label=lab)
    ax2 = ax.twinx()
    ax2.scatter(x, [s["max_az_rate"] for s in res["pidff"]], s=10, marker="x", c="#888", label="gereken azimut hızı")
    ax2.axhline(np.degrees(AltAzMount().az_p.v_max), c="#888", ls=":", lw=1)
    ax2.set_ylabel("maks azimut hızı (°/s)", color="#666")
    ax.set_yscale("log")
    ax.set_xlabel("geçişin maks yüksekliği (°)")
    ax.set_ylabel("kararlı RMS hata (″)")
    ax.set_title("Hatanın kaynağı: uçsuz iz (TLE) ve başucu (azimut hız sınırı)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.suptitle("Adım 5 — alt-az montürün kimliği bulunan uyduyu takibi (2 eksen dinamiği + PID, 100 Hz)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.fig, dpi=90, bbox_inches="tight")
    print(f"\nSonuç: results/tracking.json\nROS örnek izi: {tp}\nGörsel: {args.fig}")


if __name__ == "__main__":
    main()
