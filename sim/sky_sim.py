"""
Sentetik teleskop görüntüsü üretici.

Bir CCD görüntüsü şu katmanların toplamı olarak modellenir:
    1. Arka plan    : gökyüzü parlaklığı + hafif eğim (ışık kirliliği / ay)
    2. Yıldızlar    : her biri 2B Gauss PSF, parlaklıklar güç yasasıyla
    3. Çizgisel izler (optikten geçen ışık -> PSF ile bulanık):
         - uydu izi : sabit parlaklık ve genişlik
         - meteor   : kısa, parlaklığı iz boyunca değişen, parlak yerde kalınlaşan
         - uçak     : paralel ışık izleri, strob ışığı yanıp söndüğü için kesikli
    4. Gürültü      : foton (Poisson) + okuma (Gauss) gürültüsü
    5. Dedektör olayları (optikten geçmez -> keskin, PSF'siz):
         - kozmik ışın : rastgele kısa, çok parlak piksel çizgicikleri
         - sıcak piksel: tek pikselde fazladan sinyal
    6. Etiket: nesne listesi (JSON), instance maskesi, sınıf maskesi

Her görüntünün parametreleri sim/config.yaml'daki aralıklardan örneklenir.
Birim: elektron (e-).

Kullanım:
    python sim/sky_sim.py --seed 42                 # tek görüntü + doğrulama görseli
    python sim/sky_sim.py --seed 0 --n 12 --grid    # 12 görüntü + özet grid
    python sim/sky_sim.py --snr-strip               # aynı izin farklı SNR'larda görünümü
    python sim/sky_sim.py --gallery                 # sınıfların yakın plan karşılaştırması
"""

import argparse
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import cv2
import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")

# Sınıf maskesindeki piksel değerleri
CLASS_IDS = {
    "background": 0,
    "satellite_trail": 1,
    "meteor": 2,
    "airplane": 3,
    "cosmic_ray": 4,
    "hot_pixel": 5,
}
CLASS_COLORS = {
    "satellite_trail": "#ff4d4d",
    "meteor": "#ffd24d",
    "airplane": "#4dd2ff",
    "cosmic_ray": "#ff4dff",
    "hot_pixel": "#66ff66",
}
CLASS_TR = {
    "satellite_trail": "uydu",
    "meteor": "meteor",
    "airplane": "uçak",
    "cosmic_ray": "kozmik ışın",
    "hot_pixel": "sıcak piksel",
}


# --------------------------------------------------------------------------
# Sahne tanımı: aralıklardan örneklenmiş somut parametreler
# --------------------------------------------------------------------------
@dataclass
class StreakSpec:
    kind: str           # satellite_trail | meteor | airplane
    p0: list            # tam iz başlangıcı (görüntü dışında olabilir)
    p1: list            # tam iz bitişi
    snr: float          # piksel başına tepe SNR
    params: dict = field(default_factory=dict)   # türe özel parametreler


@dataclass
class SimConfig:
    size: int = 512
    saturation: float = 65000.0
    sky_level: float = 300.0
    sky_gradient: float = 40.0
    read_noise: float = 6.0
    psf_fwhm: float = 3.5
    n_stars: int = 250
    star_flux_min: float = 300.0
    star_flux_max: float = 3e5
    star_power_index: float = 1.5
    streaks: list = field(default_factory=list)      # list[StreakSpec]
    cosmic_rays: list = field(default_factory=list)  # list[dict]: x, y, length, angle, amp
    hot_pixels: list = field(default_factory=list)   # list[dict]: x, y, amp


def load_ranges(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _uniform(rng, r):
    return float(rng.uniform(*r)) if isinstance(r, (list, tuple)) else float(r)


def _log_uniform(rng, r):
    # Log-uniform: 1-2 arası ile 10-20 arası eşit olasılıklı -> sönük örnekler bol
    return float(np.exp(rng.uniform(np.log(r[0]), np.log(r[1]))))


def _randint(rng, r):
    return int(rng.integers(r[0], r[1] + 1))


def clip_segment(p0, p1, size):
    """
    Liang–Barsky: doğru parçasını [0,size]x[0,size] kutusuna kırp.
    Görüntüye hiç girmiyorsa None döner.
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], p0[0]), (d[0], size - p0[0]),
                 (-d[1], p0[1]), (d[1], size - p0[1])):
        if p == 0:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return p0 + t0 * d, p0 + t1 * d


def sample_segment(length_range, size, min_visible, rng):
    """Rastgele merkez/açı/uzunluk; görünen kısmı min_visible'dan uzun olana kadar dene."""
    while True:
        length = _log_uniform(rng, length_range)
        angle = rng.uniform(0, 2 * np.pi)
        center = rng.uniform(0, size, 2)
        half = 0.5 * length * np.array([np.cos(angle), np.sin(angle)])
        p0, p1 = center - half, center + half
        clipped = clip_segment(p0, p1, size)
        if clipped is not None and np.hypot(*(clipped[1] - clipped[0])) >= min_visible:
            return p0.tolist(), p1.tolist()


def sample_config(ranges: dict, rng) -> SimConfig:
    size = int(ranges["image"]["size"])
    min_vis = ranges["trails"]["min_visible"]
    streaks = []

    # Uydu izleri
    tr = ranges["trails"]
    n_trails = int(rng.choice(len(tr["count_probs"]), p=tr["count_probs"]))
    for _ in range(n_trails):
        p0, p1 = sample_segment(tr["length"], size, min_vis, rng)
        streaks.append(StreakSpec("satellite_trail", p0, p1, _log_uniform(rng, tr["snr"])))

    # Meteor
    me = ranges["meteors"]
    if rng.random() < me["prob"]:
        p0, p1 = sample_segment(me["length"], size, min(min_vis, me["length"][0]), rng)
        streaks.append(StreakSpec("meteor", p0, p1, _log_uniform(rng, me["snr"]), {
            "a": _uniform(rng, me["shape_a"]),
            "b": _uniform(rng, me["shape_b"]),
            "widen": _uniform(rng, me["widen"]),
        }))

    # Uçak
    ap = ranges["airplanes"]
    if rng.random() < ap["prob"]:
        p0, p1 = sample_segment(ap["length"], size, min_vis, rng)
        streaks.append(StreakSpec("airplane", p0, p1, _log_uniform(rng, ap["snr"]), {
            "n_tracks": _randint(rng, ap["n_tracks"]),
            "separation": _uniform(rng, ap["separation"]),
            "blink_period": _uniform(rng, ap["blink_period"]),
            "duty": _uniform(rng, ap["duty"]),
            "steady_frac": _uniform(rng, ap["steady_frac"]),
            "phase": float(rng.uniform(0, 1)),
        }))

    # Dedektör olayları
    cr = ranges["cosmic_rays"]
    cosmic = [{"x": float(rng.uniform(0, size)), "y": float(rng.uniform(0, size)),
               "length": _uniform(rng, cr["length"]),
               "angle": float(rng.uniform(0, np.pi)),
               "amp": _log_uniform(rng, cr["amplitude"])}
              for _ in range(_randint(rng, cr["count"]))]
    hp = ranges["hot_pixels"]
    hot = [{"x": int(rng.integers(0, size)), "y": int(rng.integers(0, size)),
            "amp": _log_uniform(rng, hp["amplitude"])}
           for _ in range(_randint(rng, hp["count"]))]

    return SimConfig(
        size=size,
        saturation=float(ranges["image"]["saturation"]),
        sky_level=_uniform(rng, ranges["sky"]["level"]),
        sky_gradient=_uniform(rng, ranges["sky"]["gradient"]),
        read_noise=_uniform(rng, ranges["sky"]["read_noise"]),
        psf_fwhm=_uniform(rng, ranges["seeing"]["psf_fwhm"]),
        n_stars=int(round(_uniform(rng, ranges["stars"]["count"]))),
        star_flux_min=_uniform(rng, ranges["stars"]["flux_min"]),
        star_flux_max=_uniform(rng, ranges["stars"]["flux_max"]),
        star_power_index=_uniform(rng, ranges["stars"]["power_index"]),
        streaks=streaks,
        cosmic_rays=cosmic,
        hot_pixels=hot,
    )


def fwhm_to_sigma(fwhm: float) -> float:
    # Gauss için FWHM = 2*sqrt(2 ln2) * sigma ≈ 2.355 * sigma
    return fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def sky_noise(cfg: SimConfig) -> float:
    """Boş gökyüzü pikselindeki gürültü std'si: sqrt(foton + okuma²)."""
    return float(np.sqrt(cfg.sky_level + cfg.read_noise**2))


# --------------------------------------------------------------------------
# Katmanlar
# --------------------------------------------------------------------------
def make_background(cfg: SimConfig, rng) -> np.ndarray:
    """Sabit gökyüzü + rastgele yönde doğrusal eğim."""
    yy, xx = np.mgrid[0:cfg.size, 0:cfg.size] / cfg.size  # 0..1
    angle = rng.uniform(0, 2 * np.pi)
    ramp = np.cos(angle) * xx + np.sin(angle) * yy
    ramp -= ramp.mean()
    return (cfg.sky_level + cfg.sky_gradient * ramp).astype(np.float32)


def sample_power_law(rng, n, vmin, vmax, index):
    """p(F) ∝ F^-(index+1) dağılımından ters CDF ile örnekle (Pareto benzeri)."""
    u = rng.uniform(0, 1, n)
    a = -index
    return (vmin**a + u * (vmax**a - vmin**a)) ** (1.0 / a)


def add_stars(img: np.ndarray, cfg: SimConfig, rng):
    """Her yıldızı küçük bir pencere (stamp) üzerinde 2B Gauss olarak ekler."""
    sigma = fwhm_to_sigma(cfg.psf_fwhm)
    r = int(np.ceil(5 * sigma))                     # PSF'in %99.9+'ı bu yarıçapta
    xs = rng.uniform(0, cfg.size, cfg.n_stars)
    ys = rng.uniform(0, cfg.size, cfg.n_stars)
    fluxes = sample_power_law(rng, cfg.n_stars, cfg.star_flux_min,
                              cfg.star_flux_max, cfg.star_power_index)
    for x, y, f in zip(xs, ys, fluxes):
        x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, cfg.size)
        y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, cfg.size)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        # Piksel merkezi = tam sayı + 0.5
        g = np.exp(-((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2) / (2 * sigma**2))
        img[y0:y1, x0:x1] += f * g / (2 * np.pi * sigma**2)
    return len(xs)


def segment_distance(xx, yy, p0, p1):
    """
    Her pikselin (merkezinin) p0-p1 doğru parçasına en kısa uzaklığı ve
    en yakın noktanın iz üzerindeki konumu t (0 = başlangıç, 1 = bitiş).
    """
    px, py = xx + 0.5, yy + 0.5
    d = np.asarray(p1, float) - np.asarray(p0, float)
    t = ((px - p0[0]) * d[0] + (py - p0[1]) * d[1]) / (d @ d)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (p0[0] + t * d[0]), py - (p0[1] + t * d[1])), t


def streak_light(spec: StreakSpec, cfg: SimConfig, xx, yy):
    """
    Bir çizgisel izin ışık katmanını ve maskesini hesaplar.
    Hepsi optikten geçtiği için dik kesitleri Gauss PSF'tir; farkları
    parlaklığın ve genişliğin iz boyunca nasıl değiştiğindedir.
    """
    sigma0 = fwhm_to_sigma(cfg.psf_fwhm)
    peak = spec.snr * sky_noise(cfg)

    if spec.kind == "satellite_trail":
        # Sabit hızlı uydu: parlaklık ve genişlik iz boyunca sabit
        dist, _ = segment_distance(xx, yy, spec.p0, spec.p1)
        light = peak * np.exp(-dist**2 / (2 * sigma0**2))
        mask = dist <= 2.0 * sigma0

    elif spec.kind == "meteor":
        # Atmosfere girip yanan meteor: parlaklık t^a (1-t)^b ile yükselip söner,
        # en parlak anda iyonize iz yüzünden görüntü kalınlaşır
        a, b, widen = spec.params["a"], spec.params["b"], spec.params["widen"]
        dist, t = segment_distance(xx, yy, spec.p0, spec.p1)
        t_peak = a / (a + b)
        prof = (t**a * (1 - t)**b) / (t_peak**a * (1 - t_peak)**b)
        sig = sigma0 * (1.0 + widen * prof)
        light = peak * prof * np.exp(-dist**2 / (2 * sig**2))
        mask = (dist <= 2.0 * sig) & (prof > 0.1)

    elif spec.kind == "airplane":
        # Paralel ışık izleri: 1. iz yanıp sönen strob, diğerleri sürekli seyir ışıkları
        pr = spec.params
        p0, p1 = np.asarray(spec.p0, float), np.asarray(spec.p1, float)
        d = p1 - p0
        L = np.hypot(*d)
        normal = np.array([-d[1], d[0]]) / L
        light = np.zeros_like(xx, dtype=np.float64)
        mask = np.zeros_like(xx, dtype=bool)
        n = pr["n_tracks"]
        for j in range(n):
            off = (j - (n - 1) / 2) * pr["separation"]
            dist, t = segment_distance(xx, yy, p0 + off * normal, p1 + off * normal)
            if j == 0:
                # Yumuşak kenarlı kare dalga: ışık periyodun 'duty' kadarında yanık
                P = pr["blink_period"]
                s = (t * L / P + pr["phase"]) % 1.0
                half_on = pr["duty"] / 2
                edge = sigma0 / P
                amp = 0.5 * (np.tanh((half_on - np.abs(s - half_on)) / edge) + 1)
            else:
                amp = np.full_like(t, pr["steady_frac"])
            light += peak * amp * np.exp(-dist**2 / (2 * sigma0**2))
            mask |= (dist <= 2.0 * sigma0) & (amp > 0.1)
    else:
        raise ValueError(spec.kind)

    return light.astype(np.float32), mask, sigma0, peak


def add_noise(signal: np.ndarray, cfg: SimConfig, rng):
    """Foton gürültüsü (Poisson) + okuma gürültüsü (Gauss)."""
    noisy = rng.poisson(np.clip(signal, 0, None)).astype(np.float32)
    noisy += rng.normal(0, cfg.read_noise, signal.shape).astype(np.float32)
    return noisy


def add_cosmic_rays(img, cfg: SimConfig, rng):
    """
    Kozmik ışın: yüksek enerjili parçacık doğrudan dedektöre çarpar.
    Optikten geçmediği için PSF ile bulanıklaşmaz -> keskin, 1 piksel kalınlığında.
    """
    mask = np.zeros(img.shape, bool)
    out = []
    for cr in cfg.cosmic_rays:
        n = max(1, int(np.ceil(cr["length"] * 2)))
        s = np.linspace(-0.5, 0.5, n) * cr["length"]
        xs = np.floor(cr["x"] + s * np.cos(cr["angle"])).astype(int)
        ys = np.floor(cr["y"] + s * np.sin(cr["angle"])).astype(int)
        pts = {(x, y) for x, y in zip(xs, ys) if 0 <= x < cfg.size and 0 <= y < cfg.size}
        if not pts:
            continue
        px = np.array(sorted(pts))
        # Parçacık her pikselde farklı miktarda enerji bırakır
        img[px[:, 1], px[:, 0]] += cr["amp"] * rng.uniform(0.3, 1.0, len(px))
        mask[px[:, 1], px[:, 0]] = True
        out.append({"x": round(cr["x"], 2), "y": round(cr["y"], 2), "n_pixels": len(px),
                    "bbox_xyxy": [int(px[:, 0].min()), int(px[:, 1].min()),
                                  int(px[:, 0].max()), int(px[:, 1].max())],
                    "amp": round(cr["amp"], 1)})
    return mask, out


def add_hot_pixels(img, cfg: SimConfig):
    """Sıcak piksel: dedektördeki kusurlu piksel, her pozlamada fazladan sinyal üretir."""
    mask = np.zeros(img.shape, bool)
    for hp in cfg.hot_pixels:
        img[hp["y"], hp["x"]] += hp["amp"]
        mask[hp["y"], hp["x"]] = True
    return mask, [[hp["x"], hp["y"]] for hp in cfg.hot_pixels]


# --------------------------------------------------------------------------
# Render + etiket
# --------------------------------------------------------------------------
def render(cfg: SimConfig, rng, seed=None):
    """
    Somut bir sahneyi görüntüye çevirir.
    Döner: image, label (dict), instance_mask (0 = arka plan, k = k. iz),
           class_mask (CLASS_IDS değerleri)
    """
    signal = make_background(cfg, rng)
    n_stars = add_stars(signal, cfg, rng)

    yy, xx = np.mgrid[0:cfg.size, 0:cfg.size]
    inst_mask = np.zeros((cfg.size, cfg.size), np.uint8)
    class_mask = np.zeros((cfg.size, cfg.size), np.uint8)
    objects = []
    for spec in cfg.streaks:
        light, m, sigma, peak = streak_light(spec, cfg, xx, yy)
        signal += light
        if not m.any():            # görünen kısmı tamamen sönük (ör. strob kapalıyken)
            continue
        k = len(objects) + 1
        inst_mask[m] = k
        class_mask[m] = CLASS_IDS[spec.kind]
        ys, xs = np.nonzero(m)
        s, e = clip_segment(spec.p0, spec.p1, cfg.size)
        truncated = not (np.allclose(s, spec.p0) and np.allclose(e, spec.p1))
        objects.append({
            "id": k,
            "class": spec.kind,
            "start": [round(float(v), 2) for v in s],       # görünen kısım
            "end": [round(float(v), 2) for v in e],
            "length_px": round(float(np.hypot(*(e - s))), 2),
            "angle_deg": round(float(np.degrees(np.arctan2(e[1] - s[1], e[0] - s[0])) % 180), 2),
            "truncated": bool(truncated),                   # görüntü kenarından taşıyor mu
            "width_sigma_px": round(float(sigma), 3),
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "mask_pixels": int(m.sum()),
            "peak_pixel_snr": round(spec.snr, 2),
            "params": {k_: round(v, 3) for k_, v in spec.params.items()},
        })

    image = add_noise(signal, cfg, rng)
    # Dedektör olayları gürültüden sonra: foton değil, doğrudan piksele eklenen yük
    cr_mask, cosmic = add_cosmic_rays(image, cfg, rng)
    hp_mask, hot = add_hot_pixels(image, cfg)
    class_mask[cr_mask & (class_mask == 0)] = CLASS_IDS["cosmic_ray"]
    class_mask[hp_mask & (class_mask == 0)] = CLASS_IDS["hot_pixel"]
    image = np.clip(image, 0, cfg.saturation)

    cfg_dict = asdict(cfg)
    for key in ("streaks", "cosmic_rays", "hot_pixels"):
        cfg_dict.pop(key)
    counts = {c: sum(o["class"] == c for o in objects)
              for c in ("satellite_trail", "meteor", "airplane")}
    label = {
        "seed": seed,
        "image_size": [cfg.size, cfg.size],
        "has_trail": counts["satellite_trail"] > 0,
        "counts": {**counts, "cosmic_ray": len(cosmic), "hot_pixel": len(hot)},
        "n_stars": n_stars,
        "sky_noise_e": round(sky_noise(cfg), 2),
        "config": cfg_dict,
        "class_ids": CLASS_IDS,
        "objects": objects,             # çizgisel nesneler (uydu, meteor, uçak)
        "cosmic_rays": cosmic,
        "hot_pixels": hot,
    }
    return image, label, inst_mask, class_mask


def generate(ranges: dict, seed: int):
    rng = np.random.default_rng(seed)
    cfg = sample_config(ranges, rng)
    return render(cfg, rng, seed)


# --------------------------------------------------------------------------
# Görselleştirme
# --------------------------------------------------------------------------
def stretch(img: np.ndarray) -> np.ndarray:
    """
    Astronomik görüntü 'germe': arka planı medyana çek, asinh ile
    parlak yıldızları bastırıp sönük detayı görünür yap. 0..1 döner.
    """
    med = np.median(img)
    mad = np.median(np.abs(img - med)) * 1.4826  # robust std
    x = (img - med) / (mad + 1e-6)
    x = np.arcsinh(np.clip(x, -3, None) / 3.0)
    lo, hi = np.percentile(x, [0.5, 99.8])
    return np.clip((x - lo) / (hi - lo), 0, 1)


def draw_labels(ax, label, lw=1.3, artifacts=True):
    size = label["image_size"][0]
    for obj in label["objects"]:
        c = CLASS_COLORS[obj["class"]]
        x0, y0, x1, y1 = obj["bbox_xyxy"]
        (sx, sy), (ex, ey) = obj["start"], obj["end"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=lw))
        ax.plot([sx, ex], [sy, ey], "--", c=c, lw=0.8)
        ax.plot(sx, sy, "o", c=c, ms=4)
        ax.plot(ex, ey, "s", c=c, ms=4)
        # Kutu üst kenara yakınsa yazıyı kutunun altına koy
        if y0 > 30:
            ty, va = y0 - 4, "bottom"
        elif y1 < size - 30:
            ty, va = y1 + 4, "top"
        else:                                   # tüm yüksekliği kaplıyor: içeri yaz
            ty, va = y0 + 4, "top"
        tx = min(x0, size - 110)
        ax.text(tx, ty, f"{CLASS_TR[obj['class']]} SNR {obj['peak_pixel_snr']:.1f}"
                + (" ✂" if obj["truncated"] else ""), color=c, fontsize=7,
                va=va, clip_on=True, bbox=dict(fc="black", alpha=0.5, pad=1, lw=0))
    if artifacts:
        for cr in label["cosmic_rays"]:
            ax.add_patch(plt.Circle((cr["x"], cr["y"]), 7, fill=False,
                                    ec=CLASS_COLORS["cosmic_ray"], lw=0.7))
        if label["hot_pixels"]:
            hp = np.array(label["hot_pixels"]) + 0.5
            ax.scatter(hp[:, 0], hp[:, 1], s=14, marker="s", facecolors="none",
                       edgecolors=CLASS_COLORS["hot_pixel"], linewidths=0.6)


def _clean(ax, size):
    ax.set_xlim(0, size); ax.set_ylim(size, 0)
    ax.set_xticks([]); ax.set_yticks([])


def class_overlay(disp, class_mask, alpha=0.55):
    overlay = np.dstack([disp] * 3)
    for name, cid in CLASS_IDS.items():
        if cid == 0:
            continue
        sel = class_mask == cid
        rgb = np.array(matplotlib.colors.to_rgb(CLASS_COLORS[name]))
        overlay[sel] = (1 - alpha) * overlay[sel] + alpha * rgb
    return overlay


def legend_handles():
    from matplotlib.patches import Patch
    return [Patch(color=CLASS_COLORS[c], label=CLASS_TR[c]) for c in CLASS_COLORS]


def save_sample(out: Path, image, label, inst_mask, class_mask, check=True):
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sky_{label['seed']:04d}"
    disp = stretch(image)
    np.save(out / f"{stem}.npy", image)                        # ham veri (e-)
    plt.imsave(out / f"{stem}.png", disp, cmap="gray")
    cv2.imwrite(str(out / f"{stem}_mask.png"), inst_mask)      # piksel değeri = nesne id
    cv2.imwrite(str(out / f"{stem}_class.png"), class_mask)    # piksel değeri = sınıf id
    with open(out / f"{stem}.json", "w") as f:
        json.dump(label, f, indent=2)
    if not check:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.0))
    axes[0].imshow(disp, cmap="gray")
    axes[0].set_title("Sentetik görüntü (asinh stretch)")
    axes[1].imshow(disp, cmap="gray")
    draw_labels(axes[1], label)
    axes[1].set_title(f"Etiketler: {len(label['objects'])} çizgisel nesne")
    axes[2].imshow(class_overlay(disp, class_mask))
    axes[2].set_title("Sınıf maskesi")
    for ax in axes:
        _clean(ax, image.shape[0])
    c = label["config"]
    fig.suptitle(f"seed {label['seed']} | gökyüzü {c['sky_level']:.0f} e- | "
                 f"FWHM {c['psf_fwhm']:.1f} px | {label['n_stars']} yıldız")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = out / f"{stem}_check.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_grid(path: Path, samples, cols=4, title=None):
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows + 0.4))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (image, label) in zip(np.ravel(axes), samples):
        ax.imshow(stretch(image), cmap="gray")
        draw_labels(ax, label, lw=1.0, artifacts=False)   # kalabalık olmasın
        _clean(ax, image.shape[0])
        ax.axis("on")
        cnt = label["counts"]
        parts = [f"{cnt[k]} {CLASS_TR[k]}" for k in ("satellite_trail", "meteor", "airplane")
                 if cnt[k]]
        c = label["config"]
        ax.set_title(f"seed {label['seed']} · " + (", ".join(parts) or "iz yok")
                     + f"\nsky {c['sky_level']:.0f}e · FWHM {c['psf_fwhm']:.1f}px · "
                     f"{cnt['cosmic_ray']} kozmik · {cnt['hot_pixel']} sıcak", fontsize=8)
    fig.suptitle(title or "Rastgele parametrelerle üretilmiş örnekler "
                          "(✂ = görüntü kenarından taşan iz)", fontsize=11)
    fig.legend(handles=legend_handles()[:3], loc="lower center", ncol=3, fontsize=9,
               frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.75 / fig.get_figheight(),
                        bottom=0.45 / fig.get_figheight(), wspace=0.04, hspace=0.22)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def save_snr_strip(path: Path, snrs=(1, 2, 3, 5, 8, 15), seed=7):
    """Aynı sahne + aynı iz, sadece SNR değişiyor: zorluk aralığını gösterir."""
    fig, axes = plt.subplots(1, len(snrs), figsize=(2.9 * len(snrs), 3.3))
    for ax, snr in zip(axes, snrs):
        cfg = SimConfig(size=256, n_stars=60,
                        streaks=[StreakSpec("satellite_trail", [20, 200], [236, 60], float(snr))])
        image = render(cfg, np.random.default_rng(seed), seed)[0]
        ax.imshow(stretch(image), cmap="gray")
        _clean(ax, 256)
        ax.set_title(f"SNR = {snr}", fontsize=10)
    fig.suptitle("Piksel başına tepe SNR'a göre iz görünürlüğü", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def save_gallery(path: Path, seed=3):
    """
    Her sınıfın yakın planı: model bunları birbirinden ayırmayı öğrenecek.
    Üst satır: görüntü, alt satır: ortadaki kesitin parlaklık profili.
    """
    S = 128
    base = dict(size=S, n_stars=0, sky_level=300, sky_gradient=0, psf_fwhm=3.5)
    scenes = [
        ("yıldız", SimConfig(**{**base, "n_stars": 6, "star_flux_min": 2e4})),
        ("uydu izi", SimConfig(**base, streaks=[
            StreakSpec("satellite_trail", [10, 100], [118, 28], 8.0)])),
        ("meteor", SimConfig(**base, streaks=[
            StreakSpec("meteor", [14, 104], [114, 24], 25.0,
                       {"a": 2.2, "b": 0.6, "widen": 1.2})])),
        ("uçak", SimConfig(**base, streaks=[
            StreakSpec("airplane", [-10, 110], [138, 20], 25.0,
                       {"n_tracks": 3, "separation": 8, "blink_period": 28,
                        "duty": 0.25, "steady_frac": 0.35, "phase": 0.0})])),
        ("kozmik ışın", SimConfig(**base, cosmic_rays=[
            {"x": 30, "y": 40, "length": 8, "angle": 0.6, "amp": 6000},
            {"x": 90, "y": 30, "length": 3, "angle": 2.0, "amp": 9000},
            {"x": 60, "y": 90, "length": 6, "angle": 1.3, "amp": 4000},
            {"x": 100, "y": 100, "length": 1, "angle": 0.0, "amp": 8000}])),
        ("sıcak piksel", SimConfig(**base, hot_pixels=[
            {"x": 25, "y": 30, "amp": 3000}, {"x": 80, "y": 50, "amp": 5000},
            {"x": 50, "y": 95, "amp": 2000}, {"x": 105, "y": 100, "amp": 4000}])),
    ]
    fig, axes = plt.subplots(1, len(scenes), figsize=(2.8 * len(scenes), 3.2))
    for ax, (name, cfg) in zip(axes, scenes):
        image = render(cfg, np.random.default_rng(seed), seed)[0]
        # Sabit aralık: gürültü koyu kalsın, tek pikselli olaylar da seçilsin
        noise = sky_noise(cfg)
        ax.imshow(image, cmap="gray", interpolation="nearest",
                  vmin=cfg.sky_level - 2 * noise, vmax=cfg.sky_level + 12 * noise)
        _clean(ax, S)
        ax.set_title(name, fontsize=11)
    fig.suptitle("Sınıflar yakın planda: optikten gelen ışık PSF ile yumuşak, "
                 "dedektör olayları keskin", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Sentetik teleskop görüntüsü üret")
    ap.add_argument("--seed", type=int, default=42, help="ilk seed")
    ap.add_argument("--n", type=int, default=1, help="üretilecek görüntü sayısı")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=Path("data/sample"))
    ap.add_argument("--grid", action="store_true", help="özet grid görseli kaydet")
    ap.add_argument("--snr-strip", action="store_true", help="SNR karşılaştırma görseli")
    ap.add_argument("--gallery", action="store_true", help="sınıf galerisi görseli")
    args = ap.parse_args()

    if args.snr_strip or args.gallery:
        args.out.mkdir(parents=True, exist_ok=True)
        if args.snr_strip:
            print("SNR şeridi:", save_snr_strip(args.out / "snr_strip.png"))
        if args.gallery:
            print("Galeri:", save_gallery(args.out / "gallery.png"))
        return

    ranges = load_ranges(args.config)
    samples = []
    for seed in range(args.seed, args.seed + args.n):
        image, label, inst_mask, class_mask = generate(ranges, seed)
        check = save_sample(args.out, image, label, inst_mask, class_mask,
                            check=(args.n == 1))
        samples.append((image, label))
        cnt = label["counts"]
        objs = ", ".join(f"{CLASS_TR[o['class']]}(L={o['length_px']:.0f} "
                         f"SNR={o['peak_pixel_snr']:.1f}{'✂' if o['truncated'] else ''})"
                         for o in label["objects"])
        print(f"seed {seed:4d} | sky {label['config']['sky_level']:4.0f} e- | "
              f"kozmik {cnt['cosmic_ray']:2d} | sıcak {cnt['hot_pixel']:2d} | {objs or '-'}")
        if check:
            print("Doğrulama görseli:", check)

    if args.grid:
        print("Grid:", save_grid(args.out / "grid.png", samples))


if __name__ == "__main__":
    main()
