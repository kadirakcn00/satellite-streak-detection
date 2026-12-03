"""
Sentetik teleskop görüntüsü üretici.

Bir CCD görüntüsü şu katmanların toplamı olarak modellenir:
    1. Arka plan  : gökyüzü parlaklığı + hafif eğim (ışık kirliliği / ay)
    2. Yıldızlar  : her biri 2B Gauss PSF, parlaklıklar güç yasasıyla
    3. Uydu izleri: PSF ile bulanıklaşmış düz çizgi parçaları (0..N adet)
    4. Gürültü    : foton (Poisson) + okuma (Gauss) gürültüsü
    5. Etiket     : uç noktalar, bounding box, örnek (instance) maskesi

Her görüntünün parametreleri sim/config.yaml'daki aralıklardan örneklenir
(Adım 1.2). Birim: elektron (e-).

Kullanım:
    python sim/sky_sim.py --seed 42                 # tek görüntü + doğrulama görseli
    python sim/sky_sim.py --seed 0 --n 12 --grid    # 12 görüntü + özet grid
    python sim/sky_sim.py --snr-strip               # aynı izin farklı SNR'larda görünümü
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


# --------------------------------------------------------------------------
# Sahne tanımı: aralıklardan örneklenmiş somut parametreler
# --------------------------------------------------------------------------
@dataclass
class TrailSpec:
    p0: list            # tam iz başlangıcı (görüntü dışında olabilir)
    p1: list            # tam iz bitişi
    snr: float          # piksel başına tepe SNR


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
    trails: list = field(default_factory=list)   # list[TrailSpec]


def load_ranges(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _uniform(rng, r):
    return float(rng.uniform(*r)) if isinstance(r, (list, tuple)) else float(r)


def _log_uniform(rng, r):
    # Log-uniform: 1-2 arası ile 10-20 arası eşit olasılıklı -> sönük örnekler bol
    return float(np.exp(rng.uniform(np.log(r[0]), np.log(r[1]))))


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


def sample_trail(ranges: dict, size: int, rng) -> TrailSpec:
    tr = ranges["trails"]
    while True:
        length = _log_uniform(rng, tr["length"])
        angle = rng.uniform(0, 2 * np.pi)
        center = rng.uniform(0, size, 2)
        half = 0.5 * length * np.array([np.cos(angle), np.sin(angle)])
        p0, p1 = center - half, center + half
        clipped = clip_segment(p0, p1, size)
        if clipped is None:
            continue
        if np.hypot(*(clipped[1] - clipped[0])) >= tr["min_visible"]:
            return TrailSpec(p0.tolist(), p1.tolist(), _log_uniform(rng, tr["snr"]))


def sample_config(ranges: dict, rng) -> SimConfig:
    size = int(ranges["image"]["size"])
    n_trails = int(rng.choice(len(ranges["trails"]["count_probs"]),
                              p=ranges["trails"]["count_probs"]))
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
        trails=[sample_trail(ranges, size, rng) for _ in range(n_trails)],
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
    """Her pikselin (merkezinin) p0-p1 doğru parçasına en kısa uzaklığı."""
    px, py = xx + 0.5, yy + 0.5
    d = np.asarray(p1) - np.asarray(p0)
    t = ((px - p0[0]) * d[0] + (py - p0[1]) * d[1]) / (d @ d)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (p0[0] + t * d[0]), py - (p0[1] + t * d[1]))


def add_trail(img: np.ndarray, cfg: SimConfig, trail: TrailSpec):
    """
    Uydu pozlama boyunca p0'dan p1'e hareket eder -> PSF'in çizgi boyunca
    'sürüklenmiş' hali. Dik kesit Gauss profilidir.
    Parlaklık hedef SNR'dan hesaplanır: tepe = snr * gökyüzü gürültüsü.
    """
    sigma = fwhm_to_sigma(cfg.psf_fwhm)
    yy, xx = np.mgrid[0:cfg.size, 0:cfg.size]
    dist = segment_distance(xx, yy, trail.p0, trail.p1)
    peak = trail.snr * sky_noise(cfg)
    img += (peak * np.exp(-dist**2 / (2 * sigma**2))).astype(np.float32)
    flux_per_px = peak * np.sqrt(2 * np.pi) * sigma   # dik kesit integrali
    return dist, sigma, flux_per_px


def add_noise(signal: np.ndarray, cfg: SimConfig, rng):
    """Foton gürültüsü (Poisson) + okuma gürültüsü (Gauss) + doyum."""
    noisy = rng.poisson(np.clip(signal, 0, None)).astype(np.float32)
    noisy += rng.normal(0, cfg.read_noise, signal.shape).astype(np.float32)
    return np.clip(noisy, 0, cfg.saturation)


# --------------------------------------------------------------------------
# Render + etiket
# --------------------------------------------------------------------------
def render(cfg: SimConfig, rng, seed=None):
    """Somut bir sahneyi görüntüye çevirir; (image, label, instance_mask) döner."""
    signal = make_background(cfg, rng)
    n_stars = add_stars(signal, cfg, rng)

    inst_mask = np.zeros((cfg.size, cfg.size), np.uint8)  # 0 = arka plan, k = k. iz
    objects = []
    for k, tr in enumerate(cfg.trails, start=1):
        dist, sigma, flux_per_px = add_trail(signal, cfg, tr)
        m = dist <= 2.0 * sigma                             # izin "çekirdeği"
        inst_mask[m] = k
        ys, xs = np.nonzero(m)
        s, e = clip_segment(tr.p0, tr.p1, cfg.size)
        truncated = not (np.allclose(s, tr.p0) and np.allclose(e, tr.p1))
        objects.append({
            "id": k,
            "class": "satellite_trail",
            "start": [round(float(v), 2) for v in s],       # görünen kısım
            "end": [round(float(v), 2) for v in e],
            "length_px": round(float(np.hypot(*(e - s))), 2),
            "angle_deg": round(float(np.degrees(np.arctan2(e[1] - s[1], e[0] - s[0])) % 180), 2),
            "truncated": bool(truncated),                   # görüntü kenarından taşıyor mu
            "width_sigma_px": round(float(sigma), 3),
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "mask_pixels": int(m.sum()),
            "peak_pixel_snr": round(tr.snr, 2),
            "flux_per_px": round(float(flux_per_px), 1),
        })

    image = add_noise(signal, cfg, rng)
    cfg_dict = asdict(cfg)
    cfg_dict.pop("trails")
    label = {
        "seed": seed,
        "image_size": [cfg.size, cfg.size],
        "has_trail": len(objects) > 0,
        "n_stars": n_stars,
        "sky_noise_e": round(sky_noise(cfg), 2),
        "config": cfg_dict,
        "objects": objects,
    }
    return image, label, inst_mask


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


COLORS = ["#ff4d4d", "#4dd2ff", "#ffd24d", "#b84dff"]


def draw_labels(ax, label, lw=1.3, legend=False):
    for obj in label["objects"]:
        c = COLORS[(obj["id"] - 1) % len(COLORS)]
        x0, y0, x1, y1 = obj["bbox_xyxy"]
        (sx, sy), (ex, ey) = obj["start"], obj["end"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=lw))
        ax.plot([sx, ex], [sy, ey], "--", c=c, lw=0.8)
        ax.plot(sx, sy, "o", c=c, ms=5)
        ax.plot(ex, ey, "s", c=c, ms=5)
        # Kutu üst kenara yakınsa yazıyı kutunun altına koy
        size = label["image_size"][0]
        if y0 > 30:
            ty, va = y0 - 4, "bottom"
        elif y1 < size - 30:
            ty, va = y1 + 4, "top"
        else:                                   # tüm yüksekliği kaplıyor: içeri yaz
            ty, va = y0 + 4, "top"
        tx = min(x0, label["image_size"][0] - 90)
        ax.text(tx, ty, f"#{obj['id']} SNR {obj['peak_pixel_snr']:.1f}"
                + (" ✂" if obj["truncated"] else ""), color=c, fontsize=7,
                va=va, clip_on=True, bbox=dict(fc="black", alpha=0.5, pad=1, lw=0))


def _clean(ax, size):
    ax.set_xlim(0, size); ax.set_ylim(size, 0)
    ax.set_xticks([]); ax.set_yticks([])


def save_sample(out: Path, image, label, inst_mask, check=True):
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sky_{label['seed']:04d}"
    disp = stretch(image)
    np.save(out / f"{stem}.npy", image)                        # ham veri (e-)
    plt.imsave(out / f"{stem}.png", disp, cmap="gray")
    cv2.imwrite(str(out / f"{stem}_mask.png"), inst_mask)      # piksel değeri = iz id
    with open(out / f"{stem}.json", "w") as f:
        json.dump(label, f, indent=2)
    if not check:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    axes[0].imshow(disp, cmap="gray")
    axes[0].set_title("Sentetik görüntü (asinh stretch)")
    axes[1].imshow(disp, cmap="gray")
    draw_labels(axes[1], label)
    axes[1].set_title(f"Etiketler: {len(label['objects'])} iz")
    overlay = np.dstack([disp] * 3)
    for obj in label["objects"]:
        rgb = np.array(matplotlib.colors.to_rgb(COLORS[(obj["id"] - 1) % len(COLORS)]))
        sel = inst_mask == obj["id"]
        overlay[sel] = 0.5 * overlay[sel] + 0.5 * rgb
    axes[2].imshow(overlay)
    axes[2].set_title("Örnek (instance) maskesi")
    for ax in axes:
        _clean(ax, image.shape[0])
    c = label["config"]
    fig.suptitle(f"seed {label['seed']} | gökyüzü {c['sky_level']:.0f} e- | "
                 f"FWHM {c['psf_fwhm']:.1f} px | {label['n_stars']} yıldız")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / f"{stem}_check.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def save_grid(path: Path, samples, cols=4):
    rows = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (image, label) in zip(axes.ravel(), samples):
        ax.imshow(stretch(image), cmap="gray")
        draw_labels(ax, label, lw=1.0)
        _clean(ax, image.shape[0])
        ax.axis("on")
        c = label["config"]
        n = len(label["objects"])
        ax.set_title(f"seed {label['seed']} · {n} iz" + (" (boş)" if n == 0 else "")
                     + f"\nsky {c['sky_level']:.0f}e · FWHM {c['psf_fwhm']:.1f}px"
                     f" · {label['n_stars']}★", fontsize=8)
    fig.suptitle("Adım 1.2 — rastgele parametrelerle üretilmiş örnekler "
                 "(✂ = görüntü kenarından taşan iz)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def save_snr_strip(path: Path, snrs=(1, 2, 3, 5, 8, 15), seed=7):
    """Aynı sahne + aynı iz, sadece SNR değişiyor: zorluk aralığını gösterir."""
    fig, axes = plt.subplots(1, len(snrs), figsize=(2.9 * len(snrs), 3.3))
    for ax, snr in zip(axes, snrs):
        cfg = SimConfig(size=256, n_stars=60,
                        trails=[TrailSpec([20, 200], [236, 60], float(snr))])
        image, _, _ = render(cfg, np.random.default_rng(seed), seed)
        ax.imshow(stretch(image), cmap="gray")
        _clean(ax, 256)
        ax.set_title(f"SNR = {snr}", fontsize=10)
    fig.suptitle("Piksel başına tepe SNR'a göre iz görünürlüğü", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100)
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
    args = ap.parse_args()

    if args.snr_strip:
        args.out.mkdir(parents=True, exist_ok=True)
        print("SNR şeridi:", save_snr_strip(args.out / "snr_strip.png"))
        return

    ranges = load_ranges(args.config)
    samples = []
    for seed in range(args.seed, args.seed + args.n):
        image, label, inst_mask = generate(ranges, seed)
        check = save_sample(args.out, image, label, inst_mask, check=(args.n == 1))
        samples.append((image, label))
        objs = label["objects"]
        print(f"seed {seed:4d} | {len(objs)} iz | sky {label['config']['sky_level']:5.0f} e- | "
              f"FWHM {label['config']['psf_fwhm']:.1f} | "
              + ", ".join(f"L={o['length_px']:.0f} SNR={o['peak_pixel_snr']:.1f}"
                          + ("✂" if o["truncated"] else "") for o in objs))
        if check:
            print("Doğrulama görseli:", check)

    if args.grid:
        print("Grid:", save_grid(args.out / "grid.png", samples))


if __name__ == "__main__":
    main()
