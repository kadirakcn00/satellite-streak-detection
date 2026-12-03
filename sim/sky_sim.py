"""
Adım 1.1 — Sentetik teleskop görüntüsü üretici (tek görüntü).

Bir CCD görüntüsü şu katmanların toplamı olarak modellenir:
    1. Arka plan  : gökyüzü parlaklığı + hafif eğim (ışık kirliliği / ay)
    2. Yıldızlar  : her biri 2B Gauss PSF, parlaklıklar güç yasasıyla
    3. Uydu izi   : PSF ile bulanıklaşmış düz çizgi parçası
    4. Gürültü    : foton (Poisson) + okuma (Gauss) gürültüsü
    5. Etiket     : başlangıç/bitiş, bounding box, piksel maskesi (JSON + PNG)

Birim: elektron (e-). Görüntü float32 olarak tutulur.

Kullanım:
    python sim/sky_sim.py --seed 42 --out data/sample
"""

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Parametreler (1.2'de rastgeleleştirilip config.yaml'a taşınacak)
# --------------------------------------------------------------------------
@dataclass
class SimConfig:
    size: int = 512                  # görüntü kenarı (piksel)
    sky_level: float = 300.0         # ortalama gökyüzü arka planı (e-/piksel)
    sky_gradient: float = 40.0       # görüntü boyunca toplam eğim (e-)
    read_noise: float = 6.0          # okuma gürültüsü std (e-)
    psf_fwhm: float = 3.5            # yıldız profili genişliği (piksel) ~ seeing
    n_stars: int = 250
    star_flux_min: float = 300.0     # en sönük yıldızın toplam akısı (e-)
    star_flux_max: float = 3e5       # en parlak yıldızın akısı (e-)
    star_power_index: float = 1.5    # güç yasası eğimi: büyük -> daha çok sönük yıldız
    trail_flux_per_px: float = 220.0 # iz boyunca piksel başına toplam akı (e-)
    trail_min_len: float = 200.0     # iz uzunluğu alt sınırı (piksel)
    saturation: float = 65000.0      # 16-bit dedektör doyum seviyesi


def fwhm_to_sigma(fwhm: float) -> float:
    # Gauss için FWHM = 2*sqrt(2 ln2) * sigma ≈ 2.355 * sigma
    return fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# --------------------------------------------------------------------------
# Katmanlar
# --------------------------------------------------------------------------
def make_background(cfg: SimConfig, rng: np.random.Generator) -> np.ndarray:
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


def add_stars(img: np.ndarray, cfg: SimConfig, rng: np.random.Generator):
    """Her yıldızı küçük bir pencere (stamp) üzerinde 2B Gauss olarak ekler."""
    sigma = fwhm_to_sigma(cfg.psf_fwhm)
    r = int(np.ceil(5 * sigma))                     # PSF'in %99.9+'ı bu yarıçapta
    xs = rng.uniform(0, cfg.size, cfg.n_stars)
    ys = rng.uniform(0, cfg.size, cfg.n_stars)
    fluxes = sample_power_law(rng, cfg.n_stars, cfg.star_flux_min,
                              cfg.star_flux_max, cfg.star_power_index)

    stars = []
    for x, y, f in zip(xs, ys, fluxes):
        x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, cfg.size)
        y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, cfg.size)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        # Piksel merkezi = tam sayı + 0.5
        g = np.exp(-((xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2) / (2 * sigma**2))
        img[y0:y1, x0:x1] += f * g / (2 * np.pi * sigma**2)
        stars.append({"x": float(x), "y": float(y), "flux": float(f)})
    return stars


def segment_distance(xx, yy, p0, p1):
    """Her pikselin (merkezinin) p0-p1 doğru parçasına en kısa uzaklığı."""
    px, py = xx + 0.5, yy + 0.5
    d = np.asarray(p1) - np.asarray(p0)
    L2 = d @ d
    t = ((px - p0[0]) * d[0] + (py - p0[1]) * d[1]) / L2
    t = np.clip(t, 0.0, 1.0)
    cx, cy = p0[0] + t * d[0], p0[1] + t * d[1]
    return np.hypot(px - cx, py - cy)


def random_trail_endpoints(cfg: SimConfig, rng: np.random.Generator):
    """Rastgele açı ve uzunlukta, görüntü içinde kalan bir doğru parçası."""
    margin = 10
    while True:
        p0 = rng.uniform(margin, cfg.size - margin, 2)
        angle = rng.uniform(0, np.pi * 2)
        length = rng.uniform(cfg.trail_min_len, cfg.size * 1.2)
        p1 = p0 + length * np.array([np.cos(angle), np.sin(angle)])
        if np.all((p1 >= margin) & (p1 <= cfg.size - margin)):
            return p0, p1


def add_trail(img: np.ndarray, cfg: SimConfig, p0, p1):
    """
    Uydu pozlama boyunca p0'dan p1'e hareket eder -> PSF'in çizgi boyunca
    'sürüklenmiş' hali. Dik kesit Gauss profilidir; toplam akı uzunlukla orantılı.
    """
    sigma = fwhm_to_sigma(cfg.psf_fwhm)
    yy, xx = np.mgrid[0:cfg.size, 0:cfg.size]
    dist = segment_distance(xx, yy, p0, p1)
    profile = np.exp(-dist**2 / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
    trail = (cfg.trail_flux_per_px * profile).astype(np.float32)
    img += trail
    return trail, dist, sigma


def add_noise(signal: np.ndarray, cfg: SimConfig, rng: np.random.Generator):
    """Foton gürültüsü (Poisson) + okuma gürültüsü (Gauss) + doyum."""
    noisy = rng.poisson(np.clip(signal, 0, None)).astype(np.float32)
    noisy += rng.normal(0, cfg.read_noise, signal.shape).astype(np.float32)
    return np.clip(noisy, 0, cfg.saturation)


# --------------------------------------------------------------------------
# Etiket
# --------------------------------------------------------------------------
def make_label(cfg, p0, p1, dist, sigma, trail, stars, seed):
    # Maske: çizgi merkezine 2σ'dan yakın pikseller (izin "çekirdeği")
    mask = (dist <= 2.0 * sigma).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]  # x0,y0,x1,y1
    length = float(np.hypot(*(np.asarray(p1) - p0)))
    angle = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])) % 180)
    # İz tepe yüzey parlaklığı / gökyüzü gürültüsü ≈ piksel başına SNR
    peak = float(trail.max())
    pix_snr = peak / np.sqrt(cfg.sky_level + cfg.read_noise**2)

    label = {
        "seed": seed,
        "image_size": [cfg.size, cfg.size],
        "config": asdict(cfg),
        "objects": [{
            "class": "satellite_trail",
            "start": [float(p0[0]), float(p0[1])],
            "end": [float(p1[0]), float(p1[1])],
            "length_px": length,
            "angle_deg": angle,
            "width_sigma_px": float(sigma),
            "bbox_xyxy": bbox,
            "mask_pixels": int(mask.sum()),
            "peak_pixel_snr": round(pix_snr, 2),
        }],
        "n_stars": len(stars),
    }
    return label, mask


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


def save_outputs(out: Path, image, label, mask, seed):
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sky_{seed:04d}"
    disp = stretch(image)

    np.save(out / f"{stem}.npy", image)                         # ham veri (e-)
    plt.imsave(out / f"{stem}.png", disp, cmap="gray", origin="upper")
    plt.imsave(out / f"{stem}_mask.png", mask, cmap="gray", vmin=0, vmax=1)
    with open(out / f"{stem}.json", "w") as f:
        json.dump(label, f, indent=2)

    # ---- Doğrulama görseli: 3 panel ----
    obj = label["objects"][0]
    x0, y0, x1, y1 = obj["bbox_xyxy"]
    (sx, sy), (ex, ey) = obj["start"], obj["end"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    axes[0].imshow(disp, cmap="gray")
    axes[0].set_title("Sentetik görüntü (asinh stretch)")

    axes[1].imshow(disp, cmap="gray")
    axes[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                    ec="lime", lw=1.5, label="bbox"))
    axes[1].plot([sx, ex], [sy, ey], "--", c="orange", lw=1, label="etiket çizgisi")
    axes[1].plot(sx, sy, "o", c="cyan", ms=7, label="başlangıç")
    axes[1].plot(ex, ey, "s", c="magenta", ms=7, label="bitiş")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].set_title(f"Etiket: L={obj['length_px']:.0f}px, "
                      f"açı={obj['angle_deg']:.1f}°, SNR≈{obj['peak_pixel_snr']}")

    overlay = np.dstack([disp] * 3)
    overlay[mask > 0] = 0.6 * overlay[mask > 0] + 0.4 * np.array([1.0, 0.1, 0.1])
    axes[2].imshow(overlay)
    axes[2].set_title(f"Piksel maskesi ({obj['mask_pixels']} px)")

    for ax in axes:
        ax.set_xlim(0, image.shape[1]); ax.set_ylim(image.shape[0], 0)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Adım 1.1 — tek görüntü + otomatik etiket doğrulaması")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"{stem}_check.png", dpi=110)
    plt.close(fig)
    return out / f"{stem}_check.png"


# --------------------------------------------------------------------------
def generate(cfg: SimConfig, seed: int):
    rng = np.random.default_rng(seed)
    signal = make_background(cfg, rng)
    stars = add_stars(signal, cfg, rng)
    p0, p1 = random_trail_endpoints(cfg, rng)
    trail, dist, sigma = add_trail(signal, cfg, p0, p1)
    image = add_noise(signal, cfg, rng)
    label, mask = make_label(cfg, p0, p1, dist, sigma, trail, stars, seed)
    return image, label, mask


def main():
    ap = argparse.ArgumentParser(description="Tek sentetik teleskop görüntüsü üret")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/sample"))
    args = ap.parse_args()

    cfg = SimConfig()
    image, label, mask = generate(cfg, args.seed)
    check = save_outputs(args.out, image, label, mask, args.seed)

    o = label["objects"][0]
    print(f"Görüntü: {image.shape}, min={image.min():.0f} med={np.median(image):.0f} "
          f"max={image.max():.0f} e-")
    print(f"Yıldız: {label['n_stars']} | İz: {o['start']} -> {o['end']}")
    print(f"  uzunluk={o['length_px']:.1f}px açı={o['angle_deg']:.1f}° "
          f"bbox={o['bbox_xyxy']} SNR≈{o['peak_pixel_snr']}")
    print(f"Doğrulama görseli: {check}")


if __name__ == "__main__":
    main()
