"""
Adım 3 — yörünge çekirdeği: TLE kataloğu, gözlemci, görünürlük.

TLE (Two-Line Element): bir uydunun yörüngesini belirli bir an (epoch) için
tanımlayan iki satırlık standart metin. Herkese açık kataloglarda binlerce
uydu için günlük güncellenir.

SGP4: TLE'den uydunun herhangi bir andaki konumunu hesaplayan standart
yörünge modeli. Atmosfer sürtünmesi ve Dünya'nın basıklığı gibi etkileri
yaklaşık olarak hesaba katar; birkaç gün içinde km mertebesinde doğrudur.
Burada skyfield kütüphanesi SGP4'ü bizim için çalıştırır.

Bir uydunun teleskopta GÖRÜNÜR olması için üç şart:
    1. ufkun yeterince üstünde (min_altitude_deg)
    2. Güneş ışığı alıyor (Dünya'nın gölgesinde değil)
    3. gözlemcinin gökyüzü karanlık (Güneş ufkun yeterince altında)
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from skyfield.api import EarthSatellite, Loader, wgs84

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def loader(cfg) -> Loader:
    d = Path(cfg["tle"]["cache_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return Loader(str(d), verbose=False)


def observer(cfg):
    o = cfg["observer"]
    return wgs84.latlon(o["lat_deg"], o["lon_deg"], elevation_m=o["elevation_m"])


def load_satellites(cfg, refresh=False):
    """TLE kataloğunu indir (önbellek eskiyse) ve EarthSatellite listesi döndür."""
    load = loader(cfg)
    path = Path(cfg["tle"]["cache_dir"]) / "active.tle"
    age_h = (time.time() - path.stat().st_mtime) / 3600 if path.exists() else 1e9
    if refresh or age_h > cfg["tle"]["max_age_hours"]:
        print(f"TLE indiriliyor: {cfg['tle']['url']}")
        load.download(cfg["tle"]["url"], filename="active.tle")
    ts = load.timescale()
    lines = [l.rstrip() for l in open(path) if l.strip()]
    sats = [EarthSatellite(lines[i + 1], lines[i + 2], lines[i].strip(), ts)
            for i in range(0, len(lines) - 2, 3)]
    return sats, ts


def ephemeris(cfg):
    """Güneş/Dünya konumları için JPL efemerisi (bir kez ~17 MB indirilir)."""
    return loader(cfg)("de421.bsp")


@dataclass
class SatState:
    name: str
    norad: int
    alt_deg: float
    az_deg: float
    ra_hours: float
    dec_deg: float
    range_km: float
    sunlit: bool


def sun_altitude(eph, obs, t) -> float:
    earth, sun = eph["earth"], eph["sun"]
    return (earth + obs).at(t).observe(sun).apparent().altaz()[0].degrees


def sky_snapshot(sats, obs, t, eph, min_alt=0.0):
    """Verilen anda ufkun min_alt üstündeki tüm uyduların durumu."""
    out = []
    for s in sats:
        topo = (s - obs).at(t)
        alt, az, dist = topo.altaz()
        if alt.degrees < min_alt:
            continue
        ra, dec, _ = topo.radec()
        out.append(SatState(s.name, s.model.satnum, float(alt.degrees), float(az.degrees),
                            float(ra.hours), float(dec.degrees), float(dist.km),
                            bool(s.at(t).is_sunlit(eph))))
    return out


def visible(states, cfg, sun_alt):
    """Görünürlük şartlarını sağlayanlar (bkz. modül açıklaması)."""
    v = cfg["visibility"]
    if sun_alt > v["max_sun_altitude_deg"]:
        return []
    return [s for s in states if s.sunlit and s.alt_deg >= v["min_altitude_deg"]]


def constellation(name: str) -> str:
    """Grafikte renklendirmek için kaba grup adı."""
    n = name.upper()
    for key in ("STARLINK", "ONEWEB", "IRIDIUM", "GLOBALSTAR", "ORBCOMM"):
        if n.startswith(key):
            return key.capitalize() if key != "ONEWEB" else "OneWeb"
    return "Diğer"


def rough_period_min(sat) -> float:
    """Yörünge periyodu (dakika): ortalama hareketten. LEO ~90-130, GEO ~1436."""
    return 2 * np.pi / sat.model.no_kozai


# --------------------------------------------------------------------------
# Gök koordinatı -> kamera pikseli (Adım 3.2)
# --------------------------------------------------------------------------
def angular_sep_deg(ra1, dec1, ra2, dec2):
    """İki gök noktası arasındaki açı (derece). Girdiler derece, numpy dizisi olabilir."""
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def gnomonic(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """
    Gnomonik (teğet düzlem) izdüşüm: gök küresindeki bir noktayı, küreye
    (ra0, dec0) noktasında teğet olan düz bir düzleme küre merkezinden
    yansıtır. Bir kamera sensörünün yaptığı tam olarak budur ve büyük daireler
    (ör. uydunun gökteki yolu) düzlemde DÜZ ÇİZGİ olur.
    Döner: (xi, eta) derece; xi doğuya, eta kuzeye doğru.
    """
    a, d = np.radians(ra_deg), np.radians(dec_deg)
    a0, d0 = np.radians(ra0_deg), np.radians(dec0_deg)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cos_c
    return np.degrees(xi), np.degrees(eta)


def sky_to_pixel(ra_deg, dec_deg, ra0_deg, dec0_deg, cam):
    """
    RA/Dec -> piksel (x, y). Görüntü merkezi = yönelim (ra0, dec0).
    Astronomi geleneği: kuzey yukarı, doğu SOLA (gökyüzüne aşağıdan bakıyoruz).
    Görüntüde y aşağı doğru arttığı için kuzey = küçük y.
    """
    xi, eta = gnomonic(ra_deg, dec_deg, ra0_deg, dec0_deg)
    c = cam["size_px"] / 2.0
    s = cam["pixel_scale_arcsec"] / 3600.0          # derece / piksel
    return c - xi / s, c - eta / s
