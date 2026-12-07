"""
Adım 5 — Alt-az teleskop montürü: eksen dinamiği + PID kontrolcü.

ROS'tan bağımsız saf numpy: hem ROS 2 düğümü (mount_sim) hem de çevrimdışı
deney betiği (mount/track_sim.py) aynı modeli kullanır.

Alt-az montür: iki dönen eksen.
    azimut (az): dikey eksen etrafında, pusula yönü (sınırsız döner)
    yükseklik (alt): yatay eksen etrafında, ufuktan başucuna (5°–90°)

Her eksen için basit katı cisim modeli (motor torku / eylemsizlik = ivme):
    θ'' = sat(u) − b·θ' − c·sign(θ')
        u  : kontrolcünün istediği ivme (rad/s²), motor sınırıyla kırpılır
        b  : viskoz sürtünme, c: Coulomb (kuru) sürtünme
    hız sınırı: |θ'| ≤ v_max
Enkoder: açı ölçümü kuantize + küçük gürültü.

Kontrolcü (eksen başına, 100 Hz):
    u = Kp·e + Ki·∫e + Kd·ė  [+ ileri besleme: θ_ref'' + b·θ_ref' + c·sign(θ_ref')]
    e = θ_ref − θ_ölçülen. İntegral doymasına karşı (anti-windup) integral yalnızca
    küçük hatada birikir ve katkısı sınırlıdır.
İleri besleme (feedforward): hedefin hızını/ivmesini önceden bildiğimiz için
(yörünge tahmininden) gereken ivmeyi hatayı beklemeden uygularız. PID sadece
kalan hatayı düzeltir.
"""

from dataclasses import dataclass, field

import numpy as np

ARCSEC = np.pi / 180 / 3600


@dataclass
class AxisParams:
    a_max: float = np.radians(30.0)     # motorun verebileceği en büyük ivme (rad/s²)
    v_max: float = np.radians(10.0)     # en büyük dönüş hızı (rad/s)
    b: float = 0.3                      # viskoz sürtünme (1/s)
    c: float = np.radians(0.05)         # Coulomb sürtünmesi (rad/s²)
    enc_res: float = 0.5 * ARCSEC       # enkoder çözünürlüğü (≈ 2^21 adım/tur)
    enc_noise: float = 0.5 * ARCSEC     # ölçüm gürültüsü (std)
    lo: float = -np.inf                 # mekanik sınırlar
    hi: float = np.inf


@dataclass
class PIDGains:
    kp: float = 400.0                   # ω_n = 20 rad/s
    ki: float = 1500.0
    kd: float = 32.0                    # ζ ≈ 0.8
    i_zone: float = np.radians(0.05)    # anti-windup: integral yalnızca |e| bu kadar küçükken birikir
    i_frac: float = 0.5                 # anti-windup: Ki·∫e katkısı ≤ i_frac · a_max
    feedforward: bool = True


@dataclass
class Axis:
    p: AxisParams
    theta: float = 0.0
    omega: float = 0.0

    def step(self, u, dt):
        u = float(np.clip(u, -self.p.a_max, self.p.a_max))
        fr = self.p.b * self.omega + (self.p.c * np.sign(self.omega) if abs(self.omega) > 1e-9 else 0.0)
        self.omega = float(np.clip(self.omega + (u - fr) * dt, -self.p.v_max, self.p.v_max))
        self.theta += self.omega * dt
        if self.theta < self.p.lo or self.theta > self.p.hi:      # mekanik dayanak
            self.theta = float(np.clip(self.theta, self.p.lo, self.p.hi))
            self.omega = 0.0

    def measure(self, rng):
        q = self.p.enc_res
        return np.round(self.theta / q) * q + rng.normal(0, self.p.enc_noise)


@dataclass
class PID:
    g: PIDGains
    ax: AxisParams
    integ: float = 0.0
    prev_e: float = None

    def __call__(self, ref, ref_v, ref_a, meas, dt):
        e = ref - meas
        de = 0.0 if self.prev_e is None else (e - self.prev_e) / dt
        self.prev_e = e
        # Anti-windup (integral doyması önlemi): büyük hatada (ilk yakalama) integral
        # birikmez, birikse bile motor gücünün bir kısmıyla sınırlıdır. Olmazsa integral
        # şişer, montür hedefi aşar ve hız sınırına kadar savrulur.
        if abs(e) < self.g.i_zone and self.g.ki > 0:
            lim = self.g.i_frac * self.ax.a_max / self.g.ki
            self.integ = float(np.clip(self.integ + e * dt, -lim, lim))
        u = self.g.kp * e + self.g.ki * self.integ + self.g.kd * de
        if self.g.feedforward:
            u += ref_a + self.ax.b * ref_v + self.ax.c * np.sign(ref_v)
        return u


@dataclass
class AltAzMount:
    """İki eksenli montür + kontrolcüler. Açılar radyan."""
    gains: PIDGains = field(default_factory=PIDGains)
    az_p: AxisParams = field(default_factory=lambda: AxisParams(a_max=np.radians(25), v_max=np.radians(12)))
    alt_p: AxisParams = field(default_factory=lambda: AxisParams(lo=np.radians(5), hi=np.radians(90)))
    control_hz: float = 100.0
    physics_hz: float = 1000.0
    seed: int = 0

    def __post_init__(self):
        self.az = Axis(self.az_p)
        self.alt = Axis(self.alt_p)
        self.pid_az = PID(self.gains, self.az_p)
        self.pid_alt = PID(self.gains, self.alt_p)
        self.rng = np.random.default_rng(self.seed)
        self.u = (0.0, 0.0)

    def reset(self, alt, az):
        self.alt.theta, self.alt.omega = float(alt), 0.0
        self.az.theta, self.az.omega = float(az), 0.0
        self.pid_az.integ = self.pid_alt.integ = 0.0
        self.pid_az.prev_e = self.pid_alt.prev_e = None

    def control(self, ref):
        """ref = (alt, az, alt_v, az_v, alt_a, az_a). Bir kontrol periyodu."""
        dt = 1.0 / self.control_hz
        u_alt = self.pid_alt(ref[0], ref[2], ref[4], self.alt.measure(self.rng), dt)
        u_az = self.pid_az(ref[1], ref[3], ref[5], self.az.measure(self.rng), dt)
        n = int(round(self.physics_hz / self.control_hz))
        for _ in range(n):
            self.alt.step(u_alt, 1.0 / self.physics_hz)
            self.az.step(u_az, 1.0 / self.physics_hz)
        self.u = (u_alt, u_az)
        return self.alt.theta, self.az.theta


def pointing_error(alt1, az1, alt2, az2):
    """İki alt-az yönü arasındaki açı (radyan)."""
    c = np.sin(alt1) * np.sin(alt2) + np.cos(alt1) * np.cos(alt2) * np.cos(az1 - az2)
    return np.arccos(np.clip(c, -1.0, 1.0))


def reference_from_samples(t, alt, az):
    """Örneklenmiş hedef yolundan (unwrap edilmiş az) konum/hız/ivme interpolatörü."""
    az = np.unwrap(az)
    v_alt, v_az = np.gradient(alt, t), np.gradient(az, t)
    a_alt, a_az = np.gradient(v_alt, t), np.gradient(v_az, t)
    cols = np.stack([alt, az, v_alt, v_az, a_alt, a_az])

    def ref(tq):
        return tuple(float(np.interp(tq, t, c)) for c in cols)
    return ref
