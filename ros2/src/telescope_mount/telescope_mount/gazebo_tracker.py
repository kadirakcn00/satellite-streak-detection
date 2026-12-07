"""
Gazebo takipçisi: Gazebo'daki montürü tork komutlarıyla sürer.

Fizik artık Gazebo'da (kütle, eylemsizlik, eklem sürtünmesi, eksenler arası
etkileşim). PID bizim; her /joint_states mesajında (500 Hz) çalışır:
    τ = J · (Kp·e + Ki·∫e + Kd·(θ_ref' − θ') + θ_ref'')
        e = θ_ref − θ, θ' = Gazebo'nun ölçtüğü eklem hızı (türevi gürültülü
        fark yerine doğrudan hızdan alırız), son terim ileri besleme.
    Anti-windup: integral yalnızca küçük hatada birikir, katkısı sınırlı.
Hedef mesajı düğümler arası gecikmeyle (~10–20 ms) gelir; zaman damgasıyla bu
gecikme kadar ileri kestirilir (yoksa ~25″ sabit gecikme hatası kalıyor).
Zaman adımı mesajların simülasyon zaman damgasından alınır.

Abone:  /joint_states (joint_state_broadcaster), /mount/target, /satellite/true
Yayın:  /effort_controller/commands  [τ_az, τ_alt]  (controllers.yaml'daki sıra)
        /mount/pointing_error, /mount/tracking_error (″)
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from telescope_mount.mount_model import ARCSEC, pointing_error


class Axis:
    def __init__(self, J, kp, ki, kd, tau_max, i_zone, ff):
        self.J, self.kp, self.ki, self.kd, self.tau_max, self.i_zone, self.ff = J, kp, ki, kd, tau_max, i_zone, ff
        self.integ = 0.0

    def torque(self, ref, ref_v, ref_a, pos, vel, dt):
        e = ref - pos
        if abs(e) < self.i_zone and self.ki > 0:
            lim = 0.5 * self.tau_max / (self.J * self.ki)
            self.integ = max(-lim, min(lim, self.integ + e * dt))
        u = self.kp * e + self.ki * self.integ + self.kd * (ref_v - vel) + (ref_a if self.ff else 0.0)
        return max(-self.tau_max, min(self.tau_max, self.J * u))


class GazeboTracker(Node):
    def __init__(self):
        super().__init__("gazebo_tracker")
        p = {"j_az": 0.10, "j_alt": 0.12,          # Gazebo'da ölçülen etkin eylemsizlik (kg m²)
             "omega_n": 20.0, "zeta": 0.8, "ki_ratio": 4.0,
             "tau_max": 3.0, "feedforward": True, "log_period": 2.5}
        for k, v in p.items():
            self.declare_parameter(k, v)
        g = {k: self.get_parameter(k).value for k in p}
        kp = g["omega_n"] ** 2
        kd = 2 * g["zeta"] * g["omega_n"]
        ki = kp * g["ki_ratio"]
        mk = lambda J: Axis(J, kp, ki, kd, g["tau_max"], math.radians(0.05), g["feedforward"])  # noqa: E731
        self.ax = {"az": mk(g["j_az"]), "alt": mk(g["j_alt"])}
        self.log_period = g["log_period"]
        self.ref, self.true, self.last_t, self.last_log = None, None, None, -1e9
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.create_subscription(Float64MultiArray, "/mount/target", lambda m: setattr(self, "ref", list(m.data)), 10)
        self.create_subscription(Float64MultiArray, "/satellite/true", lambda m: setattr(self, "true", list(m.data)), 10)
        self.pub_cmd = self.create_publisher(Float64MultiArray, "/effort_controller/commands", 10)
        self.pub_pe = self.create_publisher(Float64, "/mount/pointing_error", 10)
        self.pub_te = self.create_publisher(Float64, "/mount/tracking_error", 10)

    def on_js(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        P, V = dict(zip(msg.name, msg.position)), dict(zip(msg.name, msg.velocity))
        if self.ref is None or "az_joint" not in P or "alt_joint" not in P:
            return
        dt = 0.002 if self.last_t is None else min(max(t - self.last_t, 1e-4), 0.05)
        self.last_t = t
        alt, az = P["alt_joint"], P["az_joint"]
        r = list(self.ref)
        if len(r) > 6:                      # hedef mesajı bayat gelir (~10–20 ms): zaman damgasıyla ileri kestir
            lag = min(max(t - r[6], 0.0), 0.1)
            r[0] += r[2] * lag + 0.5 * r[4] * lag * lag
            r[1] += r[3] * lag + 0.5 * r[5] * lag * lag
            r[2] += r[4] * lag
            r[3] += r[5] * lag
        ref_az = r[1] + 2 * math.pi * round((az - r[1]) / (2 * math.pi))   # montürün bulunduğu tura hizala
        tau = [self.ax["az"].torque(ref_az, r[3], r[5], az, V["az_joint"], dt),
               self.ax["alt"].torque(r[0], r[2], r[4], alt, V["alt_joint"], dt)]
        self.pub_cmd.publish(Float64MultiArray(data=tau))
        self.pub_te.publish(Float64(data=float(pointing_error(alt, az, r[0], ref_az) / ARCSEC)))
        if self.true is not None:
            T = self.true
            if len(T) > 5:                  # gerçek konum da bayat: aynı şekilde ileri kestir
                lag = min(max(t - T[5], 0.0), 0.1)
                T = [T[0] + T[3] * lag, T[1] + T[4] * lag] + list(T[2:])
            pe = float(pointing_error(alt, az, T[0], T[1]) / ARCSEC)
            self.pub_pe.publish(Float64(data=pe))
            if t - self.last_log >= self.log_period:
                self.last_log = t
                self.get_logger().info(f"t = {self.true[2]:5.1f} s | yükseklik {math.degrees(alt):5.1f}° "
                                       f"azimut {math.degrees(az) % 360:6.1f}° | tork {tau[0]:+.3f} {tau[1]:+.3f} N·m "
                                       f"| hata {pe:8.1f}″")


def main():
    rclpy.init()
    rclpy.spin(GazeboTracker())


if __name__ == "__main__":
    main()
