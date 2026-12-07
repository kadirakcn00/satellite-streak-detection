"""
Montür simülatörü: iki eksen dinamiği + PID (mount_model.py), 100 Hz.

Abone:  /mount/target    [alt, az, alt_v, az_v, alt_a, az_a]
        /satellite/true  [alt, az, t]
Yayın:  /joint_states            sensor_msgs/JointState (az_joint, alt_joint) -> robot_state_publisher
        /mount/pointing_error    std_msgs/Float64  teleskop yönü − gerçek uydu (″)
        /mount/tracking_error    std_msgs/Float64  teleskop yönü − hedef (″), kontrol hatası
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point
from std_msgs.msg import Float64, Float64MultiArray
from visualization_msgs.msg import Marker

from telescope_mount.mount_model import ARCSEC, AltAzMount, PIDGains, pointing_error


class MountSim(Node):
    def __init__(self):
        super().__init__("mount_sim")
        self.declare_parameter("feedforward", True)
        self.declare_parameter("ki", 1500.0)
        g = PIDGains(ki=self.get_parameter("ki").value, feedforward=self.get_parameter("feedforward").value)
        self.m = AltAzMount(gains=g)
        self.ref, self.true, self.started = None, None, False
        self.create_subscription(Float64MultiArray, "/mount/target", self.on_target, 10)
        self.create_subscription(Float64MultiArray, "/satellite/true", self.on_true, 10)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_pe = self.create_publisher(Float64, "/mount/pointing_error", 10)
        self.pub_te = self.create_publisher(Float64, "/mount/tracking_error", 10)
        self.pub_bs = self.create_publisher(Marker, "/mount/boresight", 10)   # teleskobun baktığı yön (RViz)
        self.create_timer(1.0 / self.m.control_hz, self.tick)
        self.n = 0

    def on_target(self, msg):
        r = list(msg.data)
        if self.ref is not None and abs(r[1] - self.ref[1]) > math.pi:   # yol başa döndü (loop)
            self.started = False
        self.ref = r

    def on_true(self, msg):
        self.true = list(msg.data)

    def tick(self):
        if self.ref is None:
            return
        if not self.started:                         # ilk yakalama: teleskop tespit anındaki yöne bakıyor
            a, z = (self.true or self.ref)[:2]
            self.m.reset(a, z)
            self.started = True
        # Mesajlar düğümler arası gecikmeyle gelir: zaman damgasıyla şimdiye ileri kestir.
        # Montür bu adımın sonundaki (t + dt) konuma gider, hedef de o ana göre alınır.
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 1.0 / self.m.control_hz
        r = list(self.ref)
        if len(r) > 6:
            lag = min(max(now - r[6], 0.0), 0.1)
            r[0] += r[2] * lag
            r[1] += r[3] * lag
        alt, az = self.m.control(r)
        r_end = (r[0] + r[2] * dt, r[1] + r[3] * dt)
        T = self.true
        if T is not None and len(T) > 5:
            lag = min(max(now - T[5], 0.0), 0.1) + dt
            T = [T[0] + T[3] * lag, T[1] + T[4] * lag] + list(T[2:])
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = ["az_joint", "alt_joint"]
        js.position = [az, alt]
        js.velocity = [self.m.az.omega, self.m.alt.omega]
        self.pub_js.publish(js)
        self.publish_boresight(alt, az, js.header.stamp)
        self.pub_te.publish(Float64(data=float(pointing_error(alt, az, r_end[0], r_end[1]) / ARCSEC)))
        if T is not None:
            pe = float(pointing_error(alt, az, T[0], T[1]) / ARCSEC)
            self.pub_pe.publish(Float64(data=pe))
            self.n += 1
            if self.n % 500 == 0:
                self.get_logger().info(f"t = {T[2]:5.1f} s | yükseklik {math.degrees(alt):5.1f}° "
                                       f"azimut {math.degrees(az) % 360:6.1f}° | hata {pe:7.1f}″")


    def publish_boresight(self, alt, az, stamp):
        """Yükseklik ekseninden (z = 1.12 m) bakış yönünde 3 m'lik çizgi."""
        m = Marker()
        m.header.frame_id, m.header.stamp = "horizon", stamp
        m.ns, m.id, m.type, m.action = "boresight", 0, Marker.LINE_LIST, Marker.ADD
        m.scale.x = 0.015
        m.color.r, m.color.g, m.color.b, m.color.a = 0.3, 0.85, 1.0, 0.9
        m.pose.orientation.w = 1.0
        d = (math.cos(alt) * math.cos(az), -math.cos(alt) * math.sin(az), math.sin(alt))
        m.points = [Point(x=0.0, y=0.0, z=1.12), Point(x=3 * d[0], y=3 * d[1], z=1.12 + 3 * d[2])]
        self.pub_bs.publish(m)


def main():
    rclpy.init()
    rclpy.spin(MountSim())


if __name__ == "__main__":
    main()
