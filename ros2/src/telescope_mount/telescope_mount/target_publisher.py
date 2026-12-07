"""
Hedef yayıncısı: kimliği bulunan uydunun tahmin edilen yolunu (alt-az) yayınlar.

Yol, çevrimdışı boru hattında üretilir (mount/track_sim.py -> tracks/*.json):
TLE + SGP4 + tek karelik gözlem düzeltmesi. ROS tarafında skyfield gerekmesin
diye burada yalnızca örneklenmiş yol okunur.

Yayınlar:
    /mount/target     std_msgs/Float64MultiArray  [alt, az, alt_v, az_v, alt_a, az_a, t] (rad, rad/s, rad/s², s)
    /satellite/true   std_msgs/Float64MultiArray  [alt, az, t_yol, alt_v, az_v, t] gerçek konum (hata ölçümü için)
    /satellite/marker visualization_msgs/Marker    gerçek uydu yönü (RViz)
"""

import json
import math
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker


def direction(alt, az, r):
    """alt-az -> horizon çerçevesi (x kuzey, y batı, z yukarı)."""
    return (r * math.cos(alt) * math.cos(az), -r * math.cos(alt) * math.sin(az), r * math.sin(alt))


class TargetPublisher(Node):
    def __init__(self):
        super().__init__("target_publisher")
        default = str(Path(get_package_share_directory("telescope_mount")) / "tracks/example_track.json")
        self.declare_parameter("track", default)
        self.declare_parameter("rate_hz", 100.0)
        self.declare_parameter("loop", True)
        tr = json.load(open(self.get_parameter("track").value))
        self.name = tr["name"]
        dt = tr["dt"]
        self.t = np.arange(len(tr["target_alt_deg"])) * dt
        alt, az = np.radians(tr["target_alt_deg"]), np.radians(tr["target_az_deg"])
        v_alt, v_az = np.gradient(alt, self.t), np.gradient(az, self.t)
        self.cols = np.stack([alt, az, v_alt, v_az, np.gradient(v_alt, self.t), np.gradient(v_az, self.t)])
        ta, tz = np.radians(tr["true_alt_deg"]), np.radians(tr["true_az_deg"])
        self.true = np.stack([ta, tz, np.gradient(ta, self.t), np.gradient(tz, self.t)])
        self.pub_t = self.create_publisher(Float64MultiArray, "/mount/target", 10)
        self.pub_true = self.create_publisher(Float64MultiArray, "/satellite/true", 10)
        self.pub_m = self.create_publisher(Marker, "/satellite/marker", 10)
        self.t0 = self.get_clock().now()
        self.timer = self.create_timer(1.0 / self.get_parameter("rate_hz").value, self.tick)
        self.get_logger().info(f"Hedef: {self.name}, {self.t[-1]:.0f} s yol")

    def tick(self):
        el = (self.get_clock().now() - self.t0).nanoseconds * 1e-9
        if self.get_parameter("loop").value:
            el %= self.t[-1]
        el = min(el, self.t[-1])
        ref = [float(np.interp(el, self.t, c)) for c in self.cols]
        tru = [float(np.interp(el, self.t, c)) for c in self.true]
        now = self.get_clock().now().nanoseconds * 1e-9
        self.pub_t.publish(Float64MultiArray(data=ref + [now]))    # son eleman: örneğin zaman damgası (s)
        self.pub_true.publish(Float64MultiArray(data=tru[:2] + [el] + tru[2:] + [now]))   # alt, az, t_yol, alt_v, az_v, damga
        m = Marker()
        m.header.frame_id = "horizon"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "satellite", 0, Marker.SPHERE, Marker.ADD
        x, y, z = direction(tru[0], tru[1], 3.0)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z + 1.12
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.12
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.8, 0.2, 1.0
        self.pub_m.publish(m)


def main():
    rclpy.init()
    rclpy.spin(TargetPublisher())


if __name__ == "__main__":
    main()
