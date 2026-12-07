from glob import glob
from setuptools import setup

package_name = "telescope_mount"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/urdf", glob("urdf/*")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*")),
        ("share/" + package_name + "/tracks", glob("tracks/*.json")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/worlds", glob("worlds/*.world")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Alt-az teleskop montürü simülasyonu ve uydu takibi",
    license="MIT",
    entry_points={
        "console_scripts": [
            "target_publisher = telescope_mount.target_publisher:main",
            "mount_sim = telescope_mount.mount_sim:main",
            "gazebo_tracker = telescope_mount.gazebo_tracker:main",
        ],
    },
)
