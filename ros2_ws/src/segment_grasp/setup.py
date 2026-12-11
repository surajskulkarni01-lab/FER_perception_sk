import os
from glob import glob

from setuptools import setup

package_name = "segment_grasp"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    package_data={package_name: ["core/*.py", "core/*.md", "core/models/*.pt"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="sai",
    maintainer_email="sai@example.com",
    description="Detection and grasp action servers (MobileSAM + Contact-GraspNet)",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "detection_node = segment_grasp.detection_node:main",
        "grasp_node = segment_grasp.grasp_node:main",
        "test_client = segment_grasp.test_client:main",
        "live_gui = segment_grasp.live_gui:main",
    ]},
)
