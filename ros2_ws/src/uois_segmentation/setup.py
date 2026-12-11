from setuptools import setup

package_name = 'uois_segmentation'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/uois_live.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maintainer',
    maintainer_email='maintainer@example.com',
    description='Click-to-segment UOIS-Net-3D on a RealSense D405',
    license='Apache-2.0',
    entry_points={'console_scripts': ['uois_node = uois_segmentation.uois_node:main']},
)
