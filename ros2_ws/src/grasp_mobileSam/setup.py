from setuptools import setup
import os
from glob import glob

package_name = 'grasp_mobilesam'

setup(
    name=package_name, version='0.1.0',
    py_modules=['config','main','mask_filter','mobile_sam',
                'realsense_camera','table_detection','visualization','webcam'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='sai', maintainer_email='sai@example.com',
    description='MobileSAM pipeline', license='Apache-2.0',
    entry_points={'console_scripts': ['segment = main:main']},
)
