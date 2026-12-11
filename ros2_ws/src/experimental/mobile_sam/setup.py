from setuptools import setup
setup(
    name='mobile_sam', version='0.1.0',
    py_modules=['config','main','mask_filter','mobile_sam',
                'realsense_camera','table_detection','visualization','webcam'],
    data_files=[
        ('share/mobile_sam/launch', ['launch/segment.launch.py']),
        ('share/ament_index/resource_index/packages',['resource/mobile_sam']),
        ('share/mobile_sam',['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='sai', maintainer_email='sai@example.com',
    description='MobileSAM pipeline', license='Apache-2.0',
    entry_points={'console_scripts':['segment = main:main']},
)
