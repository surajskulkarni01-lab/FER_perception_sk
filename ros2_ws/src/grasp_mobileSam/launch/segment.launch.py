import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, EnvironmentVariable


def generate_launch_description():
    pylibs = LaunchConfiguration('pylibs')

    return LaunchDescription([
        DeclareLaunchArgument(
            'pylibs',
            default_value=os.path.expanduser('~/data/pylibs'),
            description='pip --target folder holding ultralytics and pyrealsense2',
        ),
        SetEnvironmentVariable(
            'PYTHONPATH',
            [pylibs, ':', EnvironmentVariable('PYTHONPATH', default_value='')],
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'grasp_mobilesam', 'segment'],
            output='screen',
            emulate_tty=True,
        ),
    ])
