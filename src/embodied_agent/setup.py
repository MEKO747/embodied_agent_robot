from setuptools import setup
import os
from glob import glob

package_name = 'embodied_agent'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, 'config'),
         glob(os.path.join('config', '*.yaml'))),
        (os.path.join('share', package_name, 'config'),
         glob(os.path.join('config', '*.xml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='zguss',
    maintainer_email='zguss@example.com',
    description='Embodied agent for mecanum wheel robot — LLM + visual servoing',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'agent_node = embodied_agent.agent_node:main',
            'vision_node = embodied_agent.vision_node:main',
            'cmd_vel_mux = embodied_agent.cmd_vel_mux:main',
        ],
    },
)
