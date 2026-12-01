from glob import glob

from setuptools import find_packages, setup

package_name = "exploration_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/config", glob("config/*")),
        (f"share/{package_name}/worlds", glob("worlds/*.sdf")),
        (f"share/{package_name}/maps", glob("maps/*")),
        (f"share/{package_name}/models/scout", glob("models/scout/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nina Benkendorf",
    description="Procedural Gazebo worlds, a lidar robot and a ground-truth mission evaluator.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "evaluator_node = exploration_sim.evaluator_node:main",
            "generate_worlds = exploration_sim.worldgen:main",
        ],
    },
)
