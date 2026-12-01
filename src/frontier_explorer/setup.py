from setuptools import find_packages, setup

package_name = "frontier_explorer"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nina Benkendorf",
    description="Information-gain frontier exploration with path-aware return-to-home for Nav2.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "explorer_node = frontier_explorer.explorer_node:main",
        ],
    },
)
