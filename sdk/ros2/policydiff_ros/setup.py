from setuptools import find_packages, setup

package_name = "policydiff_ros"

setup(
    name=package_name,
    version="0.5.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="adammong",
    maintainer_email="noreply@policydiff.dev",
    description=(
        "ROS 2 fixed-rate recorder node emitting PolicyDiff streaming "
        ".pdrec.jsonl[.gz] files."
    ),
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            "record = policydiff_ros.record_node:main",
        ],
    },
)
