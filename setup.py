from setuptools import find_packages, setup

setup(
    name="cascaded-bt-ucb-router",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages("src"),
    python_requires=">=3.9",
    install_requires=[],
    entry_points={"console_scripts": ["cascaded-router=cascaded_bt_ucb.cli:main"]},
)
