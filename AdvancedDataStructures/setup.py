"""Setup configuration for the Advanced Data Structures project."""

from setuptools import find_packages, setup


setup(
    name="advanced-data-structures",
    version="1.0.0",
    description=(
        "Week 13 implementations of advanced data structures, "
        "succinct indexes, persistent trees, and cache-oblivious algorithms."
    ),
    author="Jaymes McKenzie",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "matplotlib",
    ],
)