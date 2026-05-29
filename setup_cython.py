"""
Build the solver_build Cython extension in-place.

Usage:
    python setup_cython.py build_ext --inplace
"""

from setuptools import setup
from Cython.Build import cythonize

setup(
    name="solver_build",
    ext_modules=cythonize(
        "solver_build.pyx",
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
        annotate=True,   # produces solver_build.html for profiling hotspots
    ),
)
