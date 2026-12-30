"""Build one extension usable from either a source checkout or an installed package."""
from pathlib import Path
import sys

import boost_headers
from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup


setup(ext_modules=[
    Pybind11Extension(
        "_lazyinfra_costmodel",
        sorted(str(path) for path in Path("native").rglob("*.cpp")),
        depends=sorted(str(path) for path in Path("native").rglob("*.hpp")),
        include_dirs=["native", str(boost_headers.get_include())],
        libraries=[] if sys.platform == 'darwin' else ['crypto'],
        cxx_std=20,
    )
])
