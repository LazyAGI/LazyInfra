"""Build the C++20 planning and simulation interfaces."""

from pathlib import Path

import boost_headers
from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "costmodel.native",
            ["native/bindings/module.cpp"],
            depends=sorted(str(path) for path in Path("native").rglob("*.hpp")),
            include_dirs=["native", str(boost_headers.get_include())],
            cxx_std=20,
        )
    ]
)
