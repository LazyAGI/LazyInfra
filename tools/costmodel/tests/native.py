"""Build the C++ test fixtures locally, once per source test process."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def build():
    import boost_headers
    from pybind11.setup_helpers import Pybind11Extension
    from setuptools import setup

    tests = Path(__file__).resolve().parent
    native = tests.parent / "native"
    sources = [
        "simulation/memory.cpp",
        "records/record_values.cpp",
        "records/records.cpp",
        "records/result.cpp",
        "records/result_blocks.cpp",
    ]
    setup(
        name="costmodel-probes",
        ext_modules=[Pybind11Extension(
            "_costmodel_probes",
            [str(tests / "native_probes.cpp"), *(str(native / file) for file in sources)],
            include_dirs=[str(native), str(boost_headers.get_include())],
            libraries=[] if sys.platform == "darwin" else ["crypto"],
            cxx_std=20,
        )],
    )


def load():
    # Build outside the checkout. An isolated subprocess keeps compiler imports,
    # build-system settings and temporary files out of the RSS-sensitive tests.
    with TemporaryDirectory() as directory:
        command = [sys.executable, "-IB", str(Path(__file__).resolve()), "build_ext",
                   "--build-lib", directory]
        process = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        if process.returncode:
            raise ImportError(f"Failed to build C++ test fixtures. Install .[test] first.\n{process.stderr}")
        library, = Path(directory).glob("_costmodel_probes.*")
        spec = spec_from_file_location("_costmodel_probes", library)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


if __name__ == "__main__":
    build()
else:
    probes = load()
