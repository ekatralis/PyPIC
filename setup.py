"""Native extension builds; package metadata lives in pyproject.toml."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # the kernels of this source tree
from PyPIC import PyPIC_Scatter_Gather as kernels


class F2PyBuildExt(build_ext):
    """Let setuptools manage placement and editable installs of the F2PY modules and prebuilt kernels."""

    def build_extensions(self):
        super().build_extensions()
        # Leave out the OpenMP kernels if they could not be built (see build_extension)
        self.extensions = [ext for ext in self.extensions if ext.name not in kernels_openmp
                           or Path(self.get_ext_fullpath(ext.name)).exists()]

    def build_extension(self, ext):
        if ext.name in kernels_openmp:
            openmp = kernels_openmp[ext.name]
            try:
                kernels.build_prebuilt_kernels(Path(self.get_ext_fullpath(ext.name)).parent, openmp)
            except Exception as exc:
                if not openmp:
                    raise
                # e.g. a compiler without OpenMP: the OpenMP kernels are then compiled when used
                print(f'Not prebuilding the OpenMP kernels: {exc}')
            return
        module_name = ext.name.rsplit('.', 1)[-1]
        sources = [str(Path(source).resolve()) for source in ext.sources]
        destination = Path(self.get_ext_fullpath(ext.name)).resolve()
        build_dir = Path(self.build_temp).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        # A fresh directory prevents an old binary from masking a failed build.
        with tempfile.TemporaryDirectory(prefix=ext.name + '-', dir=build_dir) as tmp:
            command = [sys.executable, '-m', 'numpy.f2py', '-c',
                       '--backend', 'meson', '-m', module_name, *sources]
            try:
                subprocess.run(command, cwd=tmp, check=True)
            except subprocess.CalledProcessError as exc:
                raise CompileError(
                    f'Failed to build {ext.name}. A C and Fortran compiler '
                    'must be available; see README.md for installation details.'
                ) from exc
            binary = Path(tmp) / self.get_ext_filename(module_name)
            if not binary.is_file():
                raise CompileError(f'F2PY did not produce the expected file: {binary}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(binary, destination)


extensions = [
    Extension('PyPIC.' + name, ['PyPIC/fortran/' + source])
    for name, source in [
        ('errffor', 'errfff.f'),
    ]
]

# Serial and OpenMP CPU kernels compiled at installation, so that runs do not compile them
# (see PyPIC/PyPIC_Scatter_Gather.py)
kernels_openmp = {'PyPIC.' + kernels.prebuilt_module_name(openmp): openmp for openmp in (False, True)}
extensions += [Extension(name, [str(source.relative_to(ROOT)) for source in kernels._sources])
               for name in kernels_openmp]

setup(ext_modules=extensions, cmdclass={'build_ext': F2PyBuildExt})
