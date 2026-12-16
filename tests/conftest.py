import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import pytest

REFERENCE = Path(__file__).parent / 'reference'


@pytest.fixture(scope='session')
def fortran_reference(tmp_path_factory):
    """The Fortran routines replaced by the xobjects kernels (tests/reference, as released
    in v2.5.1), compiled into one module for the test session."""
    if shutil.which(os.environ.get('FC', 'gfortran')) is None:
        pytest.skip('the Fortran reference routines need a Fortran compiler')
    directory = tmp_path_factory.mktemp('reference')
    subprocess.run([sys.executable, '-m', 'numpy.f2py', '-c', '--backend', 'meson', '-m', 'reference_fortran',
                    *map(str, sorted(REFERENCE.glob('*.f')))], cwd=directory, check=True, capture_output=True)
    path = directory / ('reference_fortran' + sysconfig.get_config_var('EXT_SUFFIX'))
    spec = importlib.util.spec_from_file_location('reference_fortran', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
