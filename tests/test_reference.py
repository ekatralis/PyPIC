"""Compare the xobjects kernels with the Fortran routines they replaced (see conftest.py),
called as PyPIC called them before."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

from PyPIC.PyPIC_Scatter_Gather import PyPIC_Scatter_Gather, qe

for_all_kernel_contexts = for_all_test_contexts(excluding=('ContextPyopencl',))


def assert_matches(test_context, result, expected):
    """Bit-identical on the serial CPU context; elsewhere equal up to rounding (order of the
    atomic sums, fused multiply-adds on the GPU)."""
    result = test_context.nparray_from_context_array(result)
    if isinstance(test_context, xo.ContextCpu) and not test_context.openmp_enabled:
        assert_array_equal(result, expected)
    else:
        assert_allclose(result, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())


def setup(test_context, margin=3, n_mp=10_000):
    # Particles up to `margin` cells outside the grid, which both the Fortran and the kernels skip
    rng = np.random.default_rng(0)
    pic = PyPIC_Scatter_Gather(xg=-0.02 + 1e-3 * np.arange(41), yg=-0.01 + 7e-4 * np.arange(31), context=test_context)
    x = rng.uniform(pic.xg[0] - margin * pic.dx, pic.xg[-1] + margin * pic.dx, n_mp)
    y = rng.uniform(pic.yg[0] - margin * pic.dy, pic.yg[-1] + margin * pic.dy, n_mp)
    efx, efy = rng.normal(size=(2, pic.Nxg, pic.Nyg))
    return pic, x, y, efx, efy, rng


@for_all_kernel_contexts
def test_scatter_matches_fortran(test_context, fortran_reference):
    pic, x, y, _, _, rng = setup(test_context)
    nel = rng.uniform(0.5, 2., len(x))
    rho = fortran_reference.compute_sc_rho(x, y, nel, pic.bias_x, pic.bias_y, pic.dx, pic.dy, pic.Nxg, pic.Nyg)

    pic.scatter(*(test_context.nparray_to_context_array(a) for a in (x, y, nel)))
    assert_matches(test_context, pic.rho, -qe * rho / (pic.dx * pic.dy))


@for_all_kernel_contexts
def test_gather_matches_fortran(test_context, fortran_reference):
    pic, x, y, efx, efy, _ = setup(test_context)
    expected = fortran_reference.int_field(x, y, pic.bias_x, pic.bias_y, pic.dx, pic.dy, efx, efy)

    pic.efx, pic.efy = (test_context.nparray_to_context_array(a) for a in (efx, efy))
    result = pic.gather(*(test_context.nparray_to_context_array(a) for a in (x, y)))
    for res, exp in zip(result, expected):
        assert_matches(test_context, res, exp)


@for_all_kernel_contexts
def test_gather_with_border_matches_fortran(test_context, fortran_reference):
    # This Fortran routine reads inside_mat before checking the grid bounds: particles inside only
    pic, x, y, efx, efy, rng = setup(test_context, margin=0)
    inside = (rng.uniform(size=(pic.Nxg, pic.Nyg)) < 0.8).astype(np.int8)
    expected = fortran_reference.int_field_border(x, y, pic.bias_x, pic.bias_y, pic.dx, pic.dy, efx, efy, inside)

    result = pic._int_field(*(test_context.nparray_to_context_array(a) for a in (x, y, efx, efy, inside)))
    for res, exp in zip(result, expected):
        assert_matches(test_context, res, exp)
