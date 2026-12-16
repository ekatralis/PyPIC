#----------------------------------------------------------------------
#                                                                      
#                           CERN                                       
#                                                                      
#     European Organization for Nuclear Research                       
#                                                                      
#     
#     This file is part of the code:
#                                                                      
# 
#                  PyPIC Version 2.4.5                     
#                  
#                                                                       
#     Author and contact:   Giovanni IADAROLA 
#                           BE-ABP Group                               
#                           CERN                                       
#                           CH-1211 GENEVA 23                          
#                           SWITZERLAND  
#                           giovanni.iadarola@cern.ch                  
#                                                                      
#                contact:   Giovanni RUMOLO                            
#                           BE-ABP Group                               
#                           CERN                                      
#                           CH-1211 GENEVA 23                          
#                           SWITZERLAND  
#                           giovanni.rumolo@cern.ch                    
#                                                                      
#
#                                                                      
#     Copyright  CERN,  Geneva  2011  -  Copyright  and  any   other   
#     appropriate  legal  protection  of  this  computer program and   
#     associated documentation reserved  in  all  countries  of  the   
#     world.                                                           
#                                                                      
#     Organizations collaborating with CERN may receive this program   
#     and documentation freely and without charge.                     
#                                                                      
#     CERN undertakes no obligation  for  the  maintenance  of  this   
#     program,  nor responsibility for its correctness,  and accepts   
#     no liability whatsoever resulting from its use.                  
#                                                                      
#     Program  and documentation are provided solely for the use  of   
#     the organization to which they are distributed.                  
#                                                                      
#     This program  may  not  be  copied  or  otherwise  distributed   
#     without  permission. This message must be retained on this and   
#     any other authorized copies.                                     
#                                                                      
#     The material cannot be sold. CERN should be  given  credit  in   
#     all references.                                                  
#----------------------------------------------------------------------

import hashlib
from pathlib import Path
import sysconfig

import numpy as np
import xobjects as xo

from ._version import __version__
#~ from abc import abstractmethod, ABCMeta

na = lambda x:np.array([x])

_kernels = {
    "compute_sc_rho": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="nel_mp"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="bias_y"),
            xo.Arg(xo.Float64, name="dx"),
            xo.Arg(xo.Float64, name="dy"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Int64, name="Nyg"),
            xo.Arg(xo.Float64, pointer=True, name="rho"),
        ],
        n_threads="N_mp",
    ),
    "int_field": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_mp"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="bias_y"),
            xo.Arg(xo.Float64, name="dx"),
            xo.Arg(xo.Float64, name="dy"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="efx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="efy"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Int64, name="Nyg"),
            xo.Arg(xo.Float64, pointer=True, name="Ex_n"),
            xo.Arg(xo.Float64, pointer=True, name="Ey_n"),
        ],
        n_threads="N_mp",
    ),
    "int_field_border": xo.Kernel(
        args=[
            xo.Arg(xo.Int64, name="N_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="x_mp"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="y_mp"),
            xo.Arg(xo.Float64, name="bias_x"),
            xo.Arg(xo.Float64, name="bias_y"),
            xo.Arg(xo.Float64, name="dx"),
            xo.Arg(xo.Float64, name="dy"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="efx"),
            xo.Arg(xo.Float64, pointer=True, const=True, name="efy"),
            xo.Arg(xo.Int8, pointer=True, const=True, name="inside_mat"),
            xo.Arg(xo.Int64, name="Nxg"),
            xo.Arg(xo.Int64, name="Nyg"),
            xo.Arg(xo.Float64, pointer=True, name="Ex_n"),
            xo.Arg(xo.Float64, pointer=True, name="Ey_n"),
        ],
        n_threads="N_mp",
    ),
}

# The header is passed as a file (not an #include line) so that the source text, and
# with it the CuPy kernel cache key, changes whenever the header changes
_sources = [Path(__file__).parent / 'headers' / 'scatter_gather.h']


def prebuilt_module_name(openmp=False):
    """Name of the serial or OpenMP CPU kernel module compiled at installation. It contains a
    hash of the sources, the xobjects headers they include and the kernel signatures, so a stale
    module is never loaded."""
    sha = hashlib.sha256()
    for source in _sources + sorted((Path(xo.__file__).parent / 'headers').glob('*.h')):
        sha.update(source.read_bytes())
    for name, kernel in _kernels.items():
        sha.update(repr((name, [(a.atype.__name__, a.pointer, a.const, a.name) for a in kernel.args])).encode())
    return ('pypic_kernels_omp_' if openmp else 'pypic_kernels_cpu_') + sha.hexdigest()[:16]


def build_prebuilt_kernels(directory, openmp=False):
    """Compile the serial or OpenMP CPU kernels into `directory` (called by setup.py at installation)."""
    xo.ContextCpu(omp_num_threads='auto' if openmp else 0).build_kernels(
        _kernels, module_name=prebuilt_module_name(openmp), containing_dir=directory, sources=_sources)


qe=1.602176565e-19;
eps0=8.8541878176e-12;

_legacy_solver_names = {'klu': 'PyKLU', 'scipy_slu': 'scipySLU', 'cupy_splu': 'cupySLU', 'luLU': 'CachedSLU'}


class PyPIC_Scatter_Gather(object):
    #__metadata__ = ABCMeta

    def __init__(self, x_aper=None, y_aper=None, dx=None, dy=None, xg=None, yg=None, 
                x_min=None, x_max=None, y_min=None, y_max=None, *args, context=xo.context_default, **kwargs):

        print(f'PyPIC Version {__version__}')

        self.context = context
        self._add_kernels()

        if xg is not None and yg is not None:
            assert(x_aper is None and y_aper is None and dx is None and dy is None)
            assert(x_min is None and x_max is None and y_min is None and y_max is None)

            Nxg=len(xg);
            bias_x=min(xg);

            Nyg=len(yg);
            bias_y=min(yg);
            
            dx = xg[1]-xg[0]
            dy = yg[1]-yg[0]

        elif dx is not None and dy is not None:
            assert(xg is None and yg is None)
            # box given
            if x_min is not None and x_max is not None and y_min is not None and y_max is not None:
                assert(x_aper is None and y_aper is None)

                x_aper = (x_max-x_min)/2.
                x_center = (x_max+x_min)/2.

                y_aper = (y_max-y_min)/2.
                y_center = (y_max+y_min)/2.
            # aperture given
            elif x_aper is not None and y_aper is not None:
                assert(x_min is None and x_max is None and y_min is None and y_max is None)

                x_center = 0.
                y_center = 0.

            else:
                raise ValueError('x_aper and y_aper, or x_min, x_max and y_min, y_max must be specified!!!')

            xg=np.arange(0, x_aper+5.*dx,dx,float)  
            xgr=xg[1:]
            xgr=xgr[::-1]#reverse array
            xg=np.concatenate((-xgr,xg),0)
            xg = xg + x_center
            Nxg=len(xg);
            bias_x=min(xg);

            yg=np.arange(0,y_aper+4.*dy,dy,float)  
            ygr=yg[1:]
            ygr=ygr[::-1]#reverse array
            yg=np.concatenate((-ygr,yg),0)
            yg = yg + y_center
            Nyg=len(yg);
            bias_y=min(yg);	

        else:
            raise ValueError('dx and dy, or xg and yg must be specified!!!')


        self.dx = dx
        self.xg = xg
        self.Nxg = Nxg
        self.bias_x = bias_x
        self.dy = dy
        self.yg = yg
        self.Nyg = Nyg
        self.bias_y = bias_y

                        
    def _add_kernels(self):
        # Compiled on the first call; prebuilt for CPU contexts
        if 'compute_sc_rho' not in self.context.kernels:
            module_name = prebuilt_module_name(getattr(self.context, 'openmp_enabled', False))
            here = Path(__file__).parent
            if (isinstance(self.context, xo.ContextCpu) and not xo.settings.force_kernel_compilation
                    and (here / (module_name + sysconfig.get_config_var('EXT_SUFFIX'))).exists()):
                try:
                    self.context.kernels.update(self.context.kernels_from_file(module_name, _kernels, containing_dir=here))
                except ImportError:  # e.g. its OpenMP library moved with the environment
                    pass
            if 'compute_sc_rho' not in self.context.kernels:
                self.context.add_kernels(sources=_sources, kernels=_kernels)

    def __setstate__(self, state):
        # A restored (unpickled) context has no compiled kernels
        self.__dict__.update(state)
        self._add_kernels()

    def build_sparse_solver(self):
        # Factorizes self.Asel with the solver that xobjects chooses for the context,
        # unless self.sparse_solver forces one (names used before xobjects are accepted)
        force_solver = _legacy_solver_names.get(self.sparse_solver, self.sparse_solver)
        self.luobj = xo.sparse.factorized_sparse_solver(self.Asel, force_solver=force_solver, context=self.context)
        print('Sparse solver: %s' % type(self.luobj).__name__)

    #@profile
    def scatter(self, x_mp, y_mp, nel_mp, charge = -qe, flag_add=False):
        
        if not (len(x_mp)==len(y_mp)==len(nel_mp)):
            raise ValueError('x_mp, y_mp, nel_mp should have the same length!!!')
        
        rho = self.context.zeros((self.Nxg, self.Nyg))
        if len(x_mp)>0:
            self.context.kernels.compute_sc_rho(N_mp=len(x_mp), x_mp=x_mp, y_mp=y_mp, nel_mp=nel_mp,
                                                bias_x=self.bias_x, bias_y=self.bias_y, dx=self.dx, dy=self.dy,
                                                Nxg=self.Nxg, Nyg=self.Nyg, rho=rho)

        if flag_add:
            self.rho+=charge*rho/(self.dx*self.dy);
        else:
            self.rho=charge*rho/(self.dx*self.dy);

         
    def gather(self, x_mp, y_mp):
        
        if not (len(x_mp)==len(y_mp)):
            raise ValueError('x_mp, y_mp should have the same length!!!')

        return self._int_field(x_mp, y_mp, self.efx, self.efy)
        
    def gather_phi(self, x_mp, y_mp):
        
        if not (len(x_mp)==len(y_mp)):
            raise ValueError('x_mp, y_mp should have the same length!!!')

        return self._int_field(x_mp, y_mp, self.phi, self.phi)[0]
        
    def gather_rho(self, x_mp, y_mp):
        
        if not (len(x_mp)==len(y_mp)):
            raise ValueError('x_mp, y_mp should have the same length!!!')

        return self._int_field(x_mp, y_mp, self.rho, self.rho)[0]

    def _int_field(self, x_mp, y_mp, efx, efy, inside_mat=None):
        # Bilinear interpolation of grid quantities at the particle positions,
        # restricted to the nodes inside the chamber when inside_mat is given
        Ex_n, Ey_n = self.context.zeros(len(x_mp)), self.context.zeros(len(x_mp))
        if len(x_mp) == 0:
            return Ex_n, Ey_n
        xp = self.context.nplike_lib
        kwargs = dict(N_mp=len(x_mp), x_mp=x_mp, y_mp=y_mp, bias_x=self.bias_x, bias_y=self.bias_y,
                      dx=self.dx, dy=self.dy, efx=xp.ascontiguousarray(efx), efy=xp.ascontiguousarray(efy),
                      Nxg=self.Nxg, Nyg=self.Nyg, Ex_n=Ex_n, Ey_n=Ey_n)
        if inside_mat is None:
            self.context.kernels.int_field(**kwargs)
        else:
            self.context.kernels.int_field_border(inside_mat=inside_mat, **kwargs)
        return Ex_n, Ey_n

    #@abstractmethod
    def solve(self, *args, **kwargs):
        '''Computes the electric field maps from the stored 
        charge distribution (self.rho) and stores them in
        self.efx, self.efy.'''
        pass
        
    #@profile
    def scatter_and_solve(self, x_mp, y_mp, nel_mp, charge = -qe, flag_add=False):
        self.scatter(x_mp, y_mp, nel_mp, charge, flag_add)
        self.solve()


    def _solve_for_states(self,*args, **kwargs):
        raise ValueError('I am a state, I cannot solve!')
