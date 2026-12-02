#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module for magnetometric resistivity modelling

@author: giroux

Main reference:

@Article{chen02b,
  author       = {Chen, Jiuping and Haber, Eldad and Oldenburg, Douglas W.},
  journal      = gji,
  title        = {Three-dimensional numerical modelling and inversion of magnetometric resistivity data},
  year         = {2002},
  issn         = {1365-246X},
  number       = {3},
  pages        = {679--697},
  volume       = {149},
  creationdate = {2011-12-05T00:00:00},
  doi          = {10.1046/j.1365-246X.2002.01688.x},
  keywords     = {3-D, forward modelling, inversion, magnetometric resistivity, mineral exploration, MMR},
  owner        = {giroux},
  publisher    = {Blackwell Science Ltd},
  url          = {http://dx.doi.org/10.1046/j.1365-246X.2002.01688.x},
}

"""

import os
from pathlib import Path

os.environ["PETSC_DIR"] = r"C:\Users\obour\GitHub\petsc"
os.environ["PETSC_ARCH"] = "arch-msvc-intelmpi-mkl"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

_dll_directories = [
    Path(r"C:\Users\obour\GitHub\fenicsx-install\bin"),
    Path(r"C:\Users\obour\GitHub\petsc\arch-msvc-intelmpi-mkl\lib"),
    Path(r"C:\Program Files (x86)\Intel\oneAPI\mkl\2026.1\bin"),
    Path(r"C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin"),
    Path(r"C:\Program Files (x86)\Intel\oneAPI\mpi\2021.18\bin"),
    Path(
        r"C:\Program Files (x86)\Intel\oneAPI"
        r"\mpi\2021.18\opt\mpi\libfabric\bin"
    ),
]

_dll_handles = [
    os.add_dll_directory(str(directory))
    for directory in _dll_directories
    if directory.is_dir()
]

# Toujours charger PETSc avant DOLFINx
from petsc4py import PETSc

if not PETSc.Sys.hasExternalPackage("mkl_pardiso"):
    raise RuntimeError("Le PETSc chargé ne contient pas MKL PARDISO.")



import copy
from typing import Iterable

import numpy as np
import scipy.sparse as sp
from scipy.special import legendre_p_all

import os
import sys

# Dossier racine du dépôt : parent du dossier examples
racine = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(racine))

from pymmr.dc import GridDC
# from pymmr.finite_volume import calc_padding, GridFV, MeshFV, Solver
from pymmr.finite_element import GridFE, MeshFE, Solver
from pymmr.legendre import p_prime
from dolfinx import fem, mesh, io
from mpi4py import MPI
from dolfinx.fem.petsc import LinearProblem
# from dolfinx.io import XDMFFile
from dolfinx.io import gmsh as gmshio
from dolfinx.plot import vtk_mesh
import dolfinx.mesh as dmesh
import dolfinx.cpp.mesh
import gmsh
import pyvista as pv
import matplotlib.pyplot as plt
import basix.ufl
from petsc4py import PETSc
import time
import ufl

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / "examples")

# %% class GridMMR

class GridMMR:
    """Grid for magnetometric resistivity modelling.

    Parameters
    ----------
    param_fv : tuple
        parameters to instantiate the finite volume mesh/grid
        if tuple has 3 elements, a grid in built and the elements are
            x : array of float
                Node coordinates along x (m)
            y : array of float
                Node coordinates along y (m)
            z : array of float
                Node coordinates along z (m)
        if tuple has 2 elements, a mesh in built and the elements are
            pts : array of float
            tet: array of int
    units : str, optional
        B-field units
    comm : MPI Communicator, optional
        If None, MPI_COMM_WORLD will be used
    n_threads : int, optional

    Notes
    -----
    - It is possible to compute the DC resistivity response for injection
    dipoles that are different from the source term defined for MMR modeling.
    This has been implemented for allowing joint inversion of MMR & ERT data.
    """

    units_scaling_factors = {'pT': 1.e12, 'nT': 1.e9}

    def __init__(self, param_fv, units='pT', comm=None, n_threads=1, xs=None):
        if len(param_fv) != 3:
            raise ValueError('GridDC: param_fv must have 3 elements')

        if param_fv[0].ndim == 1:
            self.fv = GridFE(param_fv, comm=comm, n_threads=n_threads, xs=xs)
        else:
            self.fv = MeshFE(param_fv, comm=comm, n_threads=n_threads)

        self.dc = GridDC(param_fv, units='mV', comm=comm, n_threads=n_threads, xs=xs)
        self.dc.verbose = 0
        self.acq_checked = False
        self._xs = None
        self._xo = None
        self.xs_u = None
        self.cs_u = None
        self.xo_all = None
        self.ind_back = None
        self.ind_s = None
        self.mask = None
        self.nobs_xs = None
        self.nobs_mmr = 0
        self.units = units
        self._verbose = 0
        self.pod_p1p2 = None
        self.Q_pod_e = None
        self.xs = xs
        print(self.xs)

    @property
    def apply_bc(self):
        return self.dc.apply_bc

    @apply_bc.setter
    def apply_bc(self, val):
        if "dc" in self.__dict__:
            self.dc.apply_bc = val

    @property
    def in_inv(self):
        return self.dc.in_inv

    @in_inv.setter
    def in_inv(self, val):
        if 'dc' in self.__dict__:
            self.dc.in_inv = val

    @property
    def xs(self):
        """Coordinates of injection points for MMR modelling (m)."""
        return self._xs

    @xs.setter
    def xs(self, val):
        if val is None:
            return
        tmp = np.array(val, dtype=np.float64)
        if tmp.ndim == 1:
            if tmp.size == 6:
                tmp = tmp.reshape((1, 6))
            else:
                raise ValueError('Size of source term must be nsrc x 6')
        elif tmp.ndim == 2:
            if tmp.shape[1] != 6:
                raise ValueError('Size of source term must be nsrc x 6')
        else:
            raise ValueError('Size of source term must be nsrc x 6')
        for ns in range(tmp.shape[0]):
            if self.fv.is_inside(tmp[ns, 0], tmp[ns, 1], tmp[ns, 2]) is False or \
               self.fv.is_inside(tmp[ns, 3], tmp[ns, 4], tmp[ns, 5]) is False:
                raise ValueError('Source term outside grid')
        self._xs = tmp
        self.acq_checked = False

    @property
    def xo(self):
        """Coordinates of measurement points (m)."""
        return self._xo

    @xo.setter
    def xo(self, val):
        if val is None:
            return
        tmp = np.array(val, dtype=np.float64)
        if tmp.ndim == 1:
            if tmp.size == 3:
                tmp = tmp.reshape((1, tmp.size))
            else:
                raise ValueError('Observation points should be nobs x 3')
        elif tmp.ndim == 2:
            if tmp.shape[1] != 3:
                raise ValueError('Observation points should be nobs x 3')
        else:
            raise ValueError('Observation points should be nobs x 3')
        for ns in range(tmp.shape[0]):
            if self.fv.is_inside(tmp[ns, 0], tmp[ns, 1], tmp[ns, 2]) is False:
                raise ValueError('Observation points outside grid')
        self._xo = tmp
        self.acq_checked = False

    @property
    def cs(self):
        """Intensity of source current."""
        return self._cs

    @cs.setter
    def cs(self, val):
        self._cs = val

    @property
    def c1c2(self):
        """Coordinates of injection points for DC resistivity modelling (m)."""
        return self.dc.c1c2

    @c1c2.setter
    def c1c2(self, val):
        self.dc.c1c2 = val

    @property
    def p1p2(self):
        """Coordinates of measurement points for DC resistivity modelling (m)."""
        return self.dc.p1p2

    @p1p2.setter
    def p1p2(self, val):
        self.dc.p1p2 = val

    @property
    def units(self):
        return self._units

    @units.setter
    def units(self, val):
        if val not in GridMMR.units_scaling_factors:
            raise ValueError('Wrong units of B-field')
        self._units = val
        self._units_scaling = GridMMR.units_scaling_factors[val]

    @property
    def verbose(self):
        return self._verbose

    @verbose.setter
    def verbose(self, val):
        self._verbose = val
        self.fv.verbose = val
        if val > 2:
            self.dc.verbose = True

    def set_survey_mmr(self, xs: Iterable , xo: Iterable , cs: Iterable | float, pod_e: tuple | float = None) -> None:

        """Set survey variables.

        Parameters
        ----------
        xs : array_like
            Coordinates of injection points (m).
        xo : array_like
            Coordinates of measurement points (m).
        cs : scalar or array_like
            Intensity of current source
        pod_e : tuple
            length of electrical dipoles at measurement points (m).

        Notes
        -----
        - In the current implementation, current intensity values
        must be equal for each injection dipole, i.e. for xs and
        xo combinations involving a common set of xs values.  In
        other words, current values cannot differ for a given injection
        dipole, but can differ for different injection dipoles.
        """
        self.xs = xs
        self.xo = xo
        self.cs = cs
        self._check_cs()
        self.pod_e = pod_e

    def set_survey_ert(self, c1c2, p1p2, cs):
        self.dc.set_survey_ert(c1c2, p1p2, cs)

    def check_acquisition(self):
        """Check consistency of `xs` and `xo`."""
        if self.xs.shape[0] == self.xo.shape[0]:
            # on a des paires dipoles injection - pts de mesure
            self.xs_u, ind = np.unique(self.xs, axis=0, return_index=True)
            self.cs_u = self.cs[ind]
            self.xo_all = np.unique(self.xo, axis=0)
            # on crée l'ordre utilisé par la modélisation
            mod = np.c_[np.kron(self.xs_u, np.ones((self.xo_all.shape[0], 1))),
                        np.kron(np.ones((self.xs_u.shape[0], 1)), self.xo_all)]
            cxin = np.c_[self.xs, self.xo]
            self.ind_back = np.empty((self.xs.shape[0],), dtype=int)
            ind_s = np.empty((mod.shape[0],),
                             dtype=int)  # vecteur pour classer les données dans l'ordre de la modélisation
            self.mask = np.ones((mod.shape[0],), dtype=bool)
            self.nobs_xs = np.empty((self.xs_u.shape[0],), dtype=int)

            for n in np.arange(self.xs.shape[0]):
                i = np.where(np.all(np.tile(cxin[n, :], (mod.shape[0], 1)) == mod, axis=1))[0]
                self.ind_back[n] = i[0]
            for n in np.arange(mod.shape[0]):
                i = np.where(np.all(np.tile(mod[n, :], (cxin.shape[0], 1)) == cxin, axis=1))[0]
                if len(i) == 0:
                    self.mask[n] = False
                else:
                    ind_s[n] = i[0]
            self.ind_s = ind_s[self.mask]
            for n in np.arange(self.xs_u.shape[0]):
                i = np.where(np.all(np.tile(self.xs_u[n, :], (self.xs.shape[0], 1)) == self.xs, axis=1))[0]
                self.nobs_xs[n] = i.size

        else:
            # on va calculer toutes les combinaisons
            self.xs_u = self.xs.copy()
            self.cs_u = self.cs.copy()
            self.xo_all = self.xo.copy()
            self.ind_back = np.arange(self.xs.shape[0] * self.xo.shape[0])
            self.ind_s = np.arange(self.xs.shape[0] * self.xo.shape[0])
            self.mask = np.ones((self.xs.shape[0] * self.xo.shape[0],), dtype=bool)
            self.nobs_xs = self.xo.shape[0] + np.zeros((self.xs.shape[0],), dtype=int)
        self.nobs_mmr = np.sum(self.nobs_xs)

        if self.pod_e is not None:
            pod_e_dx, pod_e_dy, pod_e_dz = self.pod_e
            p1 = self.xo_all.copy()
            pod_p1p2 = [None, None, None]
            if pod_e_dx != 0.0:
                p2 = p1 + np.tile(np.array([[pod_e_dx, 0.0, 0.0]]), (p1.shape[0], 1))
                pod_p1p2[0] = np.c_[p1, p2]
            if pod_e_dy != 0.0:
                p2 = p1 + np.tile(np.array([[0.0, pod_e_dy, 0.0]]), (p1.shape[0], 1))
                pod_p1p2[1] = np.c_[p1, p2]
            if pod_e_dz != 0.0:
                p2 = p1 + np.tile(np.array([[0.0, 0.0, pod_e_dz]]), (p1.shape[0], 1))
                pod_p1p2[2] = np.c_[p1, p2]
            if pod_p1p2[0] is not None or pod_p1p2[1] is not None or pod_p1p2[2] is not None:
                self.pod_p1p2 = pod_p1p2

        self.acq_checked = True

    def set_solver(self, name, atol=1e-9, rtol=1e-5, max_it=1000, precon='0', do_perm=False):
        """Define parameters of solver to be used during forward modelling.

        Parameters
        ----------
        name : `string` or `callable`
            If `string`: name of solver (mumps, pardiso, umfpack, or superlu)
            If `callable`: (iterative solver from scipy.sparse.linalg, e.g. bicgstab)
        atol : float, optional
            Absolute tolerance for the iterative solver
        rtol : float, optional
            Relative tolerance for the iterative solver
        max_it : int, optional
            Max nbr of iteration for the iterative solver
        precon : string, optional
            Apply preconditioning, possible values are 'ilu', 'diag', or '0' for no preconditionning.
        do_perm : bool, optional
            Apply inverse Cuthill-McKee permutation.

        Notes
        -----
        `precon` et `do_perm` are used only with iterative solvers.

        """
        self.dc.fv.set_solver(name, atol, rtol, max_it, precon, do_perm)
        self.fv.set_solver(name, atol, rtol, max_it, precon, do_perm)

    def set_solver_print_level(self, level):
        self.dc.fv.set_solver_print_level(level)
        self.fv.set_solver_print_level(level)

    def set_roi(self, roi):
        """Define region of interest for computing sensitivity or for inversion.

        Parameters
        ----------
        roi : tuple of float
            Tuple holding xmin, xmax, ymin, ymax, zmin, zmax
        """
        # on applique la ROI à la grille DC car la grille MMR contient des
        # noeuds additionnels pour l'air
        self.dc.set_roi(roi)
        self.ind_roi = self.dc.ind_roi

    def data_to_obs(self, data, field_data=True):
        """Rearrange data for inversion."""
        if field_data:
            data = data[self.ind_s, :]
        else:
            data = data[self.mask, :]
        # on veut Bx, ensuite By et finalement Bz dans dobs, en séquence pour chaque src
        d = data[:self.nobs_xs[0], :3].T.reshape(-1, 1)
        i1 = self.nobs_xs[0]
        for i in np.arange(1, self.xs_u.shape[0]):
            d = np.r_[d, data[i1:i1+self.nobs_xs[i], :3].T.reshape(-1, 1)]
            i1 += self.nobs_xs[i]
        return d

    def print_info(self, file=None):
        self.dc.print_info(file)

    def fromVTK(self, fieldname, filename):
        return self.fv.fromVTK(fieldname, filename)

    def fwd_mod(self, sigma, calc_sens=False, keep_solver=False, use_gpu=False):
        """Forward modelling.

        Parameters
        ----------
        sigma : array_like
            Conductivity model (S/m).
        calc_sens : bool, optional
            Calculate sensitivity matrix.
        keep_solver : bool, optional
            Use solver instantiated in a previous `fwd_mod` run.
        use_gpu : bool, optional
            Use GPU for computations.

        Returns
        -------
        data : ndarray
            components Bx, By & Bz (pT)
        sens : ndarray
            Sensitivity matrix if `calc_sens` is True.

        Notes
        -----
        - If `xs` and `xo` have a different number of rows, the response is
        computed for all possible combinations.  If the number of rows are
        equal, the response is computed for the pairs of `xs` and `xo` rows.

        - Matrix A of the MMR system depends only on grid geometry, and it is
        thus not needed to build it at each run if the grid does not change.
        This is useful if a direct solver is used, matrix A must be factorized
        only once.  Option `keep_solver` allows this, matrix A being factorized
        when the solver is instantiated.
        """

        # Matrice d'interpolation Q (Pas sûre qu'elle me sert)
        # Densité de courrant J
        # Champ magnétique B

        self.Q = fem.functionspace(self.fv.domain, ("DG", 0)) # Créer un espace de fonction constante (ordre 0)
        self.V_space = fem.functionspace(self.fv.domain, ("Lagrange", 1)) # Créer un espace de fonction linéaire (ordre 1)
        self.sigma = fem.Function(self.Q) # Sigma fonction de Q
        self.sigma.x.array[:] = sigma
        self.b = fem.petsc.assemble_vector(fem.form(fem.Constant(self.fv.domain, 0.0) * ufl.TestFunction(self.V_space) * ufl.dx))
        self.u, self.v = ufl.TrialFunction(self.V_space), ufl.TestFunction(self.V_space) # Fonction de solution et de poid
        self.a = self.sigma * ufl.dot(ufl.grad(self.u), ufl.grad(self.v)) * ufl.dx # Weak form (intégrale)
        self.a_form = fem.form(self.a) # Change la forme pour l'assemblage en matrice

        # Un seul point de référence pour fixer la constante du potentiel.
        dof_coordinates = self.V_space.tabulate_dof_coordinates()

        reference_point = np.array([
            self.fv.x[0],
            self.fv.y[0],
            -(self.fv.z[-1]-self.fv.z[0]),
        ])

        distance_to_reference = np.linalg.norm(
            dof_coordinates - reference_point,
            axis=1,
        )

        reference_dof = int(np.argmin(distance_to_reference))

        self.dof_ground = np.array(
            [reference_dof],
            dtype=np.int32,
        )

        self.bc_ground = fem.dirichletbc(
            fem.Constant(self.fv.domain, PETSc.ScalarType(0.0)),
            self.dof_ground,
            self.V_space,
        )

        if self.fv.domain.comm.rank == 0:
            print(
                "Point de référence du potentiel :",
                dof_coordinates[reference_dof],
            )

        self.A = None
        print("Début assemblage de la matrice...", flush=True)
        self.A = fem.petsc.assemble_matrix(self.a_form, bcs=[self.bc_ground])
        self.A.assemble()
        print("Assemblage terminé", flush=True) # Assembler la matrice de système
        self.uh = fem.Function(self.V_space) # Matrice de solution (initialisé)

        self.A = fem.petsc.assemble_matrix(self.a_form, bcs=[self.bc_ground])
        self.A.assemble()


        """Injecte +I à A et -I à B sur les nœuds les plus proches."""
        with self.b.localForm() as b_loc:
            b_loc.set(0.0)

        coordinates = self.V_space.tabulate_dof_coordinates()

        def nearest_dof(position: np.ndarray) -> tuple[int, float]:

            distances = np.linalg.norm(
                        coordinates - position,
                        axis=1,
                    )

            dof = int(np.argmin(distances))
            distance = float(distances[dof])

            return dof, distance


        dof_A, distance_A = nearest_dof(self.xs[0, :3]) ###
        dof_B, distance_B = nearest_dof(self.xs[0, 3:]) ###

        if dof_A == dof_B:
            raise RuntimeError(
                "Les deux électrodes ont été associées au même degré de liberté."
            )


        self.b.setValueLocal(
            dof_A,
            PETSc.ScalarType(+self.cs[0]), ###
            addv=PETSc.InsertMode.ADD_VALUES,
        )

        self.b.setValueLocal(
            dof_B,
            PETSc.ScalarType(-self.cs[0]), ###
            addv=PETSc.InsertMode.ADD_VALUES,
        )

        self.b.assemblyBegin()
        self.b.assemblyEnd()

        self.b.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        fem.petsc.apply_lifting(
            self.b,
            [self.a_form],
            bcs=[[self.bc_ground]],
        )

        self.b.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        fem.petsc.set_bc(
            self.b,
            [self.bc_ground],
        )

        self.b.assemblyBegin()
        self.b.assemblyEnd()

        if self.fv.domain.comm.rank == 0:
            print(
                f"Électrode A : dof={dof_A}, "
                f"distance={distance_A:.3f} m, "
                f"position={coordinates[dof_A]}"
            )
            print(
                f"Électrode B : dof={dof_B}, "
                f"distance={distance_B:.3f} m, "
                f"position={coordinates[dof_B]}"
            )

        solver = PETSc.KSP().create(self.fv.domain.comm)
        solver.setOperators(self.A)

        solver_name = 'pardiso'

        pc = solver.getPC()

        if solver_name == "cg_hypre":
            solver.setType("cg")
            pc.setType("hypre")
            pc.setHYPREType("boomeramg")

        elif solver_name == "pardiso":

            solver.setType("preonly")
            pc.setType("lu")
            pc.setFactorSolverType("mkl_pardiso")

        elif solver_name == "cluster_pardiso":

            solver.setType("preonly")
            pc.setType("lu")
            pc.setFactorSolverType("mkl_cpardiso")

        elif solver_name == "mumps":
            solver.setType("preonly")
            pc.setType("lu")
            pc.setFactorSolverType("mumps")

        elif solver_name == "direct_lu":
            solver.setType("preonly")
            pc.setType("lu")

        elif solver_name == "AMG":
            solver.setType("cg")
            pc.setType("gamg")
            solver.setTolerances(rtol=1e-8, max_it=2000)

        else:
            raise ValueError(f"Unknown solver_name: {solver_name}")

        solver.setTolerances(rtol=1e-10, atol=1e-12, max_it=5000)

        self.b.assemblyBegin()
        self.b.assemblyEnd()

        try:
            print("Début de la résolution PARDISO...", flush=True)
            solver.solve(self.b, self.uh.x.petsc_vec)
        except PETSc.Error as e:
            raise RuntimeError(
                f"PETSc failed with solver '{solver_name}'. "
                "Si c'est 'pardiso', PETSc n'est probablement pas compilé avec MKL PARDISO."
            ) from e

        self.uh.x.scatter_forward()

        reason = solver.getConvergedReason()
        its = solver.getIterationNumber()

        if self.fv.domain.comm.rank == 0:
            print(f"Solver: {solver_name}")
            print(f"Iterations: {its}")
            print(f"Convergence reason: {reason}")

        if reason < 0:
            raise RuntimeError(f"Solver failed with PETSc reason {reason}")


        # On calcule la densité de courant J = -sigma * grad(u)
        num_cells = self.fv.domain.topology.index_map(self.fv.domain.topology.dim).size_local
        W_smooth = fem.functionspace(self.fv.domain, ("DG", 0, (self.fv.domain.geometry.dim,)))
        j_smooth = fem.Function(W_smooth)
        j_expr = fem.Expression(-self.sigma * ufl.grad(self.uh), W_smooth.element.interpolation_points, comm=self.fv.domain.comm)
        j_smooth.interpolate(j_expr)
        J = j_smooth.x.array.reshape(-1, 3)[:num_cells]

        # Run after mesh generation, before gmsh.finalize().
        # box_tag is the volume tag returned by gmsh.model.occ.addBox(...).

        faces = self.fv.model.getBoundary(
        [(3, self.fv.volume_tag)],
        oriented=False,
        recursive=False
        )

        tags_list = []
        coords_list = []

        for dim, face_tag in faces:
            tags_list, coords_list, _ = self.fv.model.mesh.getNodes(
            dim=dim,
            tag=face_tag,
            includeBoundary=True,
            returnParametricCoord=False
            )
        
        coords_list = coords_list.reshape(-1, 3)

        # Remove duplicates from nodes shared by adjacent faces.
        surface_tags, indices = np.unique(
        tags_list,
        return_index=True
        )

        surface_xyz = np.vstack(coords_list)[indices]

        z_top = 0.0  # Adapt to your box
        mask = np.isclose(surface_xyz[:, 2], z_top)

        top_tags = surface_tags[mask]
        top_xyz = surface_xyz[mask]
        """
        ## Biot-Savart law to compute magnetic field B from current density J
        mu0 = 4*np.pi*1e-7
        cst = mu0 / (4*np.pi)
        
        pts = np.array(self.fv.centre_voxels()).T
        vols = self.fv.volume_voxels()


        Bx, By, Bz = np.zeros(len(top_xyz)), np.zeros(len(top_xyz)), np.zeros(len(top_xyz))

        for i, obs in enumerate(top_xyz):
            R = obs[None, :] - pts
            r3 = (np.sum(R**2, axis=1))**1.5
            cross = np.cross(J, R)
            Bx[i] = cst * np.sum(cross[:, 0] * vols / r3) * 1e12
            By[i] = cst * np.sum(cross[:, 1] * vols / r3) * 1e12
            Bz[i] = cst * np.sum(cross[:, 2] * vols / r3) * 1e12

        return top_xyz, np.column_stack((Bx, By, Bz))
        """

        # Choose the array backend.
        xp = np
        if use_gpu:
            import cupy as cp
            xp = cp

        # Cell centers, volumes, current density and observation coordinates.
        # J and pts must describe cells in the same order.
        pts = np.asarray(self.fv.centre_voxels()).T
        vols = self.fv.volume_voxels()

        # Transfer inputs once when using the GPU.
        pts_dev = xp.asarray(pts, dtype=xp.float64)
        vols_dev = xp.asarray(vols, dtype=xp.float64)
        J_dev = xp.asarray(J, dtype=xp.float64)
        obs_dev = xp.asarray(top_xyz, dtype=xp.float64)

        n_obs = len(top_xyz)
        n_cells = len(pts)

        B_dev = xp.zeros((n_obs, 3), dtype=xp.float64)

        # Limit temporary memory by batching observations and source cells.
        obs_batch = 16
        cell_batch = 65536

        for i in range(0, n_obs, obs_batch):
            i_end = min(i + obs_batch, n_obs)

            for k in range(0, n_cells, cell_batch):
                k_end = min(k + cell_batch, n_cells)

                # Shape: (observations in batch, cells in batch, 3).
                R = (
                    obs_dev[i:i_end, None, :]
                    - pts_dev[None, k:k_end, :]
                )

                r2 = xp.sum(R * R, axis=2)
                inv_r3 = r2 ** (-1.5)

                # Biot–Savart: (J × R) * volume / |R|³.
                contribution = xp.cross(
                    J_dev[None, k:k_end, :],
                    R,
                )
                contribution *= (
                    vols_dev[None, k:k_end, None]
                    * inv_r3[:, :, None]
                )

                B_dev[i:i_end] += xp.sum(contribution, axis=1)

        # mu0 / (4*pi) = 1e-7; convert teslas to pT.
        B_dev *= 1e5

        # Return NumPy arrays for the existing plotting and CSV code.
        if use_gpu:
            B = cp.asnumpy(B_dev, blocking=True)
        else:
            B = B_dev

        return top_xyz, B


        # if self.fv.nc == self.dc.fv.nc:
        #     self._add_air()

        # if self.xs is None:
        #     raise ValueError('Source term undefined')

        # if self.xo is None:
        #     raise ValueError('Measurement points undefined')

        # if self.verbose and self.fv.comm.rank == 0:
        #     print('\nForward modelling - Magnetometric resistivity')
        #     self.dc.print_info()
        #     if self.fv.solver_A is not None:
        #         self.fv.solver_A.print_info()

        # if calc_sens and not isinstance(self.dc.fv, GridFE):
        #     # tetrahedral meshes lack the face operators used for the sensitivity
        #     raise NotImplementedError('Sensitivity computation implemented only for 3D rectilinear grids')

        # if not self.acq_checked:
        #     self.check_acquisition()

        # if self.in_inv and self.dc.c1c2 is not None:
        #     # joint inversion
        #     res_dc = self.dc.fwd_mod(sigma, calc_sens=calc_sens)

        # c1c2_u_save = copy.copy(self.dc.c1c2_u)
        # cs12_u_save = copy.copy(self.dc.cs12_u)
        # self.dc.c1c2_u = self.xs_u
        # self.dc.cs12_u = self.cs_u
        # self.dc.sort_electrodes = False

        # if self.verbose and self.fv.comm.rank == 0:
        #     print('  Computing interpolation matrices ... ', end='', flush=True)
        # Qx, Qy, Qz = self._build_Q(self.xo_all)
        # if self.pod_p1p2 is not None:
        #     self.Q_pod_e = self._build_Q_pod_e()
        # if self.verbose and self.fv.comm.rank == 0:
        #     print('done.')
        # self.Q = Qx, Qy, Qz

        # # get current density from forward DC modeling
        # if self.verbose and self.fv.comm.rank == 0:
        #     print('  Computing current density ... ', end='', flush=True)
        # # The image of surface electrodes (moved to the first cell centre) improves DC data, but the MMR
        # # field computed from the current density is less accurate with it: not used here (DC data of a
        # # joint inversion, computed above, still use it)
        # # (the voltages returned by this call are not used: no analytic primary field either)
        # images = getattr(self.dc.fv, 'surface_images', None)
        # exact_primary = self.dc.exact_primary
        # if images is not None:
        #     self.dc.fv.surface_images = False
        # self.dc.exact_primary = False
        # try:
        #     _, Jdc = self.dc.fwd_mod(sigma, calc_J=True)
        # finally:
        #     if images is not None:
        #         self.dc.fv.surface_images = images
        #     self.dc.exact_primary = exact_primary
        # u_dc = self.dc.u.copy()

        # if self.verbose and self.fv.comm.rank == 0:
        #     print('done.')

        # Jx = Jdc[:self.dc.fv.nfx, :]
        # Jy = Jdc[self.dc.fv.nfx:(self.dc.fv.nfx+self.dc.fv.nfy), :]
        # Jz = Jdc[(self.dc.fv.nfx+self.dc.fv.nfy):, :]

        # if self.verbose and self.fv.comm.rank == 0:
        #     print('  Solving MMR system')

        # # create MMR source term from Jdc (J is 0 in air)
        # q = np.zeros((self.fv.nf, self.xs_u.shape[0]))
        # for i in range(self.xs_u.shape[0]):
        #     q[:self.dc.fv.nfx, i] = Jx[:, i]
        #     q[self.fv.nfx:(self.fv.nfx+self.dc.fv.nfy), i] = Jy[:, i]
        #     q[(self.fv.nfx+self.fv.nfy):(self.fv.nfx+self.fv.nfy+self.dc.fv.nfz), i] = Jz[:, i]

        # if self.fv.solver_A is None or keep_solver is False:
        #     self.fv.solver_A = Solver(self.fv.get_solver_params(), self._build_A(), verbose=(self.verbose>1))
        # if self.fv.solver_A.A is None:
        #     self.fv.solver_A.A = self._build_A()
        # if self.verbose and self.fv.comm.rank == 0:
        #     total_memory_bytes = self.fv.solver_A.A.data.nbytes + \
        #                          self.fv.solver_A.A.indptr.nbytes + \
        #                          self.fv.solver_A.A.indices.nbytes

        #     print("      Memory footprint of A : {0:4.2f} MB".format(float(total_memory_bytes)/1048576), flush=True)
        # self.u = self.fv.solver_A.solve(q)

        # B = self.C_f @ self.u
        # Bx = self._units_scaling * B[:self.fv.nex, :]
        # By = self._units_scaling * B[self.fv.nex:(self.fv.nex+self.fv.ney), :]
        # Bz = self._units_scaling * B[(self.fv.nex+self.fv.ney):, :]

        # no = self.xo_all.shape[0]
        # data = np.empty((no*q.shape[1], self.xo_all.shape[1]))
        # data[:, 0] = (Qx @ Bx).T.flatten()
        # data[:, 1] = (Qy @ By).T.flatten()
        # data[:, 2] = (Qz @ Bz).T.flatten()

        # if self.Q_pod_e is not None:
        #     data_pod_e = np.empty((no * q.shape[1], self.xo_all.shape[1]))
        #     for n in range(3):
        #         data_pod_e[:, n] = (self.Q_pod_e[n] @ u_dc).T.flatten()
        #     data_pod_e = self.dc._units_scaling * data_pod_e[self.ind_back, :]
        # else:
        #     data_pod_e = None

        # if not self.in_inv:
        #     data = data[self.ind_back, :]
        # else:
        #     self.dc.sort_electrodes = True
        #     data = self.data_to_obs(data, False)

        # if calc_sens:
        #     if self.verbose and self.fv.comm.rank == 0:
        #         print('  Computing sensitivity')
        #         print('    Computing adjoint terms ... ', end='', flush=True)

        #     q = self._adj()
        #     M = self.dc.fv.build_M(sigma)
        #     q_a = self.dc.fv.D @ M @ q
        #     t = np.max(np.abs(q_a), axis=0)
        #     q_a /= np.tile(t, (q_a.shape[0], 1))

        #     if self.verbose and self.fv.comm.rank == 0:
        #         print('    Solving DC adjoint problem ... ', end='', flush=True)
        #     self.dc.fwd_mod(calc_J=False, q=q_a)
        #     if self.verbose and self.fv.comm.rank == 0:
        #         print('done.')

        #     q2 = self.dc.u * np.tile(t, (self.dc.u.shape[0], 1))

        #     if self.verbose and self.fv.comm.rank == 0:
        #         print('    Assembling matrices ... ', end='', flush=True)
        #     sens = np.empty((self.dc.ind_roi.size, self.nobs_mmr*3))
        #     # d(m_f)/d(ln sigma_i) = m_f^2 w_fi / sigma_i, times face volumes from the adjoint (see _adj)
        #     S = sp.diags_array(M.diagonal()**2 * self.dc.fv.volume_faces())
        #     Dm = sp.diags_array(1.0/sigma)

        #     Gf = self.dc.fv.build_G_faces()
        #     for ns in range(self.xs_u.shape[0]):
        #         self._fill_jacobian(ns, sens, u_dc, Dm, S, q, q2, Gf)

        #     if self.verbose and self.fv.comm.rank == 0:
        #         print('done.')

        # if self.verbose and self.fv.comm.rank == 0:
        #     print('End of modelling.')

        # self.dc.c1c2_u = c1c2_u_save
        # self.dc.cs12_u = cs12_u_save
        # if calc_sens:
        #     if self.in_inv and self.dc.c1c2 is not None:
        #         data = np.r_[data, res_dc[0].reshape(-1, 1)]
        #         sens = np.c_[sens, res_dc[1]]
        #     return data, sens
        # else:
        #     if self.in_inv and self.dc.c1c2 is not None:
        #         data = np.r_[data, res_dc.reshape(-1, 1)]
        #     if data_pod_e is not None:
        #         return data, data_pod_e
        #     else:
        #         return data

    def calc_WtW(self, wt, par, m_active, WGx=None, WGy=None, WGz=None, WS=None):
        return self.dc.calc_WtW(wt, par, m_active, WGx, WGy, WGz, WS)

    def calc_reg(self, Q, par, xc, xref, WGx, WGy, WGz, m_active):
        return self.dc.calc_reg(Q, par, xc, xref, WGx, WGy, WGz, m_active)

    def distance_weighting(self, xo, beta):
        return self.dc.fv.distance_weighting(xo, beta)

    def get_roi_nodes(self):
        return self.dc.get_roi_nodes()

    def save_sensitivity(self, sens, basename):
        """Save sensitivity to VTK files.

        Parameters
        ----------
        sens : ndarray
            Sensitivity
        basename : str
            basename for output files (1 per dipole).
        """
        x, y, z = self.dc.get_roi_nodes()
        # grille temporaire pour sauvegarder sens
        g2 = GridFV((x, y, z))
        xo = self.xo[self.ind_s, :]

        # make 1 file for each injection dipole
        for ns in range(self.xs_u.shape[0]):
            if ns == 0:
                i = i0 = 0
            else:
                i = np.sum(self.nobs_xs[:ns])
                i0 = np.sum(self.nobs_xs[:ns] * 3)
            sens_data = {}
            for nr in range(self.nobs_xs[ns]):
                xo_x = xo[i + nr, 0]
                xo_y = xo[i + nr, 1]
                xo_z = xo[i + nr, 2]
                name = '∂d/∂m - Bx: {0:4.1f} {1:4.1f} {2:4.1f}'.format(xo_x, xo_y, xo_z)
                sens_data[name] = sens[:, i0 + nr]
                name = '∂d/∂m - By: {0:4.1f} {1:4.1f} {2:4.1f}'.format(xo_x, xo_y, xo_z)
                sens_data[name] = sens[:, i0 + nr + self.nobs_xs[ns]]
                name = '∂d/∂m - Bz: {0:4.1f} {1:4.1f} {2:4.1f}'.format(xo_x, xo_y, xo_z)
                sens_data[name] = sens[:, i0 + nr + 2 * self.nobs_xs[ns]]

            src = "C1: " + str(self.xs_u[ns, 0]) + " " + str(self.xs_u[ns, 1]) + " " + str(self.xs_u[ns, 2])
            src += ", C2: " + str(self.xs_u[ns, 3]) + " " + str(self.xs_u[ns, 4]) + " " + str(self.xs_u[ns, 5])
            metadata = {"Source dipole": src}
            filename = basename+'_mmr_sens_dip'+str(ns+1)
            g2.toVTK(sens_data, filename, metadata=metadata)

    def _add_air(self, n_const_cells=4, n_crois_cells=15, factor=1.3):
        # add air layers
        dz_air = calc_padding(self.dc.fv.hz[-1], n_cells=n_crois_cells, factor=factor)
        dz_air = np.r_[self.fv.hz[-1]+np.zeros((n_const_cells,)), dz_air]
        z_air = np.cumsum(dz_air)
        self.fv.z = np.r_[self.dc.fv.z, self.dc.fv.z[-1] + z_air]

    def _adj(self):
        Qx, Qy, Qz = self.Q
        Jx = Qx @ self.C_f[:self.fv.nex, :]
        Jy = Qy @ self.C_f[self.fv.nex:self.fv.nex+self.fv.ney, :]
        Jz = Qz @ self.C_f[self.fv.nex+self.fv.ney:, :]

        J = sp.hstack((Jx.T, Jy.T, Jz.T))

        # Adjoint of B = C_f A^-1 P Jdc.  A is not symmetric on non-uniform grids, but diag(Vf) A is,
        # so A^-T = Vf A^-1 Vf^-1.  The left factor Vf (restricted to earth faces) is applied in
        # _fill_jacobian through S.
        J = sp.diags_array(1.0 / self.fv.volume_faces()) @ J

        # earth faces, same mapping as used to build the MMR source term in fwd_mod
        ind_earth = np.r_[np.arange(self.dc.fv.nfx),
                          self.fv.nfx + np.arange(self.dc.fv.nfy),
                          self.fv.nfx + self.fv.nfy + np.arange(self.dc.fv.nfz)]

        q = self.fv.solver_A.solve(J)
        q = q[ind_earth, :]
        return q

    def _build_A(self):
        # average of permeability (scalar for now)
        M_e = M_c = 1. / (4.*np.pi*1e-7)   # ( mu_0 in H/m)

        # curl matrices
        C_e = self.fv.build_C()                # projecting from cell edges to faces
        self.C_f = self.fv.build_C(to_faces=False)  # projecting from cell faces to edges

        # assemble
        A = M_e * C_e @ self.C_f - M_c * self.fv.G @ self.fv.D

        return A

    def _build_Q(self, xo):
        Qx = []
        Qy = []
        Qz = []
        for n in range(xo.shape[0]):
            Qx.append(self.fv.linear_interp(xo[n, 0], xo[n, 1], xo[n, 2], 'ex'))
            Qy.append(self.fv.linear_interp(xo[n, 0], xo[n, 1], xo[n, 2], 'ey'))
            Qz.append(self.fv.linear_interp(xo[n, 0], xo[n, 1], xo[n, 2], 'ez'))
        Qx = sp.vstack(Qx)
        Qy = sp.vstack(Qy)
        Qz = sp.vstack(Qz)
        return Qx, Qy, Qz

    def _build_Q_pod_e(self):
        Q = [None, None, None]

        for n in range(3):
            # make sure electrodes are at least at the depth of the first cell center
            if self.pod_p1p2[n] is not None:
                p1p2 = self.pod_p1p2[n]
                p1p2[:, :3] = self.dc.fv.process_surface_elec(p1p2[:, :3])
                p1p2[:, 3:6] = self.dc.fv.process_surface_elec(p1p2[:, 3:6])

                Q[n] = self.dc.fv.linear_interp(p1p2[:, 0], p1p2[:, 1], p1p2[:, 2])
                Q[n] -= self.dc.fv.linear_interp(p1p2[:, 3], p1p2[:, 4], p1p2[:, 5])
            else:
                Q[n] = sp.csr_array((self.xo_all.shape[0], self.dc.fv.nc))
        return Q

    def _fill_jacobian(self, n, J, u_dc, Dm, S, q, q2, Gf):
        if n == 0:
            i0 = 0
        else:
            i0 = np.sum(self.nobs_xs[:n]*3)
        i1 = i0 + self.nobs_xs[n]*3

        v = sp.diags_array(self.dc.fv.G @ u_dc[:, n])
        Gc = v @ Gf
        # Gc = self.dc.build_G(self.dc.G @ u_dc[:, n])
        A = -Dm @ Gc.T @ S
        # dB/d(ln sigma) = -R A^-1 P [I + M G A_dc^-1 D] d(M G u)/d(ln sigma); transposed with
        # A_dc^-T = Vc A_dc^-1 Vc^-1 and D^T = -Vf G Vc^-1, the second term is + G A_dc^-1 D M q = + G q2
        tmp = A @ q + A @ self.dc.fv.G @ q2

        mask_xs = self.mask[n*self.xo_all.shape[0]:(n+1)*self.xo_all.shape[0]]
        mask_xs = np.r_[mask_xs, mask_xs, mask_xs]
        tmp = tmp[self.dc.ind_roi, :]
        J[:, i0:i1] = self._units_scaling * tmp[:, mask_xs]

    def _check_cs(self):
        """Verify validity of current source intensity."""
        if self.cs is None:
            raise ValueError('Current source undefined')
        if np.isscalar(self.cs):
            self.cs = self.cs + np.zeros((self.xs.shape[0],))
        elif isinstance(self.cs, np.ndarray):
            if self.cs.ndim != 1:
                self.cs = self.cs.flatten()
            if self.cs.size != self.xs.shape[0]:
                raise ValueError('Number of current source should match number of source terms')


def normal_field(c1c2, xo, cs=1.0):
    """Compute normal field at observation points for surface MMR without any topography.

    Parameters
    ----------
    c1c2 : array_like
        Coordinates of source dipoles (source first, sink second) (m).
    xo : array_like
        Coordinates of observation points (m).
    cs : float
        Current intensity (A).

    Returns
    -------
    data : ndarray
        components Bx & By (nT)

    Notes
    -----
    Bz is always 0.

    The horizontal field is azimuthal, ie the following equation applies

    2 pi r curl B_phi = mu I

    and is used to compute the horizontal components.

    """
    r1 = np.sqrt(np.sum((xo - c1c2[:, :3])**2, axis=1))
    r2 = np.sqrt(np.sum((xo - c1c2[:, 3:])**2, axis=1))
    theta1 = np.arctan2(xo[:, 1] - c1c2[:, 1], xo[:, 0] - c1c2[:, 0])
    theta2 = np.arctan2(xo[:, 1] - c1c2[:, 4], xo[:, 0] - c1c2[:, 3])
    # pT.  Returned field is -(B1 phi_1 + B2 phi_2), phi = azimuthal unit vector around each electrode.
    # Current flows along -z below the source (B_phi < 0) and along +z below the sink (B_phi > 0).
    B1 = cs * 1.e-7 / r1 * 1.e12
    B2 = -cs * 1.e-7 / r2 * 1.e12
    return B1 * np.sin(theta1) + B2 * np.sin(theta2), -B1 * np.cos(theta1) - B2 * np.cos(theta2)


class VerticalDyke:
    """
        Compute MMR anomaly for a vertical dyke.

        Reference
        ---------
        Edwards, Lee, Nabighian, 1978. On the theory of magnetometric resistivity (MMR) methods.
        Geophysics, 43(6), 1176-1203.
    """
    def __init__(self, rho1, rho2, rho3, thickness, xd=0.0, n_max=100):
        """
        Parameters
        ----------
        rho1 : float
            Resistivity of leftmost medium.
        rho2 : float
            Resistivity of the dyke.
        rho3 :
            Resistivity of rightmost medium.
        thickness :
            Thickness of the dyke.
        xd : float
            X coordinate of the left flank of the dyke.
        n_max : int
            Upper limit of summations. Default is 100.
        """
        self.rho1 = rho1
        self.rho2 = rho2
        self.rho3 = rho3
        self.d = thickness
        self.xd = xd
        self.n_max = n_max

        self.k12 = ( rho1 - rho2 ) / ( rho1 + rho2 )
        self.k13 = ( rho1 - rho3 ) / ( rho1 + rho3 )
        self.k32 = ( rho3 - rho2 ) / ( rho3 + rho2 )

    @property
    def n_max(self):
        return self.n[-1]

    @n_max.setter
    def n_max(self, n_max):
        self.n = np.arange(n_max+1)

    def fwd_mod(self, xo, xs, cs=1.0):
        """
        Forward MMR solution

        Parameters
        ----------
        xo : array_like
            X,Y,Z coordinates of observation points (m).
        xs : float
            X coordinate of current electrode (m).
        cs : float
            Current intensity (A).

        Returns
        -------
            Vertical B-field anomaly (nT).

        Notes
        -----
        Solution from pages 1187-1188 and thesis of Boggs
        """
        b = xs - self.xd         # electrode location relative to dyke
        x = xo[:, 0] - self.xd   # x coord of observation pt relative to dyke
        y = xo[:, 1]             # y coord of observation pt
        y2 = y*y

        # indices for the 3 regions
        ind1 = x < 0.0
        ind2 = np.logical_and(x >= 0.0, x <= self.d)
        ind3 = x > self.d

        mu = 12.566370614359172e-7

        tmp0 = mu * cs / (4 * np.pi * y)
        # 2 (n+1) d - b - x
        tmp1 = 2. * (np.tile(self.n, (x.size, 1))+1.)*self.d - b - np.tile(x.reshape(-1, 1), (1, self.n.size))
        # 2 (n+1) d + b - x
        tmp2 = 2. * (np.tile(self.n, (x.size, 1))+1.)*self.d + b - np.tile(x.reshape(-1, 1), (1, self.n.size))
        tmp3 = b - x
        # 2 n d + b + x
        tmp4 = 2. * np.tile(self.n, (x.size, 1)) * self.d + b + np.tile(x.reshape(-1, 1), (1, self.n.size))
        # 2 (n+1) d - b + x
        tmp5 = 2. * (np.tile(self.n, (x.size, 1)) + 1.)*self.d - b + np.tile(x.reshape(-1, 1), (1, self.n.size))
        tmp6 = -b - x
        # 2 (n+1) d + b + x
        tmp7 = 2. * (np.tile(self.n, (x.size, 1)) + 1.) * self.d + b + np.tile(x.reshape(-1, 1), (1, self.n.size))
        # 2 n d - b + x
        tmp8 = 2. * np.tile(self.n, (x.size, 1)) * self.d - b + np.tile(x.reshape(-1, 1), (1, self.n.size))

        y2t = np.tile(y2.reshape(-1, 1), (1, self.n.size))

        # case a: electrode within the dyke
        if 0.0 <= b <= self.d:
            Bz1 = tmp0 * (
                self.k13 + (1. - self.k12) * self.k32 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp1 / np.sqrt(y2t + tmp1 * tmp1), axis=1) +
                    self.k12 * np.sum((self.k12 * self.k32) ** self.n * tmp2 / np.sqrt(y2t + tmp2 * tmp2), axis=1)
                )
                - self.k12 * tmp3 / np.sqrt(y2 + tmp3 * tmp3)
            )

            Bz2 = tmp0 * (
                self.k13 + self.k32 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp1 / np.sqrt(y2t + tmp1 * tmp1), axis=1) +
                    self.k12 * np.sum((self.k12 * self.k32) ** self.n * tmp2 / np.sqrt(y2t + tmp2 * tmp2), axis=1)
                ) -
                self.k12 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp4 / np.sqrt(y2t + tmp4 * tmp4), axis=1) +
                    self.k32 * np.sum((self.k12 * self.k32) ** self.n * tmp5 / np.sqrt(y2t + tmp5 * tmp5), axis=1)
                )
            )

            Bz3 = tmp0 * (
                self.k13 - (1. - self.k32) * self.k12 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp4 / np.sqrt(y2t + tmp4 * tmp4), axis=1) +
                    self.k32 * np.sum((self.k12 * self.k32) ** self.n * tmp5 / np.sqrt(y2t + tmp5 * tmp5), axis=1)
                ) +
                self.k32 * -tmp3 / np.sqrt(y2 + tmp3 * tmp3)
            )
        else:   # electrode external to dyke
            Bz1 = tmp0 * (
                self.k13 + (1. - self.k12*self.k12) * self.k32 *
                    np.sum((self.k12 * self.k32) ** self.n * tmp1 / np.sqrt(y2t + tmp1 * tmp1), axis=1) -
                self.k12 * tmp6 / np.sqrt(y2 + tmp6 * tmp6)
            )

            Bz2 = tmp0 * (
                self.k13 + (1. + self.k12) * self.k32 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp1 / np.sqrt(y2t + tmp1 * tmp1), axis=1) -
                    self.k12 * np.sum((self.k12 * self.k32) ** self.n * tmp5 / np.sqrt(y2t + tmp5 * tmp5), axis=1)
                ) -
                self.k12 * -tmp3 / np.sqrt(y2 + tmp3 * tmp3)
            )

            # TODO double check next equation
            Bz3 = tmp0 * (
                self.k13 - (1. - self.k32) * self.k12 * (
                    np.sum((self.k12 * self.k32) ** self.n * tmp8 / np.sqrt(y2t + tmp8 * tmp8), axis=1) #+
#                    self.k32 * np.sum((self.k12 * self.k32) ** self.n * tmp7 / np.sqrt(y2t + tmp7 * tmp7), axis=1)
                )
                + self.k32 * -tmp6 / np.sqrt(y2 + tmp6 * tmp6)     # sign of tmp6 changed from thesis of Boggs
            )

        Bz1[np.logical_not(ind1)] = 0.0
        Bz2[np.logical_not(ind2)] = 0.0
        Bz3[np.logical_not(ind3)] = 0.0

        return 1.e9 * (Bz1 + Bz2 + Bz3)


class HemisphericalDepression:
    """Compute MMR anomaly for a half-sphere.

    Reference
    ---------

    """

    def __init__(self, rho0, rho1, a, b, n_max=100):
        """Initialize a HemisphericalDepression object.

        Parameters
        ----------
        rho0 : float
            Resistivity of host rock
        rho1 : float
            Resistivity of hemispherica depression
        a: float
            Radius of the hemispherical depression
        b: float
            Y coordinate of the hemispherical depression center
        n_max: int
            Upper limit of summations. Default is 100.

        Notes
        -----
        The solution given by Edwards and Nabighian considers that X-coordonate of both the current electrode and the
        center of the hemispherical depression are equal to zero, and that the current electrode is at (0, 0).
        """
        self.rho0 = rho0
        self.rho1 = rho1
        self.a = a
        self.b = b
        self.n_max = n_max

    @property
    def n_max(self):
        return self.n[-1]

    @n_max.setter
    def n_max(self, n_max):
        self.n = np.arange(1, n_max+1)

    def fwd_mod_cond(self, xo, cs=1.0):
        """Forward MMR solution for a conductive depression

        Parameters
        ----------
        xo : array_like
            X,Y,Z coordinates of observation points (m).
        cs : float
            Current intensity (A).

        Returns
        -------
            Vertical B-field anomaly (nT).

        Notes
        -----
        The current electrode is assumed to be located at (0, 0).
        """
        r = np.sqrt(xo[:, 0] ** 2 + (xo[:, 1] + self.b) ** 2)
        sin_theta = xo[:, 0] / r
        cos_theta = (xo[:, 1] + self.b) / r

        mu = 12.566370614359172e-7

        A = mu * cs * sin_theta / (4 * np.pi)

        ind_d = r <= self.a

        if self.a > np.abs(self.b):  # electrode inside depression
            raise ValueError

        # field in depression
        tmp = r/self.b
        Bz1 = A/self.b * (cos_theta - (cos_theta - tmp) /
                          np.sqrt(1 - 2*tmp*cos_theta + tmp**2))

        # field in host rock
        tmp = self.a**2/(r*self.b)
        Bz0 = A*self.a / (r*self.b) * (cos_theta - (cos_theta - tmp) /
                                       np.sqrt(1 - 2*tmp*cos_theta + tmp**2))

        Bz1[np.logical_not(ind_d)] = 0.0
        Bz0[ind_d] = 0.0

        return 1.e9 * (Bz0 + Bz1)


    def fwd_mod(self, xo, cs=1.0):
        """Forward MMR solution

        Parameters
        ----------
        xo : array_like
            X,Y,Z coordinates of observation points (m).
        cs : float
            Current intensity (A).

        Returns
        -------
            Vertical B-field anomaly (nT).

        Notes
        -----
        The current electrode is assumed to be located at (0, 0).
        """
        r = np.sqrt(xo[:, 0] ** 2 + (xo[:, 1] + self.b) ** 2)
        sin_theta = xo[:, 0] / r
        cos_theta = (xo[:, 1] + self.b) / r
        sin_theta[r==0.0] = 0.0
        cos_theta[r == 0.0] = 1.0

        Cn = (self.rho1 - self.rho0) / ((self.n + 1) * self.rho1 + self.n * self.rho0)
        Cn = np.tile(Cn.reshape(-1, 1), (1, r.size))
        mu = 12.566370614359172e-7

        tmp0 = mu * cs * sin_theta / ( 4 * np.pi * r)
        tmp0[r==0] = 0.0
        tmp1 = p_prime(self.n.astype(np.int32), cos_theta)

        ind_d = r <= self.a

        if self.a < np.abs(self.b):  # electrode outside depression
            # field in depression
            Bz1 = -tmp0 * np.sum(Cn * (np.tile(r, (self.n.size, 1))/self.b)**(np.tile(self.n.reshape(-1,1), (1, r.size)) + 1) * tmp1, axis=0)
            # field in host rock
            Bz0 = -tmp0 * np.sum(Cn * (self.a/np.tile(r, (self.n.size, 1)))**np.tile(self.n.reshape(-1,1), (1, r.size)) *
                                (self.a / self.b)**(np.tile(self.n.reshape(-1,1), (1, r.size)) + 1) * tmp1, axis=0)
        else:
            Bz1 = -tmp0 * np.sum(Cn * (np.tile(r, (self.n.size, 1))/self.a)**(np.tile(self.n.reshape(-1,1), (1, r.size)) + 1) *
                                 (self.b / self.a)**np.tile(self.n.reshape(-1,1), (1, r.size)) * tmp1, axis=0)
            Bz0 = -tmp0 * np.sum(Cn * (self.b / np.tile(r, (self.n.size, 1)))**np.tile(self.n.reshape(-1,1), (1, r.size)) * tmp1, axis=0)

        Bz1[np.logical_not(ind_d)] = 0.0
        Bz0[ind_d] = 0.0

        return 1.e9 * (Bz0 + Bz1)
