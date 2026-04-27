import numpy as np
from numpy.polynomial.hermite import hermgauss
from itertools import product
from scipy.linalg import eigh
from scipy.sparse import kron, diags, identity, csc_matrix
from scipy.sparse.linalg import eigsh


def Laplacian_FD(N, h):
    """
    Equally spaced grid central difference Laplacian (1D).
    """
    main_diag = -2.0 * np.ones(N)
    off_diag = np.ones(N - 1)
    L = diags([off_diag, main_diag, off_diag], [-1, 0, 1], format='csc')
    return L / (h ** 2)


class FD_Solver:
    def __init__(self, dimensions=1, meshs=[100], h=[0.1], potential=None):
        self.dimensions = dimensions
        self.meshs = meshs
        self.h = h

        self.r_nodes = []
        self.r_physdist = []

        # Build grid points using uniform spacing (LMM-style)
        for i in range(dimensions):
            N = meshs[i]
            dx = h[i]
            x = np.linspace(-(N//2)*dx, (N//2)*dx, N)
            self.r_nodes.append(x)
            self.r_physdist.append(x)

        # Build kinetic operator using Kronecker sum
        Hd_list = []
        for i in range(dimensions):
            N = meshs[i]
            dx = h[i]
            Ld = Laplacian_FD(N, dx)
            T_small = -0.5 * Ld
            Hd_list.append(csc_matrix(T_small))

        self.T = None
        for d in range(dimensions):
            kron_parts = [
                Hd_list[d] if j == d else identity(meshs[j], format='csc')
                for j in range(dimensions)
            ]
            Td = kron_parts[0]
            for j in range(1, len(kron_parts)):
                Td = kron(Td, kron_parts[j], format='csc')
            self.T = Td if self.T is None else self.T + Td

        grids = np.meshgrid(*self.r_physdist, indexing="ij")
        V_flat = potential(*grids).flatten() if potential else 0
        self.V = diags(V_flat, format='csc')

        self.H = self.T + self.V

    def function_mat(self, func=None):
        grids = np.meshgrid(*self.r_physdist, indexing="ij")
        V_flat = func(*grids).flatten() if func else 0
        self.V = diags(V_flat, format='csc')
        return self.V

    def solve(self, k=6):
        E, psi = eigsh(self.H, k=k, which='SM')
        return E, psi.T



def LMM_Laplacian(N, x_nodes):
    C = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                C[i, j] = (2 * N + 1 - x_nodes[i] ** 2) / 3.0
            else:
                C[i, j] = (-1) ** (i - j) * 2.0 / (x_nodes[i] - x_nodes[j]) ** 2
    return C


class LMM_Hermite_Solver:
    def __init__(self, dimensions=1, meshs=[10], h=[1.0], potential=None):
        self.dimensions = dimensions
        self.meshs = meshs

        self.r_nodes = []
        self.r_physdist = []

        # DVR nodes
        for i in range(dimensions):
            r, w = hermgauss(meshs[i])
            self.r_nodes.append(r)
            self.r_physdist.append(h[i] * r)

        # Kinetic
        Hd_list = []
        for i in range(dimensions):
            Ld = LMM_Laplacian(meshs[i], self.r_nodes[i])
            T_small = (1.0/(2*h[i]**2))*Ld
            Hd_list.append(csc_matrix(T_small))

        self.T = None
        for d in range(dimensions):
            kron_parts = []
            for j in range(dimensions):
                kron_parts.append(Hd_list[d] if j == d else identity(meshs[j], format='csc'))
            Td = kron_parts[0]
            for j in range(1, len(kron_parts)):
                Td = kron(Td, kron_parts[j], format='csc')
            self.T = Td if self.T is None else self.T + Td

        # Potential
        grids = np.meshgrid(*self.r_physdist, indexing="ij")
        V_flat = potential(*grids).flatten() if potential else 0
        self.V = diags(V_flat, format='csc')

        self.H = self.T + self.V

    def function_mat(self, func=None):
        grids = np.meshgrid(*self.r_physdist, indexing="ij")
        V_flat = func(*grids).flatten() if func else 0
        self.V = diags(V_flat, format='csc')

        return self.V

    def solve(self, k=6):

        E, psi = eigsh(self.H, k=k, which='SM')


        return E, psi.T  



class Make_Hamiltonian_Eigenvector_LHMM:
    """
    Multi-mode Hermite-DVR Hamiltonian Builder
      - Full mode (max_levels list)
      - Cut mode  (max_levels scalar, sum excitation ≤ L)
    """

    def __init__(
        self,
        dimensions=2,
        meshs=[10,10],
        max_q=[1.0,1.0],
        max_levels=3,                  # list → Full, scalar → Cut
        potential_separate=[None,None],
        potential_cross=None,
        diag_level=1,                   # 1 or 2
        max_energy_diag=100.0
    ):

        self.dimensions = dimensions
        self.meshs = meshs
        self.max_q=max_q
        self.potential_separate = potential_separate
        self.potential_cross = potential_cross
        self.diag_level = diag_level

        # -------------------------------------------------------
        # max_levels processing
        # -------------------------------------------------------
        if isinstance(max_levels, int):
            # CUT MODE
            self.mode = "cut"
            self.Lcut = max_levels
            # 各モードで 0..Lcut まで固有値を使う
            self.max_levels_list = [
                min(max_levels+1, meshs[d]) for d in range(dimensions)
            ]
        else:
            # FULL MODE
            self.mode = "full"
            self.Lcut = None
            self.max_levels_list = max_levels

        # -------------------------------------------------------
        # Solve each mode with Hermite-DVR
        # -------------------------------------------------------
        self.solvers = []
        self.Es = []
        self.psis = []

        for d in range(dimensions):
            r, w = hermgauss(meshs[d])
            r_max_abs = max(abs(x) for x in r)
            h=max_q[d]/r_max_abs
            solver = LMM_Hermite_Solver(
                dimensions=1,
                meshs=[meshs[d]],
                h=[h],
                potential=potential_separate[d]
            )
            self.solvers.append(solver)

            # 個別固有値計算は max_levels_list[d] 個とる
            k = self.max_levels_list[d]
            Ed, psid = solver.solve(k=k)
            self.Es.append(Ed)
            self.psis.append(psid)    # (k, mesh)

        # -------------------------------------------------------
        # Build FULL basis
        # -------------------------------------------------------
        levels_per_mode = self.max_levels_list

        basis_full = list(product(*[range(levels_per_mode[d]) for d in range(dimensions)]))



        # -------------------------------------------------------
        # CUT (sum excitation ≤ Lcut) or FULL
        # -------------------------------------------------------
        if self.mode == "cut":
            self.basis = [b for b in basis_full if sum(b) <= self.Lcut]
        else:
            self.basis = basis_full


        self.D_eff = len(self.basis)

        # -------------------------------------------------------
        # Build U1: DVR → one-step-eigenbasis
        # -------------------------------------------------------
        # Full Kronecker states
        U_big = self.psis[0]
        for d in range(1, dimensions):
            U_big = np.kron(U_big, self.psis[d])

        # Select only rows corresponding to basis
        U1 = np.zeros((self.D_eff, U_big.shape[1]), dtype=np.complex128)

        for i, idxs in enumerate(self.basis):
            # Flatten index
            row = 0
            mul = 1
            for d in reversed(range(dimensions)):
                row += idxs[d] * mul
                mul *= levels_per_mode[d]
            U1[i, :] = U_big[row, :]

        self.U1 = U1

        # -------------------------------------------------------
        # Build H0 (NO cross term yet): diagonal in current basis
        # -------------------------------------------------------
        H0_diag = np.zeros(self.D_eff, dtype=np.float64)
        for i, idx_i in enumerate(self.basis):
            H0_diag[i] = sum(self.Es[d][idx_i[d]] for d in range(dimensions))

        # -------------------------------------------------------
        # diag_level == 1:
        #   1) cut by eigenvalues BEFORE adding cross term
        #   2) overwrite U1 (truncate rows)
        #   3) build V1 using truncated U (new U1) and add to H1
        # -------------------------------------------------------
        if diag_level == 1:
            keep = np.where(H0_diag <= max_energy_diag)[0]
            if keep.size == 0:
                keep = np.array([int(np.argmin(H0_diag))], dtype=int)

            print(self.basis)
            # cut basis / energies
            self.keep_idx = keep
            self.basis = [self.basis[i] for i in keep]
            print(self.basis)
            self.D_eff = len(self.basis)

            # overwrite U1 (truncate rows -> new basis)
            self.U1 = self.U1[keep, :]        # (D_keep, N_dvr)

            # H1 starts as diagonal of kept energies (but stored as dense for easy adding)
            H1 = np.diag(H0_diag[keep]).astype(np.complex128)

            # add cross term in the truncated basis (using overwritten U1)
            if potential_cross is not None:
                V1 = self.Coordinate_to_Matrix(potential_cross, internal=True)
                H1 += V1

            self.H1 = H1

            # no second step
            self.E2 = None
            self.U2 = None
            self.H2 = None

        # -------------------------------------------------------
        # diag_level == 2: (your original idea: add cross then diagonalize)
        # -------------------------------------------------------
        elif diag_level == 2:
            H1 = np.diag(H0_diag).astype(np.complex128)

            if potential_cross is not None:
                V1 = self.Coordinate_to_Matrix(potential_cross, internal=True)
                H1 += V1

            self.H1 = H1

            E2, U2 = eigh(self.H1)
            keep = np.where(E2 <= max_energy_diag)[0]
            if keep.size == 0:
                keep = np.array([0], dtype=int)

            self.keep_idx = keep
            self.E2 = E2[keep]
            self.U2 = U2[:, keep].T          # (n_keep, D_eff)
            self.H2 = np.diag(self.E2)

        else:
            raise ValueError("diag_level must be 1 or 2")


    # ============================================================
    # Coordinate_to_Matrix
    # ============================================================
    def Coordinate_to_Matrix(self, func, internal=False):

        grids = np.meshgrid(
            *[solver.r_physdist[0] for solver in self.solvers],
            indexing="ij"
        )
        vals = func(*grids)
        if np.isscalar(vals):
            vals = np.full_like(grids[0], vals)
        Vvals = np.asarray(vals).flatten()
        Vdvr = diags(Vvals, format="csc")

        # One-step transform
        V1 = self.U1 @ Vdvr @ self.U1.conjugate().T

        if internal or self.diag_level == 1:
            return V1

        # Two-step conversion
        V2 = self.U2 @ V1 @ self.U2.conjugate().T
        return V2

    # ============================================================
    # getters
    # ============================================================
    def get_Hamiltonian(self):
        return self.H2 if self.diag_level == 2 else self.H1

    def get_eigenvalues(self):
        return self.E2 if self.diag_level == 2 else np.array([self.H1[i,i] for i in range(self.D_eff)])

    def get_eigenvectors(self):
        return self.U2 if self.diag_level == 2 else self.U1
