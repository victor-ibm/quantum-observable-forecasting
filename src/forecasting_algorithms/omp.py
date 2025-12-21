# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import numpy as np
import torch

class OMP():
    """Orthogonal Matching Pursuit"""

    def __init__(self, L=10000, P=10, max_measurements = 400, silent: bool = True):
        """
        Orthogonal Matching Pursuit

        Args:
            L (int): the number of frequencies
            P (int): the number of phases
            max_measurements (int): the maximum number of measurements
            silent (bool): True to supress output

        """

        self.device = "cpu"#torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.silent = silent

        self.f = torch.linspace(0, 0.5, L, dtype=self.dtype, device=self.device)
        self.phase = (2*torch.pi/P) * torch.linspace(0, P-1, P) # Generate phases from [0,2pi)
        self.tau = torch.arange(max_measurements, dtype=self.dtype)
        self.max_measurements = max_measurements
        self.A, self.a = self.get_bohr_freq_matrix_and_dict()
        self.Ω = {}

    def get_bohr_freq_matrix_and_dict(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Create a meshgrid of f and phase
        f_grid, ϕ_grid = torch.meshgrid(self.f, self.phase, indexing='ij')  # shape (len(f), len(phase))

        f_flat = f_grid.flatten()
        ϕ_flat = ϕ_grid.flatten()

        tau_col = self.tau.view(-1, 1)  # shape (len(t), 1)
        A = (2 * np.pi * f_flat * tau_col + ϕ_flat).cos()  # shape (len(t), len(f)*len(phase))

        # Stack f and phase into a P x L array
        a = torch.stack([f_flat, ϕ_flat], dim=0)  # shape (2, len(f)*len(phase))

        return A, a

    def squareroot_loss(self, A, c, x):
        return (1 / torch.sqrt(torch.tensor(2))) * (torch.norm(A @ x - c).item())

    def fw(self, A, b, a, max_iter=400, epsilon=1e-2, dtype=torch.float32, silent=False):


        if A.device != b.device:
            b = torch.tensor(b, dtype=dtype).to(A.device)

        device = A.device

        m, n = A.shape  # m: number of samples; n: number of bohr frequencies
        x = torch.zeros(n, dtype=dtype, device=device)

        atoms = torch.zeros((m, max_iter), dtype=dtype, device=device)
        col_index = torch.zeros(n, dtype=torch.int32, device=device)
        error = (1/len(b))*torch.norm(b)
        i = 0
        triplets = torch.zeros(3, max_iter)

        while i < max_iter and error > epsilon:
            grad = A.T @ (A @ x - b)
            # synchronize()
            atom_index = torch.argmin(grad)
            # synchronize()

            col_index[i] = atom_index
            atoms[:, i] = A[:, atom_index]

            z_torch = torch.linalg.lstsq(atoms[:, :i + 1], b).solution

            triplets[0, i] = a[0, atom_index]
            triplets[1, i] = a[1, atom_index]
            triplets[2, 0:i + 1] = z_torch

            x[col_index[:i + 1]] = z_torch.clone()
            error = self.squareroot_loss(A, b, x)
            i += 1

        if not silent and not self.silent: print(f"Stopped at iteration ({i}/{max_iter}) with precision ({error:.2e}/{epsilon}).")

        Ω = {}

        for j in range(0, i):
            Ω[triplets[0, j].item()] = {"amplitude_magnitude": triplets[2, j].item(), "phase": triplets[1, j].item()}

        self.Ω = Ω

    def run(self, y):

        A = self.A[0:len(y),:]
        self.fw(A, y, self.a)
        return self.Ω




