# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import torch
import numpy as np

from .utils import synchronize

class FISTA():
    def __init__(self, L = 1000, P = 4, max_measurements = 400, alpha=0.1, silent: bool = True):

        """
         FISTA

         Args:
            max_measurements (int): the maximum number of measurements
            L (int): the number of frequencies
            P (int): the number of phases
            alpha (float): regularizer weight
            silent (bool): True to supress output
        """

        self.max_measurements = max_measurements
        self.device = "cpu" #torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.silent = silent
        self.alpha = alpha

        self.f = torch.linspace(0, 0.5, L, dtype=self.dtype, device=self.device)
        self.phase = (2*torch.pi/P) * torch.linspace(0, P-1, P) # Generate phases from [0,2pi)
        self.tau = torch.arange(max_measurements, dtype=self.dtype)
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

    def fista(self, A, b, a, alpha, max_iter=1000, dtype=torch.float32, silent=True):

        if A.device != b.device:
            b = torch.tensor(b, dtype=dtype).to(A.device)
            # warnings.warn(f"Vector b found in {b.device}. Moving b to {A.device}.")

        device = A.device

        x = torch.zeros(A.shape[1], device=device)
        y = x.clone()
        t = torch.tensor(1.0, device=device)

        # estimate L
        z = torch.randn_like(x, dtype=dtype)
        for _ in range(10):
            z = A.T @ (A @ z)
            z /= torch.norm(z)
        L = torch.norm(A.T @ (A @ z))
        inv_L = 1.0 / L

        # run fista for a fixed number of iterations
        for _ in range(max_iter):
            grad = A.T @ (A @ y - b)
            # synchronize()
            x_plus = self.soft_thresholding(y - inv_L * grad, alpha * inv_L)
            # synchronize()

            t_plus = (1 + torch.sqrt(1 + 4 * t ** 2)) / 2
            y = x_plus + ((t - 1) / t_plus) * (x_plus - x)
            x, t = x_plus, t_plus

        i = 0

        Ω = {}
        ### Map a's
        for j in range(0, len(x)):

            if np.abs(x[j]) > 0.0001:
                f = a[0, j].item()
                ϕ = a[1, j].item()
                c_mag = 2*x[j].item()

                Ω[f] = {"amplitude_magnitude": c_mag, "phase": ϕ}
                i = i + 1

        self.Ω = Ω

    def soft_thresholding(self, x, threshold):
        return torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0.0)


    def run(self, y):
        y = torch.tensor(y, dtype=torch.float32)
        A = self.A[0:len(y),:]
        self.fista(A, y, self.a, self.alpha)
        return self.Ω
