# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


import numpy as np
import warnings

import torch
class DMD():

    def __init__(self, silent: bool = True):

        self.silent = silent

        self.Ω = {}

    def dmd(self, y, r = 2):

        L = r
        K = len(y) - L - 1

        Y0 = np.column_stack([y[i:i + L] for i in range(0, K)])
        Y1 = np.column_stack([y[i + 1:i + L + 1] for i in range(0, K)])

        U, S, Vh = np.linalg.svd(Y0, full_matrices=False)
        if (len(S) == 1) and (np.abs(S) <= 1e-3):
            S = np.array([1, 1])
        A_proj = U[:, :r].conj().T @ Y1 @ Vh.conj().T[:, :r] @ np.diag(1.0 / S[:r])

        poles, W = np.linalg.eig(A_proj)
        m = len(poles)
        V = np.zeros((len(y), m), dtype=complex)

        for k in range(m):
            r = poles[k]
            if np.abs(r) < 1e-12:
                V[:, k] = np.zeros_like(len(y), dtype=complex)
            else:
                try:
                    V[:, k] = r ** np.arange(len(y))
                except:
                    V[:, k] = r

        amplitudes = np.linalg.lstsq(V, y, rcond=None)[0]

        return poles, amplitudes

    def recursive_dmd(self, y, threshold=1e-1):

        # Double check indexes
        if len(y) % 2 == 1:
            y = y[0:len(y) - 1]

        if len(y) <= 4:
            return [0 + 1j*0], [0 + 1j*0]

        n = int(np.floor(len(y) / 2))
        epsilon = n
        best_poles = None
        best_amplitudes = None

        for i in np.linspace(1, n, dtype=int):

            poles, amplitudes = self.dmd(y, i)

            x = np.zeros(len(y), dtype=complex)

            warnings.filterwarnings("error", category=RuntimeWarning)
            try:
                for k in range(len(poles)):
                    x += amplitudes[k] * (poles[k] ** range(len(y)))
            except RuntimeWarning as e:
                x = np.zeros(len(y), dtype=complex)

            try:
                error = np.linalg.norm(y - x)
            except RuntimeWarning as e:
                error = 1e8

            if error < epsilon and epsilon > threshold:
                best_poles = poles
                best_amplitudes = amplitudes
                epsilon = np.linalg.norm(y - x)

            if epsilon < threshold:
                return best_poles, best_amplitudes

        return best_poles, best_amplitudes

    def run(self, y):
        roots, amplitudes = self.recursive_dmd(y, threshold=1e-1)
        frequencies = np.angle(roots) / (2*np.pi)
        c = np.abs(amplitudes)
        phase = np.atan2(np.imag(amplitudes), np.real(amplitudes))

        Ω = {}
        for i in range(0,len(frequencies)):
            f = frequencies[i].item()
            Ω[f] = {"amplitude_magnitude": c[i].item(),
                                 "phase": phase[i].item()}

        self.Ω = Ω

        return self.Ω