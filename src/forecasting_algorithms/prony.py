# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import numpy as np
import warnings

import torch
class Prony():
    """Prony"""

    def __init__(self, silent: bool = True):
        """
        Prony

        Args:
            silent (bool): True to supress output
        """

        self.silent = silent
        self.Ω = {}

    def prony(self, y, m):

        A = np.zeros((m, m), dtype=complex)
        b = np.zeros(m, dtype=complex)

        assert len(y) == 2 * m

        for i in range(m):
            A[i, :] = y[i:i + m]
            b[i] = -y[m + i]

        p, _, _, _ = np.linalg.lstsq(A, b)
        p = np.concatenate(([1], np.flip(p)))

        # Compute polynomial roots
        roots = np.roots(p)

        abs_roots = np.abs(roots)
        mask = (abs_roots > 1)
        roots[mask] = roots[mask] / abs_roots[mask]


        # Construct Vandermonde matrix to find amplitudes
        V = np.zeros((len(y), m), dtype=complex)

        for k in range(m):
            r = roots[k]
            if np.abs(r) < 1e-12:
                V[:, k] = np.zeros_like(len(y), dtype=complex)
            else:
                V[:, k] = r ** np.arange(len(y))

        amplitudes = np.linalg.lstsq(V, y, rcond=None)[0]
        return roots, amplitudes

    def recursive_prony(self, y, threshold=1e-1):

        # Double check indexes
        if len(y) % 2 == 1:
            y = y[0:len(y) - 1]

        if len(y) <= 4:
            return [0 + 1j*0], [0 + 1j*0]

        n = int(np.floor(len(y) / 2))
        epsilon = n
        best_roots = None
        best_amplitudes = None

        for i in np.linspace(1, n, dtype=int):
            data = y[0:(2 * (i + 1))]
            m = int(np.floor(len(data)/2))
            roots, amplitudes = self.prony(data, m)

            x = np.zeros(len(y), dtype=complex)

            warnings.filterwarnings("error", category=RuntimeWarning)
            try:
                for k in range(len(roots)):
                    x += amplitudes[k] * (roots[k] ** range(len(y)))
            except RuntimeWarning as e:
                x = np.zeros(len(y), dtype=complex)

            try:
                error = np.linalg.norm(y - x)
            except RuntimeWarning as e:
                error = 1e8

            if error < epsilon and epsilon > threshold:
                best_roots = roots
                best_amplitudes = amplitudes
                epsilon = np.linalg.norm(y - x)

            if epsilon < threshold:
                return best_roots, best_amplitudes

        return best_roots, best_amplitudes

    def run(self, y):
        roots, amplitudes = self.recursive_prony(y, threshold=1e-1)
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