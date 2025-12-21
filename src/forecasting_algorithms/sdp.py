# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import cvxpy as cp
import numpy as np
import warnings

from forecasting_algorithms import Prony

class SDP():

    def __init__(self, solver="SCS", silent: bool = True):

        self.silent = silent
        self.solver = solver

        self.Ω = {}

    def sdp(self, x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)

            x = x[:, np.newaxis]
            n = len(x)

            ## SDP Optimization from: https://ieeexplore.ieee.org/document/6576276?denied=
            # Min_{T,t}  (1/2n) Tr(T) + 0.5*t
            # s.t. [[T,x],[x*, t]] is PSD; T is PSD

            u = cp.Variable(n, complex=True)
            t = cp.Variable((1, 1))

            T = cp.bmat([
                [u[abs(i - j)] if i <= j else cp.conj(u[abs(i - j)])
                 for j in range(n)]
                for i in range(n)
            ])

            M = cp.bmat([
                [T, x],
                [cp.transpose(cp.conj(x)), t]
            ])

            constraints = [M >> 0, T >> 0]

            obj = cp.Minimize((1 / (2 * n)) * cp.real(cp.trace(T)) + 0.5 * t)
            prob = cp.Problem(obj, constraints)
            try:
                if self.solver == "MOSEK":
                    prob.solve(solver=cp.MOSEK)
                elif self.solver == "SCS":
                    prob.solve(solver=cp.SCS)
                else:
                    prob.solve()
            except cp.error.SolverError as e:
                pass


            input = np.zeros(len(x))
            if prob.status == "optimal":
                input = T.value[:, 0]

            ## Recover frequencies with Prony

            prony = Prony()
            roots, _ = prony.recursive_prony(input, threshold=1e-2)
            frequencies = np.angle(roots) / (2 * np.pi)

            ## Recover amplitudes from poles
            m = len(roots)
            V = np.zeros((len(x), m), dtype=complex)

            for k in range(m):
                r = roots[k]
                if np.abs(r) < 1e-12:
                    V[:, k] = np.zeros_like(len(x), dtype=complex)
                else:
                    V[:, k] = r ** np.arange(len(x))

            amplitudes = np.linalg.lstsq(V, x, rcond=None)[0]

            c = np.abs(amplitudes)
            phase = np.atan2(np.imag(amplitudes), np.real(amplitudes))

            ## Create set with frequencies, amplitudes magnitudes, and phases
            Ω = {}
            for i in range(0, len(frequencies)):
                f = frequencies[i].item()
                Ω[f] = {"amplitude_magnitude": c[i].item(),
                        "phase": phase[i].item()}


            return Ω

    def run(self, y):

        self.Ω = self.sdp(y)
        return self.Ω