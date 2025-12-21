# (C) Copyright IBM 2025.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

#### Load data
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Animation():
    def __init__(self, forecasting_algorithm, certification_algorithm):
        self.forecating = forecasting_algorithm
        self.certification =  certification_algorithm

    def run(self, measurements):
        ### Prepare objects for animation
        fig, axs = plt.subplots(2, 1, figsize=(8, 7))
        axs[0].set_xlim(0, len(measurements))
        axs[0].set_ylim(-1.1, 1.1)
        axs[0].set_ylabel("<ψ|O|ψ>")
        axs[0].set_xlabel("measurements number")
        xdata, ydata = [], []
        meas_data, = axs[0].plot([], [], color='#BB8BFF', lw='3.5', ls='-', label="measurements")
        prediction, = axs[0].plot([], [], color='#BB8BFF', lw='1.5', label="forecast")
        axs[0].plot(range(len(measurements)), measurements, color='gray', lw=1, ls='-', label="grown truth")
        axs[0].legend()

        axs[1].set_xlim(0, 0.5)
        axs[1].set_ylim(-0.125, 1.125)
        axs[1].set_ylabel("|Q(f)|")
        axs[1].set_xlabel("frequency")
        dual_polynomial, = axs[1].plot([], [], color='#BB8BFF', lw='2', label="|Q(f)|")
        poles, = axs[1].plot([], [], color='red', marker='x', linestyle='', label="predicted frequencies")
        axs[1].legend()

        freq_grid = torch.linspace(0, 0.5, 10000)
        n = torch.arange(len(measurements), dtype=torch.float32)
        A = torch.stack([torch.cos(2 * torch.pi * f * n) for f in freq_grid])


        # Initialize algorithms
        a1 = self.forecating
        a2 = self.certification

        def update(frame):

            y = measurements[0:frame]

            Ω = a1.run(y)
            gap, freq_amp_dp, dual_variable = a2.run(y, Ω)

            ## Recover signal
            n = np.linspace(0, len(measurements)-1, len(measurements))
            signal = np.zeros(len(n))

            located_frequencies = []
            for f in Ω:
                if np.abs(Ω[f]['amplitude_magnitude']) > 0.025:
                    located_frequencies.append(f)
                    signal = signal + Ω[f]['amplitude_magnitude'] * np.cos(2 * np.pi * f * n + Ω[f]['phase'])

            error = np.linalg.norm((measurements-signal)[frame:len(measurements)], ord=1) / (len(measurements)-frame)

            meas_data.set_data(range(len(y)), y)
            prediction.set_data(range(len(measurements)), signal)
            dual_polynomial.set_data(freq_grid, np.abs(A.numpy()[:, 0:len(y)] @ dual_variable.numpy()))

            arr = np.array(freq_amp_dp)

            filtered_freq = arr[arr[:, 1] > 0.025 , 0]
            filtered_poles = arr[arr[:, 1] > 0.025 , 2]
            poles.set_data(filtered_freq, np.ones_like(filtered_poles))

            print(f"Iteration: {frame} \t Forecasting error: {error:.3f} \t Duality gap: {gap:.3f}")

            return [meas_data, prediction, dual_polynomial,poles]

        ani = FuncAnimation(fig, update, frames=np.arange(10, len(measurements),1), interval=1, repeat=False)
        plt.tight_layout()
        plt.show()