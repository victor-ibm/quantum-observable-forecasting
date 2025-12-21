import torch
import numpy as np

class ANM_Certification:

    def __init__(
        self,
        num_freq=1000,
        solver_type="penalty",
        max_measurements=400,
        silent=True,
    ):
        self.max_measurements = max_measurements
        self.n = torch.arange(self.max_measurements, dtype=torch.float32)
        self.num_freq = num_freq
        self.base_freq_grid = torch.linspace(0, 0.5, self.num_freq)
        self.freq_grid = self.base_freq_grid
        self.A_base = self.get_atoms()
        self.A = self.A_base
        self.A_numpy = self.A.numpy()
        self.dual_variable = None
        self.silent = silent
        self.solver_type = solver_type

    def get_freq_grid(self, frequencies):
        return torch.cat((frequencies, self.base_freq_grid))

    def get_primal_value(self, Ω):
        objective = 0
        for key in Ω:
            objective = objective + np.abs(Ω[key]["amplitude_magnitude"])
        return objective

    # Function that returns <y,q>
    def get_dual_value(self, y):
        if self.dual_variable != None:
            return y @ self.dual_variable.numpy()

    def get_atoms(self):
        return torch.stack(
            [torch.cos(2 * torch.pi * f * self.n) for f in self.base_freq_grid]
        )

    def update_atoms(self, frequencies):
        if len(frequencies) > 0:
            A_prime = torch.stack(
                [torch.cos(2 * torch.pi * f * self.n) for f in frequencies]
            )
            self.A = torch.cat([A_prime, self.A_base], dim=0)

    def solve_dual_problem_penalty(self, y, lr=0.1):

        if self.dual_variable != None:
            q = torch.cat(
                [
                    self.dual_variable,
                    torch.zeros(len(y) - len(self.dual_variable)),
                ]
            )
        else:
            q = torch.ones(len(y))

        q = q / torch.sum(torch.abs(q))
        q.requires_grad_(True)

        steps = 500
        optimizer = torch.optim.Adam([q], lr=lr)

        penalty = 15000 / self.num_freq

        for _ in range(steps):
            optimizer.zero_grad()
            Aq = self.A[:, 0 : len(y)] @ q
            loss = -torch.dot(y, q)
            loss += penalty * torch.sum(torch.relu(torch.abs(Aq) - 1) ** 2)
            loss.backward()
            optimizer.step()

        self.dual_variable = q.detach()

    def solve_dual_problem(self, y):
        self.solve_dual_problem_penalty(y)

    def duality_gap(self, y, Ω):
        return self.get_primal_value(Ω) - self.get_dual_value(y)

    def dual_polynomial(self, y, frequencies):
        if self.dual_variable == None:
            self.solve_dual_problem(y)
        Q = np.sum((self.A[:, 0 : len(y)] * self.dual_variable).numpy(), axis=1)
        poles = np.zeros(len(self.freq_grid), dtype=bool)
        poles[0 : len(frequencies)] = 1
        return Q, poles

    def run(self, y, Ω):

        y = torch.tensor(y, dtype=torch.float32)
        freq_amp_pairs = [(w, v["amplitude_magnitude"]) for w, v in Ω.items()]
        frequencies = torch.tensor([x[0] for x in freq_amp_pairs])

        self.freq_grid = self.get_freq_grid(frequencies)
        self.update_atoms(frequencies)
        self.solve_dual_problem(y)

        gap = self.duality_gap(y, Ω).numpy()
        Q, poles = self.dual_polynomial(y, Ω)

        triple_freq_amp_dp = [
            t + (float(v),)
            for t, v in zip(
                freq_amp_pairs, list(np.abs(Q[0 : len(frequencies)]))
            )
        ]

        return gap, triple_freq_amp_dp, self.dual_variable
