"""
Exact QAOA for (weighted) MaxCut on n <= ~16 qubits, batched over parameter points, on the GPU if present.

    C = sum_{(u,v)} w_uv (1 - Z_u Z_v) / 2           (the cut weight; diagonal, precomputed on all 2^n bitstrings)
    |psi(gamma, beta)> = prod_{l=1..p} e^{-i beta_l B} e^{-i gamma_l C} |+>^n,   B = sum_q X_q
    r(gamma, beta) = <psi| C |psi> / max cut         (approximation ratio; 0.5 at gamma = 0 or beta = 0)

Parameters are passed as (P, 2p) arrays [gamma_1..gamma_p, beta_1..beta_p]. Everything is complex128 so that
the local optimiser can resolve r to ~1e-12; gradients come from autograd through the simulation.
"""
from __future__ import annotations

import numpy as np
import torch


class QAOA:
    def __init__(self, n: int, edges: np.ndarray, weights: np.ndarray, p: int = 1, device: str | None = None):
        self.n, self.p = n, p
        self.edges, self.weights = np.asarray(edges), np.asarray(weights, float)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        z = (np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1          # bit q of every basis state
        cut = (z[:, self.edges[:, 0]] != z[:, self.edges[:, 1]]) @ self.weights
        self.maxcut = float(cut.max())
        self.cost = torch.as_tensor(cut, dtype=torch.float64, device=self.device)

    def _state(self, x: torch.Tensor) -> torch.Tensor:
        P, p, n = x.shape[0], self.p, self.n
        psi = torch.full((P, 2 ** n), 2 ** (-n / 2), dtype=torch.complex128, device=self.device)
        for l in range(p):
            g, b = x[:, l:l + 1], x[:, p + l]
            psi = psi * torch.exp(-1j * g * self.cost)                         # e^{-i gamma C}
            c, s = torch.cos(b).view(P, 1, 1, 1), torch.sin(b).view(P, 1, 1, 1)
            for q in range(n):                                                 # e^{-i beta X_q}
                v = psi.view(P, 2 ** (n - q - 1), 2, 2 ** q)
                a0, a1 = v[:, :, 0:1, :], v[:, :, 1:2, :]
                psi = torch.cat([c * a0 - 1j * s * a1, c * a1 - 1j * s * a0], 2).view(P, 2 ** n)
        return psi

    def ratio_t(self, x: torch.Tensor) -> torch.Tensor:
        psi = self._state(x)
        return (psi.real ** 2 + psi.imag ** 2) @ self.cost / self.maxcut

    @torch.no_grad()
    def ratio(self, x: np.ndarray, batch: int = 4096) -> np.ndarray:
        x = np.atleast_2d(x)
        out = [self.ratio_t(torch.as_tensor(x[i:i + batch], dtype=torch.float64, device=self.device)).cpu().numpy()
               for i in range(0, len(x), batch)]
        return np.concatenate(out)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        t = torch.as_tensor(np.asarray(x, float)[None], dtype=torch.float64, device=self.device).requires_grad_(True)
        r = self.ratio_t(t)[0]
        (g,) = torch.autograd.grad(r, t)
        return float(r), g[0].cpu().numpy()


def closed_form_p1(edges: np.ndarray, n: int, gamma: float, beta: float) -> float:
    """Unweighted p = 1 <C> (Wang, Hadfield, Jiang & Rieffel 2018), for checking the simulator."""
    nb = [set() for _ in range(n)]
    for u, v in edges:
        nb[u].add(v)
        nb[v].add(u)
    tot = 0.0
    for u, v in edges:
        d, e = len(nb[u]) - 1, len(nb[v]) - 1
        f = len(nb[u] & nb[v])
        tot += (0.5 + 0.25 * np.sin(4 * beta) * np.sin(gamma) * (np.cos(gamma) ** d + np.cos(gamma) ** e)
                - 0.25 * np.sin(2 * beta) ** 2 * np.cos(gamma) ** (d + e - 2 * f) * (1 - np.cos(2 * gamma) ** f))
    return tot
