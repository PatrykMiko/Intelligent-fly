"""Model `Rate`: sieć rekurencyjna na ZAMROŻONYM grafie (connectome lub graf kontrolny).

Zamrożone: topologia, znaki i moduły wag połączeń (GraphSpec).
Uczone (RQ1 - "tylko parametry wejścia, wyjścia i dynamiki"):
  W_in       ekran (64 piksele) -> neurony wejściowe
  W_sens     położenie nóg (6 bitów) -> neurony czucia
  v, b_out   odczyt: logit nogi i = sum_j v_j * h_j (po neuronach ruchowych nogi i) + b_i
  alpha      stała "przeciekania" każdego neuronu (sigmoid)
  bias       próg każdego neuronu
  gain       jeden globalny skalar wzmocnienia wag synaptycznych
  reset_each_step=True zeruje stan sieci przed każdą instrukcją (dla legs_mode=teacher pamięć nie jest potrzebna;
  bez resetu stan nasyca się i 'zatrzaskuje' - zob. docs/eksperymenty.md, E7-E8).
  (input_scale mnoży tylko POCZĄTKOWE wagi W_in i W_sens - parametr diagnostyczny, domyślnie 1.0)

Dynamika w jednym kroku zadania (instrukcji): ekran i czucie są trzymane stałe, a sieć wykonuje
`inner_steps` kroków wewnętrznych:
    h <- (1 - alpha) * h + alpha * act(gain * W h + u)
Stan h przechodzi między krokami zadania (to jest "pamięć" sieci).

Macierz rzadka jest budowana raz. Przy resetowaniu stanu instrukcje są liczone niezależnie
w porcjach reset_chunk_size. Bufor przemieszcza się z modelem między CPU i GPU.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from graphs import GraphSpec

N_SCREEN, N_LEGS = 64, 6


class _FixedSparseMM(torch.autograd.Function):
    """Fixed graph: d(Wx)/dx = W.T. Cache both CSR orientations once.

    No derivative for synaptic weights: this backend requires frozen W.
    Avoid repeated COO transpose/coalescing in generic sparse backward.
    """
    @staticmethod
    def forward(ctx, matrix, transpose, x):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(matrix, x)

    @staticmethod
    def backward(ctx, grad):
        (transpose,) = ctx.saved_tensors
        return None, None, torch.sparse.mm(transpose, grad.contiguous())


class RateModel(nn.Module):
    def __init__(self, graph: GraphSpec, inner_steps: int = 8, act: str = "tanh", init_gain: float = 8.0,
                 input_scale: float = 1.0, reset_each_step: bool = False, reset_chunk_size: int = 256,
                 train_gain: bool = True, sparse_backend: str = "coo"):
        super().__init__()
        graph.validate()
        if inner_steps < 1 or reset_chunk_size < 1:
            raise ValueError("inner_steps i reset_chunk_size muszą być dodatnie")
        self.graph = graph
        self.reset_chunk_size = reset_chunk_size
        self.n, self.K = graph.n, inner_steps
        self.reset_each_step = reset_each_step                          # True: stan h zerowany przed każdą instrukcją
        if sparse_backend not in ("coo", "fixed_csr"):
            raise ValueError("sparse_backend musi być coo lub fixed_csr")
        self.sparse_backend = sparse_backend
        idx = torch.as_tensor(np.stack([graph.dst, graph.src]), dtype=torch.long)
        val = torch.as_tensor(graph.sign * graph.mag, dtype=torch.float32)
        matrix = torch.sparse_coo_tensor(idx, val, (self.n, self.n), check_invariants=True).coalesce()
        if sparse_backend == "fixed_csr":
            self.register_buffer("W_T", matrix.transpose(0, 1).coalesce().to_sparse_csr(), persistent=False)
            matrix = matrix.to_sparse_csr()
        self.register_buffer("W", matrix, persistent=False)
        self.register_buffer("in_idx", torch.as_tensor(graph.input_idx, dtype=torch.long), persistent=False)
        self.register_buffer("sens_idx", torch.as_tensor(graph.sensor_idx, dtype=torch.long), persistent=False)
        motor_all = np.concatenate(graph.motor_idx)
        motor_leg = np.concatenate([np.full(len(a), i) for i, a in enumerate(graph.motor_idx)])
        self.register_buffer("motor_all", torch.as_tensor(motor_all, dtype=torch.long), persistent=False)
        self.register_buffer("motor_leg", torch.as_tensor(motor_leg, dtype=torch.long), persistent=False)

        self.W_in = nn.Linear(N_SCREEN, len(graph.input_idx), bias=False)
        self.W_sens = nn.Linear(N_LEGS, len(graph.sensor_idx), bias=False)
        with torch.no_grad():                                          # skala początkowa wag wejścia (diagnostyka)
            self.W_in.weight.mul_(input_scale)
            self.W_sens.weight.mul_(input_scale)
        self.bias = nn.Parameter(torch.zeros(self.n))
        self.alpha_logit = nn.Parameter(torch.zeros(self.n))          # alpha = 0.5 na starcie
        self.gain = nn.Parameter(torch.tensor(float(init_gain)), requires_grad=train_gain)
        per_leg = max(1, len(graph.motor_idx[0]))
        self.v = nn.Parameter(torch.randn(len(motor_all)) / per_leg ** 0.5)
        self.b_out = nn.Parameter(torch.zeros(N_LEGS))
        self.act = {"tanh": torch.tanh, "relu": torch.relu, "softplus": nn.functional.softplus}[act]

    @property
    def w_idx(self):
        return self.W.to_sparse_coo().indices() if self.sparse_backend == "fixed_csr" else self.W.indices()

    @property
    def w_val(self):
        return self.W.values()

    def _instruction(self, screen, legs, h, alpha):
        u = screen.new_zeros(len(screen), self.n).index_add(1, self.in_idx, self.W_in(screen))
        u = u.index_add(1, self.sens_idx, self.W_sens(legs)) + self.bias
        for _ in range(self.K):
            rec = (_FixedSparseMM.apply(self.W, self.W_T, h.t()) if self.sparse_backend == "fixed_csr"
                   else torch.sparse.mm(self.W, h.t())).t()
            h = (1 - alpha) * h + alpha * self.act(self.gain * rec + u)
        motor = h[:, self.motor_all] * self.v
        out = screen.new_zeros(len(screen), N_LEGS).index_add(1, self.motor_leg, motor) + self.b_out
        return h, out

    def forward(self, screens: torch.Tensor, legs: torch.Tensor) -> torch.Tensor:
        B, T, _ = screens.shape
        if T < 1:
            raise ValueError("Pusta sekwencja")
        alpha = torch.sigmoid(self.alpha_logit)
        if self.reset_each_step:
            s, l = screens.reshape(-1, N_SCREEN), legs.reshape(-1, N_LEGS)
            outs = []
            for start in range(0, len(s), self.reset_chunk_size):
                sc, le = s[start:start + self.reset_chunk_size], l[start:start + self.reset_chunk_size]
                _, out = self._instruction(sc, le, sc.new_zeros(len(sc), self.n), alpha)
                outs.append(out)
            return torch.cat(outs).reshape(B, T, N_LEGS)
        h = screens.new_zeros(B, self.n)
        outs = []
        for t in range(T):
            h, out = self._instruction(screens[:, t], legs[:, t], h, alpha)
            outs.append(out)
        return torch.stack(outs, dim=1)
