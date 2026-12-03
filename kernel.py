import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from scipy.spatial.distance import pdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import rbf_kernel


def encode(x, layers=1, entangle=True):
    qc = QuantumCircuit(4)
    for _ in range(layers):
        for j, angle in enumerate(x):
            qc.h(j)
            qc.rz(float(angle), j)
        if entangle:
            for j in range(3):
                theta = x[j] * x[j + 1] / np.pi
                qc.rzz(float(theta), j, j + 1)
    return Statevector.from_instruction(qc).data


def batch_encode(angles, layers, entangle):
    """Batched propagation of the four-qubit Qiskit circuit; Qiskit bit 0 is least significant."""
    x = np.asarray(angles)
    h_layer = QuantumCircuit(4)
    h_layer.h(range(4))
    h = Operator(h_layer).data
    basis = np.arange(16)[:, None]
    z = 1 - 2 * ((basis >> np.arange(4)) & 1)
    phase_angle = x @ z.T
    if entangle:
        coupling = x[:, :-1] * x[:, 1:] / np.pi
        phase_angle += coupling @ (z[:, :-1] * z[:, 1:]).T
    phase = np.exp(-0.5j * phase_angle)
    state = np.broadcast_to(h[:, 0], phase.shape) * phase
    for _ in range(1, layers):
        state = (state @ h.T) * phase
    return state


class AngleMap(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.low_, self.high_ = np.percentile(np.log1p(X), [1, 99], axis=0)
        return self

    def transform(self, X):
        span = self.high_ - self.low_
        scaled = (np.log1p(X) - self.low_) / np.where(span > 0, span, 1)
        return np.pi * np.where(span > 0, np.clip(scaled, 0, 1), 0)


class KernelMap(TransformerMixin, BaseEstimator):
    def __init__(self, mode="quantum", m=32, layers=1, seed=17):
        self.mode, self.m, self.layers, self.seed = mode, m, layers, seed

    def _states(self, angles):
        entangle = self.mode == "quantum"
        return batch_encode(angles, self.layers, entangle)

    def _to_landmarks(self, X):
        if self.mode == "rbf":
            return rbf_kernel(X, self.land_, gamma=self.gamma_)
        return np.abs(self._states(X) @ self.states_.conj().T) ** 2

    def fit(self, X, y=None):
        if self.mode not in {"quantum", "product", "rbf"}:
            raise ValueError("Unknown kernel family")
        rng = np.random.default_rng(self.seed)
        self.ids_ = rng.permutation(len(X))[:self.m]
        self.land_ = np.asarray(X)[self.ids_].copy()
        if self.mode == "rbf":
            d2 = pdist(self.land_, metric="sqeuclidean")
            positive = d2[d2 > 0]
            median = np.median(positive) if positive.size else 1.0
            self.gamma_ = (0.5 if self.layers == 1 else 2.0) / median
            W = self._to_landmarks(self.land_)
        else:
            self.states_ = self._states(self.land_)
            for i in sorted({0, len(self.land_) // 2, len(self.land_) - 1}):
                reference = encode(self.land_[i], self.layers, self.mode == "quantum")
                np.testing.assert_allclose(self.states_[i], reference, atol=1e-12, rtol=0)
            W = np.abs(self.states_ @ self.states_.conj().T) ** 2
        values, basis = np.linalg.eigh((W + W.T) / 2)
        self.invroot_ = (basis / np.sqrt(np.maximum(values, 0) + 1e-8)) @ basis.T
        return self

    def transform(self, X):
        return self._to_landmarks(X) @ self.invroot_
