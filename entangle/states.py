"""Quantum datasets: random product/entangled states and Ising ground states.

Every state here comes from a *circuit* (or, for Ising ground states, from an
exact-diagonalisation state vector that a state-preparation circuit loads).
Quantum models only ever see the state by running that circuit and acting on
the qubits. Classical baselines see either the full state vector (a privileged,
exponentially large description) or measurement snapshots (see measure.py).
"""
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector

# --------------------------------------------------------------------------- #
# Entanglement measures
# --------------------------------------------------------------------------- #


def reduced_purities(psi, n):
    """Tr(rho_i^2) for every single qubit i of an n-qubit pure state."""
    psi = np.asarray(psi).reshape([2] * n)  # axis k = qubit n-1-k (Qiskit order)
    out = np.empty(n)
    for q in range(n):
        ax = n - 1 - q
        m = np.moveaxis(psi, ax, 0).reshape(2, -1)
        rho = m @ m.conj().T
        out[q] = np.real(np.trace(rho @ rho))
    return out


def meyer_wallach(psi, n):
    """Meyer-Wallach global entanglement Q in [0, 1]: 0 iff the state is a product state.

    Q = 2 * (1 - mean_i Tr(rho_i^2)), the average linear entropy of single qubits.
    For 2 qubits, Q equals the squared concurrence.
    """
    return float(2.0 * (1.0 - reduced_purities(psi, n).mean()))


def concurrence(psi):
    """Concurrence of a 2-qubit pure state, |<psi|Y(x)Y|psi*>| = 2|ad - bc|."""
    a, b, c, d = np.asarray(psi).reshape(4)
    return float(2 * abs(a * d - b * c))


# --------------------------------------------------------------------------- #
# Stage 1: random product vs entangled states
# --------------------------------------------------------------------------- #


def prep_template(n, layers=2):
    """Parameterised state-preparation circuit.

    local layer (RZ RY RZ on every qubit), then `layers` x [RZZ entanglers on a
    chain, local layer]. With every entangler angle 0 it prepares a random
    product state; with random entangler angles, an entangled one.
    Returns (circuit, local_params, entangler_params).
    """
    n_loc = 3 * n * (layers + 1)
    n_ent = (n - 1) * layers
    loc = ParameterVector("loc", n_loc)
    ent = ParameterVector("ent", n_ent)
    qc = QuantumCircuit(n, name="prep")
    li, ei = 0, 0

    def local():
        nonlocal li
        for q in range(n):
            qc.rz(loc[li], q)
            qc.ry(loc[li + 1], q)
            qc.rz(loc[li + 2], q)
            li += 3

    local()
    for layer in range(layers):
        pairs = [(q, q + 1) for q in range(n - 1)]
        if layer % 2:  # alternate the order so depth stays low
            pairs = pairs[::-1]
        for a, b in pairs:
            qc.rzz(ent[ei], a, b)
            ei += 1
        local()
    return qc, list(loc), list(ent)


@dataclass
class EntanglementData:
    n: int
    params: np.ndarray        # (N, n_params) values for the prep template, in template order
    states: np.ndarray        # (N, 2^n) complex state vectors (for classical baselines / checks)
    mw: np.ndarray            # Meyer-Wallach Q per state
    y: np.ndarray             # 1 = entangled, 0 = product
    layers: int = 2
    q_min: float = 0.2
    extra: dict = field(default_factory=dict)

    def circuit(self, i):
        qc, loc, ent = prep_template(self.n, self.layers)
        return qc.assign_parameters(dict(zip(loc + ent, self.params[i])))

    def subset(self, idx):
        return EntanglementData(self.n, self.params[idx], self.states[idx], self.mw[idx],
                                self.y[idx], self.layers, self.q_min)


def make_entanglement_data(n, num_states, seed=0, layers=2, q_min=0.2):
    """Balanced dataset: half product states, half entangled states with Q >= q_min.

    Local rotations are random in both classes, so the two classes have the same
    average state (the maximally mixed state); only entanglement tells them apart.
    Entangled states with Q < q_min are rejected so the label has a margin.
    """
    rng = np.random.default_rng(seed)
    qc, loc, ent = prep_template(n, layers)
    order = loc + ent
    rows, states, mws, ys = [], [], [], []
    labels = np.array([0, 1] * (num_states // 2) + [1] * (num_states % 2))
    rng.shuffle(labels)
    for label in labels:
        while True:
            # Haar-ish local rotations: uniform Euler angles with a cos-distributed polar angle
            lv = rng.uniform(-np.pi, np.pi, len(loc)).reshape(-1, 3)
            lv[:, 1] = np.arccos(rng.uniform(-1, 1, len(lv)))
            lv = lv.reshape(-1)
            ev = rng.uniform(-np.pi, np.pi, len(ent)) if label else np.zeros(len(ent))
            vals = np.concatenate([lv, ev])
            psi = Statevector(qc.assign_parameters(dict(zip(order, vals)))).data
            q = meyer_wallach(psi, n)
            if label == 0 or q >= q_min:
                break
        rows.append(vals)
        states.append(psi)
        mws.append(q)
        ys.append(label)
    return EntanglementData(n, np.array(rows), np.array(states), np.array(mws),
                            np.array(ys), layers, q_min)


# --------------------------------------------------------------------------- #
# Stage 2: transverse-field Ising chain ground states
# --------------------------------------------------------------------------- #

_X = np.array([[0, 1], [1, 0]], dtype=float)
_Z = np.array([[1, 0], [0, -1]], dtype=float)
_I = np.eye(2)


def _site_op(op, site, n):
    """Operator `op` on qubit `site` (Qiskit little-endian order) as a dense matrix."""
    mats = [_I] * n
    mats[n - 1 - site] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def tfim_hamiltonian(n, h, J=1.0, periodic=False):
    """H = -J sum Z_i Z_{i+1} - h sum X_i on an open (default) or periodic chain."""
    dim = 2 ** n
    H = np.zeros((dim, dim))
    bonds = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    for i, j in bonds:
        H -= J * _site_op(_Z, i, n) @ _site_op(_Z, j, n)
    for i in range(n):
        H -= h * _site_op(_X, i, n)
    return H


def tfim_ground_state(n, h, J=1.0, periodic=False):
    """Exact ground state in the even-parity sector (prod X_i = +1).

    For small h the two lowest levels are almost degenerate; restricting to the
    symmetry sector of the true finite-size ground state avoids numerical mixing.
    """
    H = tfim_hamiltonian(n, h, J, periodic)
    # Parity of a Z-basis index under prod X is not diagonal; build the sector
    # from symmetric combinations |b> + |~b> instead.
    dim = 2 ** n
    full = dim - 1
    basis = []
    for b in range(dim):
        if b < (b ^ full):
            v = np.zeros(dim)
            v[b] = v[b ^ full] = 1 / np.sqrt(2)
            basis.append(v)
    B = np.array(basis).T                    # dim x dim/2
    w, v = np.linalg.eigh(B.T @ H @ B)
    psi = B @ v[:, 0]
    psi *= np.sign(psi[np.argmax(np.abs(psi))])  # fix the sign (amplitudes are >= 0)
    return psi.astype(complex), float(w[0])


@dataclass
class PhaseData:
    n: int
    h: np.ndarray            # transverse field per state
    states: np.ndarray       # (N, 2^n) ground states
    y: np.ndarray            # 1 = ordered (h < 1), 0 = disordered (h > 1)

    def circuit(self, i):
        """State-preparation circuit (exact, from the ED state vector)."""
        from qiskit.circuit.library import StatePreparation
        qc = QuantumCircuit(self.n, name="prep")
        qc.append(StatePreparation(self.states[i]), range(self.n))
        return qc

    def subset(self, idx):
        return PhaseData(self.n, self.h[idx], self.states[idx], self.y[idx])


def make_phase_data(n, num_states, seed=0, h_range=(0.1, 2.0), exclude=0.0):
    """Ground states for random h in h_range; label = ordered (h < 1).

    `exclude` drops |h - 1| < exclude (the critical region, where finite chains are
    neither clearly ordered nor disordered).
    """
    rng = np.random.default_rng(seed)
    hs = []
    while len(hs) < num_states:
        h = rng.uniform(*h_range)
        if abs(h - 1) >= exclude:
            hs.append(h)
    hs = np.array(hs)
    states = np.array([tfim_ground_state(n, h)[0] for h in hs])
    return PhaseData(n, hs, states, (hs < 1).astype(int))


# --------------------------------------------------------------------------- #
# Stage 5: pure vs mixed (a global property)
# --------------------------------------------------------------------------- #


def haar_state(dim, rng):
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return v / np.linalg.norm(v)


@dataclass
class PurityData:
    n: int
    states: np.ndarray       # (N, 2^n, 2) purifications: rho = A A^dagger
    purity: np.ndarray       # Tr(rho^2)
    y: np.ndarray            # 1 = mixed, 0 = pure

    def subset(self, idx):
        return PurityData(self.n, self.states[idx], self.purity[idx], self.y[idx])


def make_purity_data(n, num_states, seed=0, w_range=(0.3, 0.7)):
    """Balanced: Haar-random pure states vs random rank-2 mixed states.

    Mixed: rho = w |a><a| + (1 - w) |b><b| with a, b Haar-random and orthogonal and
    w uniform in w_range, so Tr(rho^2) = w^2 + (1 - w)^2 is in [0.5, 0.58].
    Both classes average to the maximally mixed state, and for growing n their
    single-qubit marginals both approach maximally mixed: only a global property
    (the purity of the whole state) separates them. Theory, for the related task
    of pure vs maximally mixed states: any strategy that measures one copy at a time needs a number of copies growing exponentially
    with n; a two-copy SWAP test needs O(1) (Huang, Kueng & Preskill 2021;
    Chen, Cotler, Huang & Li 2022).
    """
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    labels = np.array([0, 1] * (num_states // 2) + [1] * (num_states % 2))
    rng.shuffle(labels)
    A = np.zeros((num_states, dim, 2), dtype=complex)
    pur = np.empty(num_states)
    for k, label in enumerate(labels):
        a = haar_state(dim, rng)
        if label == 0:
            A[k, :, 0] = a
            pur[k] = 1.0
        else:
            b = haar_state(dim, rng)
            b -= np.vdot(a, b) * a
            b /= np.linalg.norm(b)
            w = rng.uniform(*w_range)
            A[k, :, 0], A[k, :, 1] = np.sqrt(w) * a, np.sqrt(1 - w) * b
            pur[k] = w ** 2 + (1 - w) ** 2
    return PurityData(n, A, pur, labels)


# --------------------------------------------------------------------------- #
# Stage 8: pure vs mixed with shallow random circuits (hardware-friendly)
# --------------------------------------------------------------------------- #


def _u3(theta, phi, lam):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]])


def brickwork_pairs(n, layer):
    """CZ pairs of one brickwork layer on a line: (i, i+1) for i = layer mod 2, layer mod 2 + 2, ...
    (n = 2 has only one pair, used in every layer)."""
    pairs = [(i, i + 1) for i in range(layer % 2, n - 1, 2)]
    return pairs or [(i, i + 1) for i in range(0, n - 1, 2)]


def random_shallow_circuit(n, depth, rng):
    """`depth` layers of [Haar-random single-qubit gate on every qubit, brickwork CZs], then a
    final single-qubit layer. Returns the U3 angles, shape (depth + 1, n, 3). U3(theta, phi, lam)
    is Haar-random when cos^2(theta / 2) is uniform and phi, lam are uniform."""
    theta = 2 * np.arccos(np.sqrt(rng.random((depth + 1, n))))
    phi, lam = rng.uniform(0, 2 * np.pi, (2, depth + 1, n))
    return np.stack([theta, phi, lam], axis=-1)


def apply_shallow_circuit(A, n, angles):
    """Apply the circuit to the columns of A (shape (2^n, r)); qubit q = bit q of the index."""
    r = A.shape[1]
    t = A.reshape([2] * n + [r]).astype(complex)

    def one(t, G, q):
        ax = n - 1 - q
        return np.moveaxis(np.tensordot(G, t, axes=([1], [ax])), 0, ax)
    depth = len(angles) - 1
    for layer in range(depth + 1):
        for q in range(n):
            t = one(t, _u3(*angles[layer, q]), q)
        if layer < depth:
            for a, b in brickwork_pairs(n, layer):
                idx = [slice(None)] * (n + 1)
                idx[n - 1 - a], idx[n - 1 - b] = 1, 1
                t[tuple(idx)] *= -1
    return t.reshape(2 ** n, r)


@dataclass
class ShallowPurityData:
    n: int
    depth: int
    states: np.ndarray       # (N, 2^n, 2) purifications: rho = A A^dagger
    purity: np.ndarray
    y: np.ndarray            # 1 = mixed, 0 = pure
    angles: np.ndarray       # (N, depth + 1, n, 3) circuit of each state
    weight: np.ndarray       # w (1 for pure states)
    site: np.ndarray         # qubit the ancilla is entangled with

    def circuit(self, i):
        return shallow_prep_circuit(self.n, self.angles[i], self.weight[i], self.site[i])


def make_shallow_purity_data(n, num_states, depth, seed=0, w_range=(0.3, 0.7)):
    """Balanced: pure states U|0...0> vs rank-2 mixed states U rho_0 U^dagger, with U a random
    depth-`depth` brickwork circuit (random per state) and rho_0 = |0><0| except one random qubit s,
    which starts in w|0><0| + (1 - w)|1><1| (w uniform in w_range, so Tr rho^2 = w^2 + (1-w)^2 as in
    stage 5). Mixed: a = U|0..0>, b = U X_s |0..0>, rho = w|a><a| + (1-w)|b><b|.

    On hardware both classes run the same circuit: ancilla RY, CX(ancilla -> s), then U on the
    system; pure states have w = 1 (RY(0)), so the gate count does not depend on the label.
    """
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    labels = np.array([0, 1] * (num_states // 2) + [1] * (num_states % 2))
    rng.shuffle(labels)
    A = np.zeros((num_states, dim, 2), dtype=complex)
    angles = np.empty((num_states, depth + 1, n, 3))
    weight, site = np.ones(num_states), rng.integers(0, n, num_states)
    for k, label in enumerate(labels):
        angles[k] = random_shallow_circuit(n, depth, rng)
        if label == 1:
            weight[k] = rng.uniform(*w_range)
        A0 = np.zeros((dim, 2), dtype=complex)
        A0[0, 0] = np.sqrt(weight[k])
        A0[1 << site[k], 1] = np.sqrt(1 - weight[k])
        A[k] = apply_shallow_circuit(A0, n, angles[k])
    return ShallowPurityData(n, depth, A, weight ** 2 + (1 - weight) ** 2, labels, angles, weight, site)


def shallow_prep_circuit(n, angles, w, s):
    """(n + 1)-qubit purification: system qubits 0..n-1, ancilla qubit n (never measured)."""
    qc = QuantumCircuit(n + 1, name="prep")
    qc.ry(2 * np.arccos(np.sqrt(np.clip(w, 0, 1))), n)
    qc.cx(n, int(s))
    depth = len(angles) - 1
    for layer in range(depth + 1):
        for q in range(n):
            qc.u(*angles[layer, q], q)
        if layer < depth:
            for a, b in brickwork_pairs(n, layer):
                qc.cz(a, b)
    return qc
