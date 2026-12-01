"""Stage 32 (E4): one two-pulse amplitude law for G^3 = G generators.

Frozen in notes/research_protocol32_unified_amplitude_2026-12-01.md, committed
before this module.  Both encodings use one generator family, the partial
flip G_{q,A} = sum_{x in A} |x xor e_q><x|: the cutoff-one bit flip has A =
all words, the cutoff-two code-preserving hop has A = words whose local code
word is zero or the one-hot target.  The amplitude is evaluated directly as
<r|R_b U R_a|w> with R = D - i sin(theta/2) G and through the proposition
A_D + sigma s^2 A_G; eight frozen checks compare them with the earlier
encoding-specific models, Aer, path counts and the angle law.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from typing import Callable

import numpy as np
from scipy.linalg import expm

from relational_atlas_i01.holdout import _twirl_family as family
from relational_atlas_i01.holdout import qiskit_rank_holdout24_charge_graph as graph
from relational_atlas_i01.holdout import qiskit_rank_holdout25_invalid_extension as extension
from relational_atlas_i01.holdout import qiskit_rank_holdout26_physical_access as physical
from relational_atlas_i01.holdout import qiskit_rank_holdout27a_exact_design as design27a
from relational_atlas_i01.holdout import qiskit_rank_holdout27b_twirl_shots as stage27b
from relational_atlas_i01.holdout import qiskit_rank_holdout29a_code_preserving_design as design29a
from relational_atlas_i01.holdout import qiskit_rank_holdout29a2_sampler_audit as audit29a2
from relational_atlas_i01.paths import PROJECT_ROOT


PROTOCOL = "notes/research_protocol32_unified_amplitude_2026-12-01.md"
RESULT = PROJECT_ROOT / "results" / "qiskit_rank_holdout32_unified_amplitude.json"
RANDOM_SEED = 2026123200
IDENTITY_ANGLES = (0.83, math.pi / 2, 2.0)
LAW_ANGLES = (0.4, 0.83, 1.2, math.pi / 2, 2.0, 2.8)
SIGN_PAIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
CUTOFF_ONE_PATHS = (7, 0, 2, 2)
TOLERANCES = {"C1": 1e-14, "C2": 1e-15, "C3_sparse": 1e-15, "C3_aer": 1e-11,
              "C4": 1e-15, "C5": 1e-16, "C6": 1e-17, "C8": 1e-16}


# --------------------------------------------------------------------------
# Partial-flip generators
# --------------------------------------------------------------------------

def all_active(size: int, bit: int) -> np.ndarray:
    return np.ones(size, dtype=bool)


def code_active(cutoff: int) -> Callable[[int, int], np.ndarray]:
    width = 2 * cutoff

    def mask(size: int, bit: int) -> np.ndarray:
        axis, local = divmod(bit, width)
        words = (np.arange(size) >> (width * axis)) & ((1 << width) - 1)
        return (words == 0) | (words == (1 << local))
    return mask


def generator(vector: np.ndarray, bit: int, active: np.ndarray) -> np.ndarray:
    """(G v)[x] = v[x xor e_bit] on the active set, zero elsewhere."""
    output = np.zeros_like(vector)
    words = np.flatnonzero(active)
    output[words] = vector[words ^ (1 << bit)]
    return output


def projector(vector: np.ndarray, active: np.ndarray) -> np.ndarray:
    return np.where(active, vector, 0)


def rotation(vector: np.ndarray, bit: int, active: np.ndarray, theta: float) -> np.ndarray:
    """exp(-i theta G / 2) v = D v - i sin(theta/2) G v with D = I + (cos - 1) G^2."""
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return vector + (c - 1) * projector(vector, active) - 1j * s * generator(vector, bit, active)


# --------------------------------------------------------------------------
# Encodings
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Encoding:
    name: str
    prepared: np.ndarray
    reference: np.ndarray
    clock: int
    settings: tuple
    classes: tuple
    active: Callable[[int, int], np.ndarray]
    angle: float
    shots_per_label: int


def cutoff_one() -> Encoding:
    prepared, reference = design27a.sector.vectors(design27a.N, design27a.BETA,
                                                    design27a.REFERENCE_BETA)
    settings = tuple((b, a, l, design27a.sector.phase_diagonal(design27a.N, angles))
                     for b, a, l, angles in design27a.cutoff_one_settings())
    return Encoding("cutoff_one", prepared, reference,
                    design27a.model15.clock_qubits(design27a.N), settings,
                    tuple(design27a.CLASSES), all_active, stage27b.ANGLE,
                    family.SHOTS_PER_LABEL)


def cutoff_two() -> Encoding:
    prepared, reference, _, _ = graph.weights_and_vectors(graph.N, graph.CUTOFF)
    settings = tuple((b, a, l, extension.phase_diagonal(graph.N, graph.CUTOFF, angles, "additive"))
                     for b, a, l, angles in graph.settings(graph.N))
    classes = tuple((name, source, return_) for name, _, source, return_ in design29a.CLASSES)
    return Encoding("cutoff_two", prepared, reference, design29a.CLOCK, settings, classes,
                    code_active(graph.CUTOFF), 2.0, 1 << 24)


def grid_shape(encoding: Encoding) -> tuple[int, int, int]:
    n = len({axis for _, axis, _, _ in encoding.settings})
    return (2, n, 2 * n + 1)


def direct_grid(encoding: Encoding, angle: float, sign_a: int, sign_b: int) -> np.ndarray:
    """p = 2^-clock |<r| R_b(-sb eps) U R_a(sa eps) |w>|^2, evaluated without the proposition."""
    size = len(encoding.prepared)
    values = np.zeros((len(encoding.classes), *grid_shape(encoding)))
    for k, (_, source, return_) in enumerate(encoding.classes):
        active_a, active_b = encoding.active(size, source), encoding.active(size, return_)
        first = rotation(encoding.prepared.astype(complex), source, active_a, sign_a * angle)
        for block, axis, label, phases in encoding.settings:
            state = rotation(phases * first, return_, active_b, -sign_b * angle)
            values[k, block, axis, label] = abs(np.vdot(encoding.reference, state)) ** 2
    return values / (1 << encoding.clock)


def terms(encoding: Encoding, angle: float) -> dict:
    """Angle-free pieces C0, C1, C2, A_G and the odd terms at *angle*, per class and setting."""
    size = len(encoding.prepared)
    c = math.cos(angle / 2)
    names = ("C0", "C1", "C2", "AG", "odd_source", "odd_return")
    out = {key: np.zeros((len(encoding.classes), *grid_shape(encoding)), dtype=complex)
           for key in names}
    r, w = encoding.reference, encoding.prepared.astype(complex)
    for k, (_, source, return_) in enumerate(encoding.classes):
        active_a, active_b = encoding.active(size, source), encoding.active(size, return_)
        w_proj = projector(w, active_a)
        w_hop = generator(w, source, active_a)
        d_a = w + (c - 1) * w_proj
        for block, axis, label, phases in encoding.settings:
            cell = k, block, axis, label
            out["C0"][cell] = np.vdot(r, phases * w)
            out["C1"][cell] = (np.vdot(r, projector(phases * w, active_b)) +
                               np.vdot(r, phases * w_proj))
            out["C2"][cell] = np.vdot(r, projector(phases * w_proj, active_b))
            out["AG"][cell] = np.vdot(r, generator(phases * w_hop, return_, active_b))
            d_b_of = lambda v: v + (c - 1) * projector(v, active_b)  # noqa: E731
            out["odd_source"][cell] = np.vdot(r, d_b_of(phases * w_hop))
            out["odd_return"][cell] = np.vdot(r, generator(phases * d_a, return_, active_b))
    return out


def proposition_grid(pieces: dict, angle: float, sign: int, clock: int) -> np.ndarray:
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    a_d = pieces["C0"] + (c - 1) * pieces["C1"] + (c - 1) ** 2 * pieces["C2"]
    return np.abs(a_d + sign * s * s * pieces["AG"]) ** 2 / (1 << clock)


def contrasts(values: np.ndarray, shots_per_label: int) -> np.ndarray:
    return np.array([family.exact_contrast(v, shots_per_label)[0] for v in values])


def path_counts(prepared_support: np.ndarray, reference_support: np.ndarray, size: int,
                classes, active) -> list[int]:
    indicator = np.zeros(size)
    indicator[prepared_support] = 1.0
    target = np.zeros(size, dtype=bool)
    target[reference_support] = True
    counts = []
    for _, source, return_ in classes:
        hops = generator(generator(indicator, source, active(size, source)),
                         return_, active(size, return_))
        counts.append(int(np.count_nonzero(hops[target])))
    return counts


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def identity_check() -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    matrices = {"X": np.array([[0, 1], [1, 0]], dtype=complex)}
    hop = np.zeros((16, 16), dtype=complex)
    hop[0, 1 << 2] = hop[1 << 2, 0] = 1
    matrices["H_code"] = hop
    for draw in range(5):
        z = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        q, _ = np.linalg.qr(z)
        spectrum = rng.choice([-1.0, 0.0, 1.0], size=8)
        matrices[f"random_{draw}"] = q @ np.diag(spectrum) @ q.conj().T
    errors = {}
    for name, g in matrices.items():
        if np.max(np.abs(g @ g @ g - g)) > 1e-12:
            raise ValueError(f"{name} does not satisfy G^3 = G")
        errors[name] = max(
            float(np.max(np.abs(expm(-0.5j * theta * g) -
                                (np.eye(len(g)) + (math.cos(theta / 2) - 1) * g @ g -
                                 1j * math.sin(theta / 2) * g))))
            for theta in IDENTITY_ANGLES)
    return errors


def study() -> dict:
    encodings = {"cutoff_one": cutoff_one(), "cutoff_two": cutoff_two()}
    direct = {name: {pair: direct_grid(enc, enc.angle, *pair) for pair in SIGN_PAIRS}
              for name, enc in encodings.items()}
    pieces = {name: terms(enc, enc.angle) for name, enc in encodings.items()}

    c1 = identity_check()

    reference27b = stage27b.exact_probabilities()
    c2 = max(float(np.max(np.abs(direct["cutoff_one"][(1, sign)][k] -
                                 reference27b[name]["plus" if sign == 1 else "minus"])))
             for k, (name, _, _) in enumerate(encodings["cutoff_one"].classes)
             for sign in (1, -1))

    sparse, _ = design29a.sparse_model(2.0)
    _, events = audit29a2.frozen_design()
    c3_sparse = max(float(np.max(np.abs(direct["cutoff_two"][(1, sign)][k] -
                                        sparse[name][design29a.SIGNS.index(sign)])))
                    for k, (name, _, _) in enumerate(encodings["cutoff_two"].classes)
                    for sign in (1, -1))
    c3_aer = max(float(np.max(np.abs(direct["cutoff_two"][(1, sign)][k] -
                                     events[name][design29a.SIGNS.index(sign)][..., 0])))
                 for k, (name, _, _) in enumerate(encodings["cutoff_two"].classes)
                 for sign in (1, -1))

    c4 = max(float(np.max(np.abs(p[key]))) for p in pieces.values()
             for key in ("odd_source", "odd_return"))
    c5 = max(float(max(np.max(np.abs(grids[(1, 1)] - grids[(-1, -1)])),
                       np.max(np.abs(grids[(1, -1)] - grids[(-1, 1)]))))
             for grids in direct.values())
    c6 = {}
    for name, enc in encodings.items():
        c = math.cos(enc.angle / 2)
        a_d = pieces[name]["C0"] + (c - 1) * pieces[name]["C1"] + (c - 1) ** 2 * pieces[name]["C2"]
        c6[name] = float(np.max(np.abs(contrasts(np.abs(a_d) ** 2 / (1 << enc.clock),
                                                 enc.shots_per_label))))

    c7 = {"cutoff_one_n3": path_counts(
        np.flatnonzero(encodings["cutoff_one"].prepared),
        np.flatnonzero(encodings["cutoff_one"].reference),
        len(encodings["cutoff_one"].prepared), encodings["cutoff_one"].classes, all_active)}
    for n in (2, 3, 4):
        indices, _ = graph.support(n, graph.CUTOFF)
        c7[f"cutoff_two_n{n}"] = path_counts(indices, indices, 1 << (2 * graph.CUTOFF * n),
                                             extension.classes(graph.CUTOFF),
                                             code_active(graph.CUTOFF))
    c7_expected = {"cutoff_one_n3": list(CUTOFF_ONE_PATHS),
                   **{f"cutoff_two_n{n}": list(physical.FROZEN_COUNTS[n]) for n in (2, 3, 4)}}

    c8 = 0.0
    law_rows = []
    for name, enc in encodings.items():
        angle_free = terms(enc, enc.angle)
        for angle in LAW_ANGLES:
            for sign in (1, -1):
                predicted = contrasts(proposition_grid(angle_free, angle, sign, enc.clock),
                                      enc.shots_per_label)
                observed = contrasts(direct_grid(enc, angle, 1, sign), enc.shots_per_label)
                error = float(np.max(np.abs(predicted - observed)))
                c8 = max(c8, error)
                law_rows.append({"encoding": name, "angle": angle, "sign": sign,
                                 "max_abs_error": error,
                                 "max_abs_contrast": float(np.max(np.abs(observed)))})

    criteria = {
        "C1": (c1, max(c1.values()) <= TOLERANCES["C1"]),
        "C2": (c2, c2 <= TOLERANCES["C2"]),
        "C3": ({"sparse": c3_sparse, "aer": c3_aer},
               c3_sparse <= TOLERANCES["C3_sparse"] and c3_aer <= TOLERANCES["C3_aer"]),
        "C4": (c4, c4 <= TOLERANCES["C4"]),
        "C5": (c5, c5 <= TOLERANCES["C5"]),
        "C6": (c6, max(c6.values()) <= TOLERANCES["C6"]),
        "C7": ({"observed": c7, "expected": c7_expected}, c7 == c7_expected),
        "C8": (c8, c8 <= TOLERANCES["C8"]),
    }
    criteria = {key: {"observed": value, "passed": bool(passed)}
                for key, (value, passed) in criteria.items()}

    # Exploratory: size of the parts at the design angles.
    parts = {}
    for name, enc in encodings.items():
        c, s = math.cos(enc.angle / 2), math.sin(enc.angle / 2)
        p = pieces[name]
        a_d = p["C0"] + (c - 1) * p["C1"] + (c - 1) ** 2 * p["C2"]
        interference = contrasts(2 * s * s * (a_d.conj() * p["AG"]).real / (1 << enc.clock),
                                 enc.shots_per_label)
        square = contrasts(s ** 4 * np.abs(p["AG"]) ** 2 / (1 << enc.clock), enc.shots_per_label)
        parts[name] = {
            cls: {"interference_contrast": interference[k].tolist(),
                  "transfer_square_contrast": square[k].tolist()}
            for k, (cls, _, _) in enumerate(enc.classes)}
    return {"criteria": criteria,
            "all_preregistered_checks_passed": all(r["passed"] for r in criteria.values()),
            "angle_law": law_rows, "contrast_parts_at_design_angle": parts}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    output = {"protocol": PROTOCOL, "tolerances": TOLERANCES, **study()}
    RESULT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": output["criteria"],
                      "all_preregistered_checks_passed": output["all_preregistered_checks_passed"]},
                     indent=2))


if __name__ == "__main__":
    main()
