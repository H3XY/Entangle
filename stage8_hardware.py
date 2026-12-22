"""Stage 8 on hardware: pure vs mixed with shallow random circuits, 3 qubits by default.

Stage 7 ran the purity test at 2 qubits. Here the states come from shallow brickwork circuits
(entangle/states.py, make_shallow_purity_data), so 3 qubits fit: each state is a (n + 1)-qubit
purification whose ancilla is never measured, and the two-copy circuit uses 2(n + 1) qubits.

One job holds, for every test and calibration state:
  - QNN 2-copy: two preparations + the trained parity model (trained exactly, in simulation, on
    Haar states only), copies / 2 shots
  - shadows: the preparation measured in all 3^n Pauli settings, copies // 3^n shots each

Three methods are compared at equal copies (preparations) of each state:
  QNN 2-copy | shadows, global + local purities | shadows, all subsystem purities
Readouts are refitted on `--calibrate` labelled states run in the same job (QNN: logistic
regression on P(class 1); shadows: the better on the test set of logistic regression and RBF SVM,
which favours the classical side). Fewer copies: shots drawn without replacement from the counts;
for shadows c of all snapshots, so the settings of a small subset are random, as in the simulation.
The "ideal" rows send noise-free counts of the same size through the same analysis.

Uncertainty: `--boot` bootstrap replicates resample test states, calibration states (each within
its class) and shots, and refit the readouts.

Usage:
    python stage8_hardware.py --fake                       # FakeMarrakesh noise model, no account
    python stage8_hardware.py --noise-from ibm_fez         # noise model from the live calibration, not billed
    python stage8_hardware.py --backend ibm_fez --tag ibm_fez   # real device, asks first
    python stage8_hardware.py --repeat ibm_fez --tag ibm_fez_run2   # same circuits again, asks first
    python stage8_hardware.py --reanalyse ibm_fez          # redo the analysis from the saved counts

Real runs go through the budget guard in entangle/ibm.py (--floor, --cap).
"""
import argparse
import gzip
import json
import os
import time
import warnings
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from entangle import ibm, report
from entangle.circuits import two_copy_model
from entangle.measure import basis_probs, shadow_subset_purities
from entangle.qnn import QuantumClassifier
from entangle.states import make_purity_data, make_shallow_purity_data
from stage7_hardware_purity import wilson
from stage8_shallow_purity import LOCAL, METHODS, QNN, SUBSETS, crossing, hardware_circuits

warnings.filterwarnings("ignore", category=DeprecationWarning)


def all_settings(n):
    return np.array(list(product(range(3), repeat=n)))


# --------------------------------------------------------------------------- #
# Circuits and layout
# --------------------------------------------------------------------------- #

def log_fidelity(backend, circuit):
    """Sum of log(1 - error) over the gates and measurements of an ISA circuit."""
    total = 0.0
    for inst in circuit.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        prop = backend.target[name].get(qs) if name in backend.target.operation_names else None
        if prop is not None and prop.error:
            total += np.log(max(1e-6, 1 - prop.error))
    return total


def choose_layout(backend, probes, tries=30):
    """Physical qubits with the best estimated fidelity, averaged over the probe circuits."""
    best = None
    for seed in range(tries):
        probe = probes[seed % len(probes)]
        where = ibm.transpile(backend, probe, seed).layout.initial_virtual_layout(filter_ancillas=True)
        layout = [where[q] for q in probe.qubits]
        score = float(np.mean([log_fidelity(backend, c)
                               for c in ibm.transpile(backend, probes, 0, initial_layout=layout)]))
        if best is None or score > best[1]:
            best = (layout, score)
    return best


# --------------------------------------------------------------------------- #
# Analysis: arrays of counts, the same code for device and ideal data
# --------------------------------------------------------------------------- #

def counts_array(counts, size):
    out = np.zeros((len(counts), size), dtype=int)
    for i, c in enumerate(counts):
        for b, v in c.items():
            out[i, int(b, 2)] += v
    return out


def ideal_counts(states, p_exact, n, shots_q, per, rng):
    """Noise-free counts of the same size: (odd-outcome counts, (N, 3^n, 2^n) shadow counts)."""
    sh = np.array([[rng.multinomial(per, p / p.sum()) for p in (basis_probs(A, n, s) for s in all_settings(n))]
                   for A in states])
    return rng.binomial(shots_q, np.clip(p_exact, 0, 1)), sh


def snapshots(cells, k, n, rng):
    """k snapshots drawn without replacement from one state's flat (3^n * 2^n) counts."""
    draw = cells if k >= cells.sum() else rng.multivariate_hypergeometric(cells, k)
    idx = np.repeat(np.arange(len(cells)), draw)
    return all_settings(n)[idx // 2 ** n], (idx % 2 ** n)[:, None] >> np.arange(n) & 1


def features(odd, sh, shots_q, c, n, rng):
    """QNN P(class 1) from c/2 shots, and all subsystem purities from c snapshots, per state."""
    kq = min(c // 2, shots_q)
    p = rng.hypergeometric(odd, shots_q - odd, kq) / kq
    sub = np.array([shadow_subset_purities(*snapshots(x.reshape(-1), c, n, rng))[1:] for x in sh])
    return p[:, None], sub


def readouts():
    return (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")))


def accuracies(p, sub, y, test, cal, n):
    """Test accuracy of the three methods, readouts fitted on the calibration rows `cal`."""
    acc = {QNN: float(np.mean(LogisticRegression(C=1e4).fit(p[cal], y[cal]).predict(p[test]) == y[test]))}
    local = [2 ** n - 2] + [(1 << q) - 1 for q in range(n)]
    for name, X in ((LOCAL, sub[:, local]), (SUBSETS, sub)):
        acc[name] = max(float(np.mean(m.fit(X[cal], y[cal]).predict(X[test]) == y[test])) for m in readouts())
    return acc


def sweep(data, y, nt, n, copies, shots_q, rng, resamples):
    """Mean accuracy per copy count over random shot subsets."""
    test, cal = np.arange(nt), np.arange(nt, len(y))
    out = {m: [] for m in METHODS}
    for c in copies:
        a = [accuracies(*features(*data, shots_q, c, n, rng), y, test, cal, n) for _ in range(resamples)]
        for m in METHODS:
            out[m].append(float(np.mean([x[m] for x in a])))
    return out


def bootstrap(task):
    """Replicates of copies-needed: resample states (within class) and shots, refit, find the crossing."""
    data, y, nt, n, copies, shots_q, target, reps, seed = task
    rng = np.random.default_rng(seed)
    odd, sh = data
    out = []
    for _ in range(reps):
        pick = [np.concatenate([rng.choice(np.flatnonzero(y[a:b] == k) + a, int((y[a:b] == k).sum()))
                                for k in (0, 1)]) for a, b in ((0, nt), (nt, len(y)))]
        idx = np.concatenate(pick)
        o = rng.binomial(shots_q, odd[idx] / shots_q)
        tot = sh.sum(axis=2, keepdims=True)
        s = rng.multinomial(tot[idx, :, 0], sh[idx] / tot[idx])
        curves = {m: [] for m in METHODS}
        for c in copies:
            a = accuracies(*features(o, s, shots_q, c, n, rng), y[idx], np.arange(nt), np.arange(nt, len(y)), n)
            for m in METHODS:
                curves[m].append(a[m])
        out.append({m: crossing(copies, curves[m], target) for m in METHODS})
    return out


def summarise_boot(reps, top):
    """Median and 95% interval of copies needed; a replicate that never reaches the target counts as > top."""
    out = {"replicates": len(reps)}
    val = {m: np.array([np.inf if r[m] is None else r[m] for r in reps]) for m in METHODS}
    for m in METHODS:
        q = np.quantile(val[m], [0.5, 0.025, 0.975], method="nearest")
        out[m] = {"median": None if np.isinf(q[0]) else float(q[0]),
                  "ci95": [None if np.isinf(v) else float(v) for v in q[1:]],
                  "reached_target": float(np.mean(np.isfinite(val[m])))}
    for m in (LOCAL, SUBSETS):
        # A method that never got there is at least at `top`, so this ratio is a lower bound there.
        r = np.minimum(val[m], top) / np.minimum(val[QNN], top)
        out[f"ratio {m}"] = {"median": float(np.median(r)), "ci95": np.quantile(r, [0.025, 0.975]).tolist(),
                             "p_not_above_1": float(np.mean(r <= 1))}
    return out


def analyse(odd, sh, p_exact, data, args):
    """Everything computed from counts. `odd`, `sh` hold test states first, then calibration states."""
    from concurrent.futures import ProcessPoolExecutor
    n, nt, y = args.qubits, args.test, data.y
    shots_q = args.copies // 2
    copies = [c for c in (8, 16, 32, 64, 128, 256, 512, 1024) if c <= args.copies]
    rng = np.random.default_rng(args.seed + 91)
    sets = {"device": (odd, sh), "ideal": ideal_counts(data.states, p_exact, n, shots_q, sh[0, 0].sum(), rng)}
    out = {"copies": copies, "target": args.target}
    with ProcessPoolExecutor(args.workers) as pool:
        for tag, d in sets.items():
            acc = sweep(d, y, nt, n, copies, shots_q, rng, args.resamples)
            block = max(1, args.boot // (2 * args.workers))
            tasks = [(d, y, nt, n, copies, shots_q, args.target, block, [args.seed, tag == "ideal", k])
                     for k in range(-(-args.boot // block))]
            reps = [r for part in pool.map(bootstrap, tasks) for r in part]
            out[tag] = {"accuracy": acc, "copies_needed": {m: crossing(copies, acc[m], args.target) for m in METHODS},
                        "bootstrap": summarise_boot(reps, copies[-1]),
                        "wilson95_at_max": {m: wilson(acc[m][-1], nt) for m in METHODS}}
    p = odd / shots_q
    full = np.array([shadow_subset_purities(*snapshots(x.reshape(-1), 10 ** 9, n, rng))[-1] for x in sh])
    out["purity"] = {"true": data.purity.tolist(), "qnn": (1 - 2 * p).tolist(), "shadows": full.tolist(),
                     "qnn_mean_shift_p": {str(k): float(np.mean((p - p_exact)[y == k])) for k in (0, 1)},
                     "correlation": {"qnn": float(np.corrcoef(data.purity, 1 - 2 * p)[0, 1]),
                                     "shadows": float(np.corrcoef(data.purity, full)[0, 1])}}
    return out


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

def prepare(args):
    """States and the trained model (fixed by the seeds, so a reanalysis rebuilds them exactly)."""
    n = args.qubits
    data = make_shallow_purity_data(n, args.test, args.depth, seed=args.seed + 88000)
    cal = make_shallow_purity_data(n, args.calibrate, args.depth, seed=args.seed + 88500)
    for f in ("states", "purity", "y", "angles", "weight", "site"):
        setattr(data, f, np.concatenate([getattr(data, f), getattr(cal, f)]))
    small = make_purity_data(2, 200, seed=700)
    base = QuantumClassifier(two_copy_model(2, "parity", shared=True)).fit(small.states, small.y, maxiter=150,
                                                                          restarts=2, seed=0)
    train = make_purity_data(n, 200, seed=100 * n)
    model = two_copy_model(n, "parity", shared=True)
    clf = QuantumClassifier(model).fit(train.states, train.y, maxiter=30, init=base.weights, seed=0)
    return data, model, clf


def circuits(data, model, weights, n):
    qnn, sh = [], []
    for i in range(len(data.y)):
        q, _ = hardware_circuits(model, weights, data.circuit(i), n)
        qnn.append(q)
        sh += [hardware_circuits(model, weights, data.circuit(i), n, s)[1] for s in all_settings(n)]
    return qnn, sh


def raw_path(tag):
    os.makedirs(report.path("ibm_raw"), exist_ok=True)
    return report.path(os.path.join("ibm_raw", f"stage8_hardware_{tag}.json.gz"))


def measure(args, tag, data, model, clf):
    """Submit one job and save its raw counts before anything else can fail."""
    n = args.qubits
    if args.noise_from:   # reads the device's current calibration; runs locally and submits nothing
        from qiskit_aer import AerSimulator
        backend = AerSimulator.from_backend(ibm.get_backend(False, backend=args.noise_from), seed_simulator=args.seed)
    else:
        backend = ibm.get_backend(args.fake, args.backend_fake, args.backend, min_qubits=2 * n + 2)
    budget = None if args.fake else ibm.Budget(floor=args.floor, cap=args.cap)
    if args.repeat:   # the archived circuits of an earlier run, gate for gate: no new transpilation
        from fetch_ibm_results import load_circuits
        with gzip.open(raw_path(args.repeat), "rt") as f:
            first = json.load(f)
        layout, score = first["layout"], first["log_fidelity_estimate"]
        isa = load_circuits(first["job"]["job_id"])
        assert len(isa) == len(data.y) * (1 + 3 ** n)
        isa_q, isa_s = isa[:len(data.y)], isa[len(data.y):]
    else:
        qnn, sh = circuits(data, model, clf.weights, n)
        layout, score = (args.layout, None) if args.layout else choose_layout(backend, qnn[:6])
        isa_q = ibm.transpile(backend, qnn, 0, initial_layout=layout)
        isa_s = ibm.transpile(backend, sh, 0, initial_layout=layout[:n + 1])
    shots_q, per = args.copies // 2, args.copies // 3 ** n
    print(f"  qubits {layout}; {len(isa_q)} QNN circuits x {shots_q} shots, {len(isa_s)} shadow x {per}", flush=True)
    counts, info = ibm.run_pubs(backend, isa_q + isa_s, [shots_q] * len(isa_q) + [per] * len(isa_s), seed=args.seed,
                                simulator=args.fake, budget=budget, label=f"stage8 {tag}", transpiled=True)
    two_q = np.array(info.pop("two_qubit_gates"))
    info.pop("layouts")
    s_q = two_q[len(isa_q):].reshape(len(isa_q), -1)[:, 0]
    raw = {"job": info, "layout": [int(q) for q in layout], "log_fidelity_estimate": score,
           "two_qubit_gates": {k: {str(c): float(np.mean(v[data.y == c])) for c in (0, 1)}
                               for k, v in (("qnn", two_q[:len(isa_q)]), ("shadow", s_q))},
           "settings": vars(args), "counts": counts}
    with gzip.open(raw_path(tag), "wt") as f:
        json.dump(raw, f)
    raw["calibration_snapshot"] = ibm.calibration_snapshot(backend, info["physical_qubits"])
    with gzip.open(raw_path(tag), "wt") as f:
        json.dump(raw, f)


def write_outputs(tag, raw, res, args):
    job, L = raw["job"], res["copies"]
    report.save_json(f"stage8_hardware_{tag}.json", {k: v for k, v in raw.items() if k != "counts"} | {"analysis": res})
    top = L[-1]
    num = lambda v: f"> {top}" if v is None else f"{v:.0f}"  # noqa: E731
    need, curves = [], []
    for src in ("ideal", "device"):
        b = res[src]["bootstrap"]
        for m in METHODS:
            r = b.get(f"ratio {m}")
            need.append([src, m, num(res[src]["copies_needed"][m]),
                         f"{num(b[m]['median'])} [{num(b[m]['ci95'][0])}, {num(b[m]['ci95'][1])}]",
                         "–" if r is None else f"{r['median']:.1f} [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]"])
            curves.append([src, m] + [f"{a:.3f}" for a in res[src]["accuracy"][m]])
    g, pu = raw["two_qubit_gates"], res["purity"]
    fake = " (simulated noise)" if job["simulator"] else ""
    billed = "not billed" if job["quantum_seconds"] is None else f"{job['quantum_seconds']:.0f} quantum seconds"
    report.save_text(f"stage8_hardware_{tag}.md", "\n".join([
        f"# Stage 8 on {job['backend']}{fake}: pure or mixed, {args.qubits} qubits, depth {args.depth}", "",
        f"Job {job['job_id']}, {job['submitted_utc'][:19]} UTC, {job['circuits']} circuits, {job['total_shots']} shots, "
        f"{billed}. {args.test} test and {args.calibrate} calibration states, {args.copies} copies per state and "
        f"method. Physical qubits (copy 1 system, ancilla; copy 2 the same): {raw['layout']}.", "",
        f"## Copies of each test state needed for {args.target:.0%}", "",
        "Readouts refitted on the calibration states. 'Ideal' = noise-free counts through the same analysis. "
        f"Bootstrap: median [95% interval] over {res['device']['bootstrap']['replicates']} resamplings of states and "
        "shots. Ratio = copies relative to the QNN; a method that never reaches the target is counted at "
        f"{top} copies there. Shadows: the better of two learners on the test set, which favours them.", "",
        report.md_table(["Data", "Method", "Point estimate", "Bootstrap", "Ratio to QNN"], need), "",
        "## Accuracy vs copies", "", report.md_table(["Data", "Method"] + [str(c) for c in L], curves), "",
        "## Noise", "",
        f"- Two-qubit gates per circuit (pure / mixed): QNN {g['qnn']['0']:.1f} / {g['qnn']['1']:.1f}, "
        f"shadows {g['shadow']['0']:.1f} / {g['shadow']['1']:.1f}.",
        f"- Mean shift of the QNN's P(class 1), device minus exact: pure {pu['qnn_mean_shift_p']['0']:+.3f}, "
        f"mixed {pu['qnn_mean_shift_p']['1']:+.3f}.",
        f"- Correlation of measured with true purity: QNN {pu['correlation']['qnn']:.3f}, "
        f"shadows {pu['correlation']['shadows']:.3f}.", ""]))

    fig, axes = report.axes_grid(2, f"Stage 8 on {job['backend']}{fake}: {args.qubits} qubits, depth {args.depth}",
                                 width=5.4)
    for ax, src, title in zip(axes, ("ideal", "device"), ("Noise-free, same shots", "Device, recalibrated")):
        for m, fam in ((QNN, "quantum"), (LOCAL, "classical_snap"), (SUBSETS, "classical_snap_alt")):
            report.line(ax, L, res[src]["accuracy"][m], m, fam, dashed=m == QNN)
        ax.axhline(args.target, color=report.INK2, linewidth=1, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(L)
        ax.set_xticklabels([str(c) for c in L], fontsize=8)
        ax.set_ylim(0.4, 1.02)
        ax.set_xlabel("copies of each test state")
        ax.set_ylabel("test accuracy")
        ax.set_title(title, fontsize=10, loc="left")
    report.finish(fig, axes, f"stage8_hardware_{tag}.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fake", action="store_true")
    p.add_argument("--backend-fake", default="FakeMarrakesh")
    p.add_argument("--noise-from", metavar="DEVICE", help="simulate with a noise model built from this device's "
                   "current calibration (needs an account, submits nothing)")
    p.add_argument("--backend", default="ibm_fez")
    p.add_argument("--qubits", type=int, default=3)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--test", type=int, default=60)
    p.add_argument("--calibrate", type=int, default=40)
    p.add_argument("--copies", type=int, default=1024)
    p.add_argument("--target", type=float, default=0.9)
    p.add_argument("--resamples", type=int, default=20, help="shot subsets per copy count")
    p.add_argument("--boot", type=int, default=400)
    p.add_argument("--layout", type=int, nargs="+", help="2(n + 1) physical qubits (default: best estimated)")
    p.add_argument("--tag", help="output name suffix")
    p.add_argument("--repeat", metavar="TAG", help="submit the archived circuits of this earlier run again, unchanged")
    p.add_argument("--reanalyse", metavar="TAG", help="no device: redo the analysis from the saved counts")
    p.add_argument("--floor", type=float, default=125.0, help="least quantum seconds the account must keep")
    p.add_argument("--cap", type=float, default=70.0, help="most quantum seconds this run may spend")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--yes", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    args.fake = args.fake or bool(args.noise_from)
    if args.noise_from:
        args.tag = args.tag or f"{args.noise_from}_noise_model"
    tag = args.reanalyse or args.tag or (args.backend_fake.lower() if args.fake else "ibm")
    if args.reanalyse or args.repeat:
        with gzip.open(raw_path(args.reanalyse or args.repeat), "rt") as f:
            saved = json.load(f)["settings"]
        for k in ("qubits", "depth", "test", "calibrate", "copies", "seed"):
            setattr(args, k, saved[k])
    data, model, clf = prepare(args)
    if not args.reanalyse:
        if not args.fake and os.path.exists(raw_path(tag)):
            raise SystemExit(f"{raw_path(tag)} exists: pass another --tag so a real run is not overwritten.")
        n_states, per = args.test + args.calibrate, args.copies // 3 ** args.qubits
        est = ibm.estimate_seconds(n_states * (args.copies // 2 + per * 3 ** args.qubits))
        if not args.fake and not args.yes and input(
                f"This sends {n_states * (1 + 3 ** args.qubits)} circuits to {args.backend} (~{est:.0f} s of quantum "
                "time). Continue? [y/N] ").strip().lower() != "y":
            raise SystemExit("Cancelled.")
        measure(args, tag, data, model, clf)
        print(f"  measured in {time.time() - t0:.0f}s", flush=True)
    with gzip.open(raw_path(tag), "rt") as f:
        raw = json.load(f)
    n, N = args.qubits, len(data.y)
    odd = counts_array(raw["counts"][:N], 4 ** n)[:, np.asarray(model.readout, bool)].sum(1)
    sh = counts_array(raw["counts"][N:], 2 ** n).reshape(N, 3 ** n, 2 ** n)
    res = analyse(odd, sh, clf.raw_proba(data.states), data, args)
    write_outputs(tag, raw, res, args)
    for src in ("ideal", "device"):
        print(f"  {src:<7}" + "; ".join(f"{m}: {res[src]['copies_needed'][m] or float('nan'):.0f}" for m in METHODS))
    print(f"Done in {time.time() - t0:.0f}s. Results: results/stage8_hardware_{tag}.{{json,md,png}}")


if __name__ == "__main__":
    main()
