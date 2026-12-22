"""Audit native and FP32 residual scoring separately on matched held-out inputs."""
import math
import torch
from joint.acquisition import write
from joint.conventional import TASKS, loss
from joint.groot import base, capture, checkpoint_digest, signature
from joint.mathops import AUX
from joint.run import load


def compare(report, key, historical, native, cached, repeated):
    def matches(a, b):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-5)

    row = dict(
        historical=historical,
        native=native,
        cached=cached,
        repeated=repeated,
        relative_gap=(cached - native) / max(abs(native), 1e-12),
        historical_ok=matches(native, historical),
        historical_gap=(native - historical) / max(abs(historical), 1e-12),
        native_ok=matches(native, cached),
        cache_ok=matches(cached, repeated),
    )
    report[key] = row
    print("PARITY", key, row, flush=True)
    if not row["historical_ok"]:
        print("HISTORICAL DRIFT", key, row["historical_gap"], flush=True)
    # Historical results are a separate reproducibility check. Fail closed
    # on large shifts, nonfinite values, or any mismatched paired score.
    return (
        all(math.isfinite(v) and v >= 0 for v in (historical, native, cached, repeated))
        and row["native_ok"]
        and row["cache_ok"]
        and abs(row["historical_gap"]) <= 0.005
    )


def replay_task(model, proc, cfg, data, train, held, n, horizon, make_sample, cached):
    train_rows = [r for r in data.index if r[0] in train]
    test_rows = [r for r in data.index if r[0] in held]
    if cached["frames"].tolist() != [list(r) for r in test_rows]:
        raise ValueError("Held-out frame ordering mismatch")
    rows = train_rows + test_rows
    start = len(train_rows)
    native = {j: [] for j in held}
    repeated = {j: [] for j in held}
    for i in range(start - start % 2, len(rows), 2):
        chunk = rows[i : i + 2]

        def batch():
            torch.manual_seed(n * 100000 + i)
            samples = [make_sample(proc, cfg, data, *r) for r in chunk]
            return dict(proc.collator(samples)["inputs"])

        with torch.no_grad():
            values = loss(model, batch(), horizon).tolist()
        h, y = capture(model, batch(), horizon)
        for offset, (j, _) in enumerate(chunk):
            if j not in native:
                continue
            pos = (i + offset - start) * horizon
            sl = slice(pos, pos + horizon)
            if not torch.all(cached["demo"][sl] == j):
                raise ValueError("Wrong held-out demo ID")
            torch.testing.assert_close(h[offset], cached["h"][sl], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(y[offset], cached["y"][sl], rtol=1e-4, atol=1e-5)
            native[j].append(values[offset])
            repeated[j].append(y[offset].double().square().sum(-1).mean().item())
    return tuple(
        sum(sum(v) / len(v) for v in d.values()) / len(d) for d in (native, repeated)
    )


def audit(folder, meta, ref, weights, baseline):
    from vlu.data import load_demos, make_sample
    from joint.ft_ridge import rows

    if (
        meta["ft_sha256"] != checkpoint_digest(weights)
        or meta["seed"] != 0
        or meta["batch"] != 2
        or any(meta.get(k) != v for k, v in signature().items())
    ):
        raise ValueError("Cache provenance mismatch")
    model, proc, cfg = base(0, weights)
    split = meta["selection"]
    report = {}
    ok = True
    path = folder.parent / "parity.json"
    for n, k in enumerate(TASKS, len(AUX)):
        data = load_demos(cfg, (k,))[k]
        training = rows(folder, meta, k)
        expected = [list(r) for r in data.index if r[0] in split[k]]
        if training["frames"].tolist() != expected:
            raise ValueError(f"Training frames changed for {k}")
        del training
        native, repeated = replay_task(
            model,
            proc,
            cfg,
            data,
            split[k],
            split["test"][k],
            n,
            meta["horizon"],
            make_sample,
            rows(folder, meta, k, True),
        )
        ok &= compare(report, k, ref[k], native, baseline[k], repeated)
        write(path, report)
        del data
    means = [
        sum(report[k][name] for k in TASKS) / len(TASKS)
        for name in ("native", "repeated")
    ]
    ok &= compare(report, "macro", ref["macro"], means[0], baseline["macro"], means[1])
    write(path, report)
    if not ok:
        raise ValueError("FT parity audit failed; inspect parity.json")
