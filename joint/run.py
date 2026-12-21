"""CPU smoke pipeline and production fitting from immutable per-goal features."""

import argparse
import json
import time
from pathlib import Path

import torch

from joint.heads import build
from joint.mathops import (
    ARMS,
    AUX,
    STREAM,
    STUDY,
    Ledger,
    episode,
    mse,
    solve,
    stats,
)


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def log(path, record):
    with path.open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f, flush=True)


def toy(root):
    rng = torch.Generator().manual_seed(71)
    w = torch.randn(12, 3, generator=rng)
    for k in AUX + "ABCDE":
        h = torch.randn(256, 12, generator=rng)
        save(
            dict(
                h=h,
                y=h @ w + 0.1 * torch.randn(256, 3, generator=rng),
                demo=torch.arange(8).repeat_interleave(32),
            ),
            root / f"{k}.pt",
        )
    save({"mode": "synthetic", "width": 12, "dims": 3}, root / "manifest.pt")


def partitions(data):
    ids = data["demo"]
    demos = ids.unique(sorted=True)
    if len(demos) < 2:
        raise ValueError("Need two or more complete demonstration groups")
    return [torch.where(torch.isin(ids, group))[0] for group in demos.chunk(2)]


def practice(root, out, arm, net, cfg, device):
    pool = {}
    for k in AUX:
        a = load(root / f"{k}.pt")
        pool[k] = [(a["h"][i], a["y"][i]) for i in partitions(a)]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    state = out / "resume.pt"
    start = 0
    if state.exists():
        old = load(state)
        net.load_state_dict(old["net"])
        opt.load_state_dict(old["opt"])
        start = old["step"]
        history = out / "practice.jsonl"
        if history.exists():
            lines = history.read_text().splitlines()
            history.write_text(
                "".join(
                    line + "\n" for line in lines if json.loads(line)["step"] <= start
                )
            )
    elif (out / "practice.jsonl").exists():
        (out / "practice.jsonl").write_text("")
    last = time.monotonic()
    for step in range(start, cfg.steps):
        seed = cfg.seed * 1000000 + step
        rng = torch.Generator().manual_seed(seed)
        keys = [AUX[i] for i in torch.randperm(len(AUX), generator=rng)[:3]]
        tensors = []
        for part in (0, 1):
            batch = []
            for k in keys:
                h, y = pool[k][part]
                ix = torch.randint(len(h), (cfg.rows,), generator=rng)
                batch.append((h[ix], y[ix]))
            inp, target = [torch.stack(v).to(device).float() for v in zip(*batch)]
            tensors.extend([net(inp).double(), target.double()])
        loss, metrics = episode(
            *tensors,
            step % 3,
            arm,
            torch.Generator().manual_seed(seed + 123456789),
            lam=cfg.lam,
            beta=getattr(cfg, "beta", 0.1),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 10 == 0 or step == cfg.steps - 1:
            log(
                out / "practice.jsonl",
                dict(
                    step=step + 1,
                    loss=loss.item(),
                    **{k: v.item() for k, v in metrics.items()},
                ),
            )
        if (
            (step + 1) % 100 == 0
            or step + 1 == cfg.steps
            or time.monotonic() - last > 1800
        ):
            save(dict(step=step + 1, net=net.state_dict(), opt=opt.state_dict()), state)
            print(arm, step + 1, loss.item(), flush=True)
            last = time.monotonic()


@torch.no_grad()
def downstream(root, out, net, cfg, device):
    ledger = Ledger()

    def chunks(k, size):
        a = load(root / f"{k}.pt")
        for h, y in zip(a["h"].split(size), a["y"].split(size)):
            yield net(h.to(device).float()).double(), y.to(device).double()

    def record(k):
        s = t = 0
        for x, y in chunks(k, 4096):
            ds, dt = stats(x, y)
            s, t = s + ds, t + dt
        return s, t

    audits = []
    for i, (active, seen) in enumerate(STREAM):
        for k in list(ledger.records):
            if k not in active:
                ledger.remove(k)
        for k in active:
            if k not in ledger.records:
                ledger.add(k, record(k))
        w = solve(ledger.s, ledger.t, cfg.lam)
        # Reproject original active rows, independently accumulate the reference.
        s = t = 0
        for k in active:
            for x, y in chunks(k, 4096):
                s = s + x.T @ x
                t = t + x.T @ y
        ref = torch.linalg.solve(
            s + cfg.lam * torch.eye(len(s), device=device, dtype=s.dtype), t
        )
        rel = ((w - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        probes = {}
        for k in seen:
            x, y = next(chunks(k, 512))
            probes[k] = dict(
                drift=mse(x @ w, x @ ref).item(), fit_error=mse(x @ w, y).item()
            )
        if (
            not torch.isfinite(w).all()
            or not rel < 1e-10
            or not all(p["drift"] < 1e-12 for p in probes.values())
        ):
            raise ArithmeticError((i, rel, probes))
        audits.append(
            dict(
                condition=torch.linalg.cond(
                    s + cfg.lam * torch.eye(len(s), device=device, dtype=s.dtype)
                ).item(),
                index=i,
                active=active,
                relative_error=rel,
                probes=probes,
            )
        )
        save(dict(w=w.cpu(), active=active, seen=seen), out / f"head{i}.pt")
    save(ledger.records, out / "active_records.pt")
    (out / "audit.json").write_text(json.dumps(audits, indent=2, allow_nan=False))


def fit(cfg, arm):
    root = cfg.root
    meta = load(root / "manifest.pt")
    out = root / arm
    out.mkdir(exist_ok=True)
    args = {**vars(cfg), "arm": arm, "root": str(root), "manifest": meta}
    stamp = json.dumps(args, sort_keys=True, indent=2)
    contract = out / "config.json"
    if contract.exists() and contract.read_text() != stamp:
        raise ValueError("Configuration changed. Use a new run directory.")
    contract.write_text(stamp)
    if (out / "DONE").exists():
        print("Already complete", out)
        return
    device = cfg.device
    torch.manual_seed(cfg.seed)
    net = build(meta, cfg.p).to(device)
    if meta.get("fusion_arm") == "H3":
        net.base.load_state_dict(load(root / "initial.pt"))
        sample = load(root / "F.pt")["h"][:16].float().to(device)
        with torch.no_grad():
            expected = net.base(sample[..., -meta["widths"][-1] :])
            torch.testing.assert_close(net(sample), expected, atol=0, rtol=0)
        print("H3 zero-gate parity passed")
    if meta.get("fixed_h0"):
        net.load_state_dict(load(root / "initial.pt"))
    elif arm != "E0" and meta.get("projector") not in ("P5", "raw", "random"):
        practice(root, out, arm, net, cfg, device)
    net.eval().requires_grad_(False)
    save(net.state_dict(), out / "projection.pt")
    downstream(root, out, net, cfg, device)
    (out / "DONE").touch()
    print("Audits passed", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["toy", *STUDY])
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p", type=int, default=256)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--device", default="cuda")
    p.add_argument("--study", action="store_true", help="Run all variants in toy mode")
    a = p.parse_args()
    if a.study and a.mode != "toy":
        p.error("--study is a toy-mode option")
    if min(a.steps, a.rows, a.p, a.lam, a.lr) <= 0:
        p.error("Positive hyperparameters required")
    if a.mode == "toy":
        a.root.mkdir(parents=True, exist_ok=False)
        a.device = "cpu"
        torch.set_num_threads(1)
        toy(a.root)
        for arm in STUDY if a.study else ARMS:
            fit(a, arm)
            if a.study:
                from joint.transfer import analyze

                analyze(a.root, arm, a.device)
    else:
        if load(a.root / "manifest.pt")["seed"] != a.seed:
            raise ValueError("Wrong cache seed")
        fit(a, a.mode)
