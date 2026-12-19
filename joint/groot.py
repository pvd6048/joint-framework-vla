"""Hooks for the pinned N1.6 decoder. Model imports are lazy for CPU tests."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import torch

from joint.mathops import AUX
from joint.run import load, save


def base(seed):
    from vlu.model import build_processor, gr00t_config, load_model, modality_configs

    torch.manual_seed(seed)
    config = gr00t_config()
    model = (
        load_model(config, None).eval().requires_grad_(False).to(dtype=torch.bfloat16)
    )
    model.action_head.state_dropout_prob = 0.0
    processor = build_processor(config)
    processor.eval()
    return model, processor, modality_configs(config)


def capture(model, inputs, horizon, dims=7):
    # Pinned GR00T returns masked elementwise squared errors. Make the decoder
    # output a fresh fp32 leaf to recover the signed residual, no backbone graph.
    seen = []

    def record(module, args, out):
        leaf = out.detach().float().requires_grad_(True)
        seen.append((args[0].detach(), leaf))
        return leaf

    handle = model.action_head.action_decoder.register_forward_hook(record)
    try:
        with (
            torch.enable_grad(),
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
            ),
        ):
            result = model(inputs)
            ((h, pred),) = seen
            mask = result["action_mask"].bool()
            if (
                mask.shape[1] != horizon
                or not mask[:, :, :dims].all()
                or mask[:, :, dims:].any()
                or not torch.isfinite(pred).all()
            ):
                raise ValueError("Expected contiguous valid LIBERO action coordinates")
            loss = result["action_loss"]
            y = -0.5 * torch.autograd.grad(loss.sum(), pred)[0][:, -horizon:, :dims]
            torch.testing.assert_close(
                y.square(), loss[:, :, :dims].float(), atol=1e-5, rtol=1e-4
            )
            return h[:, -horizon:].cpu(), y.detach().cpu()
    finally:
        handle.remove()


class Correction:
    def __init__(self, net, horizon, w):
        self.net, self.horizon, self.w = net, horizon, w
        self.calls = 0

    @torch.no_grad()
    def __call__(self, module, args, out):
        self.calls += 1
        h = args[0][:, -self.horizon :]
        delta = self.net(h.float()) @ self.w
        updated = out.clone()
        updated[:, -self.horizon :, : delta.size(-1)] += delta.to(out.dtype)
        return updated


@torch.no_grad()
def parity(model, inputs, horizon, dims):
    """Same flow noise, same final chunk, with and without a zero residual."""

    def action():
        torch.manual_seed(9123)
        return model.get_action(dict(inputs))["action_pred"].float()

    original = action()
    hook = Correction(torch.nn.Identity(), horizon, None)

    def zero(module, args, out):
        hook.w = out.new_zeros((args[0].size(-1), dims), dtype=torch.float32)
        return hook(module, args, out)

    handle = model.action_head.action_decoder.register_forward_hook(zero)
    try:
        updated = action()
        torch.testing.assert_close(updated, original, rtol=0, atol=0)
        if hook.calls != model.action_head.num_inference_timesteps:
            raise RuntimeError("Unexpected decoder call count")
        print("Zero correction parity passed", hook.calls, "steps", flush=True)
    finally:
        handle.remove()


def signature():
    from vlu.config import BASE_MODEL, GOAL_DATASET

    files = [GOAL_DATASET / "READY"] + [
        GOAL_DATASET / "meta" / s
        for s in (
            "stats.json",
            "relative_stats.json",
            "episodes.jsonl",
            "modality.json",
        )
    ]
    return dict(
        base=str(BASE_MODEL),
        revision=os.getenv("GR00T_COMMIT", ""),
        data={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )


def cache(root, seed, batch, limit):
    from vlu.data import load_demos, make_sample
    from vlu.tasks import GOAL_TASK_NAMES, TASKS

    TASKS.update(dict(zip(AUX, GOAL_TASK_NAMES[5:])))
    root.mkdir(parents=True, exist_ok=True)
    contract = dict(seed=seed, batch=batch, limit=limit, **signature())
    path = root / "inputs.pt"
    if path.exists() and load(path) != contract:
        raise ValueError("Run settings changed, use a fresh directory")
    save(contract, path)
    model, processor, mcfg = base(seed)
    horizon = len(mcfg["action"].delta_indices)
    if horizon != model.action_head.action_horizon:
        raise ValueError("Horizon mismatch")
    for n, k in enumerate(AUX + "ABCDE"):
        file = root / f"{k}.pt"
        if file.exists():
            continue
        start = time.monotonic()
        demos = load_demos(mcfg, (k,))[k]
        picks = demos.index
        if limit:
            picks = [
                picks[i]
                for i in torch.linspace(0, len(picks) - 1, limit)
                .long()
                .unique()
                .tolist()
            ]
        if not limit and len(set(i for i, _ in picks)) != len(demos.episodes):
            raise ValueError("An episode has no valid chunk")
        hs, ys, ids = [], [], []
        for i in range(0, len(picks), batch):
            rows = picks[i : i + batch]
            torch.manual_seed(seed * 10000000 + n * 100000 + i)
            samples = [make_sample(processor, mcfg, demos, *row) for row in rows]
            inputs = dict(processor.collator(samples)["inputs"])
            if n == 0 and i == 0:
                parity(model, inputs, horizon, 7)
                torch.manual_seed(seed * 10000000)
            h, y = capture(model, inputs, horizon)
            hs.append(h.flatten(0, 1))
            ys.append(y.flatten(0, 1))
            ids.extend(j for j, _ in rows for _ in range(horizon))
        save(
            dict(
                h=torch.cat(hs),
                y=torch.cat(ys),
                demo=torch.tensor(ids),
                frames=torch.tensor(picks),
            ),
            file,
        )
        print(k, len(picks), "frames", time.monotonic() - start, "seconds", flush=True)
        del demos, hs, ys
    sample = load(root / "A.pt")
    save(
        dict(**contract, width=sample["h"].shape[-1], dims=7, horizon=horizon),
        root / "manifest.pt",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Request a GPU through Slurm")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    cache(**vars(a))
