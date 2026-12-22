"""Hooks for the pinned N1.6 decoder. Model imports are lazy for CPU tests."""

import argparse
import os
import time
from pathlib import Path

import torch

from joint.mathops import AUX
from joint.run import load, save


def base(seed, weights=None):
    from vlu.model import build_processor, gr00t_config, load_model, modality_configs

    torch.manual_seed(seed)
    config = gr00t_config()
    model = (
        load_model(config, weights)
        .eval()
        .requires_grad_(False)
        .to(dtype=torch.bfloat16)
    )
    if os.getenv("JOINT_ADAPTER"):
        from joint.auxiliary import install

        install(model, os.environ["JOINT_ADAPTER"], original_signature())
    model.action_head.state_dropout_prob = 0.0
    valid = len(modality_configs(config)["action"].delta_indices)
    total = model.action_head.action_horizon
    processor = build_processor(config)
    print(
        f"Action horizons: LIBERO={valid}, loaded processor={processor.max_action_horizon}, GR00T={total}",
        flush=True,
    )
    action_slice(total, total, valid)
    # The pinned from_pretrained ignores max_action_horizon overrides.
    # Match the decoder length and right-pad only in memory.
    processor.max_action_horizon = total
    processor.eval()
    return model, processor, modality_configs(config)


def action_slice(tokens, total, valid):
    """Decoder sequence = context | real actions | right padding."""
    if not 0 < valid <= total <= tokens:
        raise ValueError(
            f"Invalid horizons: valid={valid}, total={total}, tokens={tokens}"
        )
    start = tokens - total
    return slice(start, start + valid)


def capture(model, inputs, horizon, dims=7, fusion=None):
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
            total = getattr(model.action_head, "action_horizon", mask.shape[1])
            real = action_slice(pred.size(1), total, horizon)
            expected = torch.zeros_like(mask)
            expected[:, :horizon, :dims] = True
            if (
                mask.shape[1] != total
                or mask.shape[2] < dims
                or h.shape[:2] != pred.shape[:2]
                or not torch.equal(mask, expected)
                or not torch.isfinite(pred).all()
            ):
                raise ValueError(
                    f"Invalid LIBERO mask or decoder output: mask={mask.shape}, valid={horizon}, total={total}, dims={dims}"
                )
            loss = result["action_loss"]
            y = -0.5 * torch.autograd.grad(loss.sum(), pred)[0][:, real, :dims]
            torch.testing.assert_close(
                y.square(), loss[:, :horizon, :dims].float(), atol=1e-5, rtol=1e-4
            )
            features = fusion.take(h, real) if fusion else h[:, real]
            return features.cpu(), y.detach().cpu()
    finally:
        handle.remove()


class Correction:
    def __init__(self, net, horizon, w, total=None, fusion=None):
        self.fusion = fusion
        self.total = horizon if total is None else total
        self.net, self.horizon, self.w = net, horizon, w
        self.calls = 0

    @torch.no_grad()
    def __call__(self, module, args, out):
        self.calls += 1
        real = action_slice(out.size(1), self.total, self.horizon)
        h = self.fusion.take(args[0], real) if self.fusion else args[0][:, real]
        delta = self.net(h.float()) @ self.w
        updated = out.clone()
        updated[:, real, : delta.size(-1)] += delta.to(out.dtype)
        return updated


@torch.no_grad()
def parity(model, inputs, horizon, dims, blocks=None):
    """Same flow noise, same final chunk, with and without a zero residual."""

    def action():
        torch.manual_seed(9123)
        return model.get_action(dict(inputs))["action_pred"].float()

    from joint.fusion import Fusion

    original = action()
    fusion = Fusion(model, blocks) if blocks else None
    hook = Correction(
        torch.nn.Identity(), horizon, None, model.action_head.action_horizon, fusion
    )

    def zero(module, args, out):
        width = args[0].size(-1) + (
            sum(x.size(-1) for x in fusion.values.values()) if fusion else 0
        )
        hook.w = out.new_zeros((width, dims), dtype=torch.float32)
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
        if fusion:
            fusion.close()


def original_signature():
    from vlu.config import BASE_MODEL, GOAL_DATASET

    from joint.metadata import dataset_fingerprints

    return dict(
        action_layout="valid-prefix-v1",
        base=str(BASE_MODEL),
        revision=os.getenv("GR00T_COMMIT", ""),
        data=dataset_fingerprints(GOAL_DATASET),
    )


def signature():
    result = original_signature()
    if os.getenv("JOINT_ADAPTER"):
        from joint.auxiliary import digest

        result["adapter_sha256"] = digest(os.environ["JOINT_ADAPTER"])
    return result


def separate(data, train, test):
    if set(train) & set(test) or set(data["demo"].tolist()) != set(train + test):
        raise ValueError("Invalid train/test IDs")

    def subset(ids):
        return {
            key: value[
                torch.isin(
                    data["frames"][:, 0] if key == "frames" else data["demo"],
                    torch.tensor(ids),
                )
            ]
            for key, value in data.items()
        }

    return subset(train), subset(test)


def matches(meta):
    current = signature()
    return all(meta.get(k) == v for k, v in current.items()) and meta.get(
        "adapter_sha256"
    ) == current.get("adapter_sha256")


def checkpoint_digest(path):
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache(root, seed, batch, limit, selection=None, *, weights=None):
    from vlu.data import load_demos, make_sample
    from vlu.tasks import GOAL_TASK_NAMES, TASKS

    TASKS.update(dict(zip(AUX, GOAL_TASK_NAMES[5:])))
    root.mkdir(parents=True, exist_ok=True)
    contract = dict(seed=seed, batch=batch, limit=limit, **signature())
    if selection is not None:
        contract["selection"] = selection
    if weights is not None:
        if os.getenv("JOINT_ADAPTER"):
            raise ValueError("Unexpected auxiliary adapter on fine-tuned model")
        contract["ft_sha256"] = checkpoint_digest(weights)
    path = root / "inputs.pt"
    if path.exists() and load(path) != contract:
        raise ValueError("Run settings changed, use a fresh directory")
    save(contract, path)
    model, processor, mcfg = base(seed) if weights is None else base(seed, weights)
    horizon = len(mcfg["action"].delta_indices)
    total = model.action_head.action_horizon
    blocks = (selection or {}).get("blocks")
    from joint.fusion import Fusion

    fusion = None
    for n, k in enumerate(AUX + "ABCDE"):
        file = root / f"{k}.pt"
        if file.exists():
            continue
        start = time.monotonic()
        demos = load_demos(mcfg, (k,))[k]
        picks = demos.index
        if selection is not None:
            from joint.auxiliary import divide, select, practice_ids

            if k in AUX:
                ids = (
                    practice_ids(picks, selection["splits"][k])
                    if "splits" in selection
                    else divide(picks)[1]
                )
                picks = select(picks, ids, selection["practice_frames"], ord(k))
                if len({j for j, _ in picks}) < 2:
                    raise ValueError("Insufficient practice coverage")
            else:
                ids = selection[k]
                picks = [r for r in picks if r[0] in ids]
                if set(ids) != {j for j, _ in picks}:
                    raise ValueError("Missing demo")
        elif limit:
            picks = [
                picks[i]
                for i in torch.linspace(0, len(picks) - 1, limit)
                .long()
                .unique()
                .tolist()
            ]
        if (
            selection is None
            and not limit
            and len(set(i for i, _ in picks)) != len(demos.episodes)
        ):
            raise ValueError("An episode has no valid chunk")
        if selection is not None and k not in AUX:
            picks += [r for r in demos.index if r[0] in selection["test"][k]]
        hs, ys, ids = [], [], []
        for i in range(0, len(picks), batch):
            rows = picks[i : i + batch]
            torch.manual_seed(seed * 10000000 + n * 100000 + i)
            samples = [make_sample(processor, mcfg, demos, *row) for row in rows]
            inputs = dict(processor.collator(samples)["inputs"])
            if i == 0 and (n == 0 or (blocks and fusion is None)):
                parity(model, inputs, horizon, 7, blocks)
                if blocks:
                    fusion = Fusion(model, blocks)
                torch.manual_seed(seed * 10000000 + n * 100000 + i)
            h, y = capture(model, inputs, horizon, fusion=fusion)
            hs.append(h.flatten(0, 1))
            ys.append(y.flatten(0, 1))
            ids.extend(j for j, _ in rows for _ in range(horizon))
        data = dict(
            h=torch.cat(hs),
            y=torch.cat(ys),
            demo=torch.tensor(ids),
            frames=torch.tensor(picks),
        )
        del hs, ys
        if selection is not None and k not in AUX:
            train, test = separate(data, selection[k], selection["test"][k])
            save(test, root / f"held-{k}.pt")
            save(train, file)
            del train, test
        else:
            save(data, file)
        del data
        print(k, len(picks), "frames", time.monotonic() - start, "seconds", flush=True)
        del demos
    if fusion:
        fusion.close()
    sample = load(root / "A.pt")
    save(
        dict(
            **contract,
            width=sample["h"].shape[-1],
            dims=7,
            horizon=horizon,
            model_horizon=total,
        ),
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
