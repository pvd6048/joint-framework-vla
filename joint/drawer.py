"""Read-only replay of the two Task A policies. Writes only a new job directory."""

import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import numpy as np


def movie(path, clips):
    import av
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    length = max(len(images) for _, images in clips)
    width = 352 * len(clips)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("h264", rate=20)
        stream.width = width
        stream.height = 752
        stream.pix_fmt = "yuv420p"
        for t in range(length):
            canvas = Image.new("RGB", (width, 752), "#101b29")
            pen = ImageDraw.Draw(canvas)
            for j, (label, images) in enumerate(clips):
                x = 352 * j + 8
                index = min(t, len(images) - 1)
                pen.text((x, 8), label, fill="#caf8ed", font=font)
                for v, title in enumerate(["Scene", "Wrist"]):
                    y = 38 + 342 * v
                    tile = Image.fromarray(
                        np.ascontiguousarray(images[index, v])
                    ).resize((336, 336))
                    canvas.paste(tile, (x, y))
                    pen.rectangle((x, y, x + 64, y + 22), fill="#101b29")
                    pen.text((x + 4, y), title, fill="white", font=font)
                status = "ended" if t >= len(images) else "frame"
                pen.text(
                    (x, 722),
                    f"{status} {index} / {len(images) - 1}",
                    font=font,
                    fill="#ffffff",
                )
            container.mux(
                stream.encode(
                    av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
                )
            )
        container.mux(stream.encode())
    with av.open(str(path)) as f:
        if sum(1 for _ in f.decode(video=0)) != length:
            raise ValueError("Video verification failed")


def expert_clip(processor_config, idx):
    from vlu.data import load_demos

    episode = load_demos(processor_config, ("A",))["A"].episodes[idx]
    return np.stack(
        [np.stack(episode["video." + k].tolist()) for k in ("image", "wrist_image")],
        axis=1,
    )


def main(runs, out):
    import torch
    import zmq
    from joint.groot import Correction, base, signature
    from joint.mathops import encoder
    from joint.render import select_renderer
    from joint.run import load
    from vlu.eval.serve import Gr00tSimPolicyWrapper, NodePolicy, PolicyServer

    cal = runs / "calibration04/s0-cal/E5"
    acq = runs / "acquisition01"
    plan = json.loads((acq / "plan.json").read_text())
    cfg = json.loads((cal / "config.json").read_text())
    meta = cfg["manifest"]
    if (
        cfg != plan["cfg"]
        or any(meta[k] != v for k, v in signature().items())
        or hashlib.sha256((cal / "projection.pt").read_bytes()).hexdigest()
        != plan["projection"]
    ):
        raise ValueError("Acquisition inputs changed")
    idx = json.loads((acq / "A.json").read_text())["test"][0]
    noise = cfg["seed"] * 10000 + 6500
    env = select_renderer()
    model, processor, mcfg = base(cfg["seed"])
    if (len(mcfg["action"].delta_indices), model.action_head.action_horizon) != (
        meta["horizon"],
        meta["model_horizon"],
    ):
        raise ValueError("Horizon mismatch")
    net = encoder(meta["width"], cfg["p"])
    net.load_state_dict(load(cal / "projection.pt"))
    w = load(acq / "curve.pt")["n20-A"].float().cuda()
    correction = Correction(
        net.eval().cuda(), meta["horizon"], w, meta["model_horizon"]
    )
    policy = Gr00tSimPolicyWrapper(NodePolicy(model, processor))
    token = secrets.token_hex(16)
    server = PolicyServer(policy=policy, host="127.0.0.1", port=0, api_token=token)

    def select(index, noise):
        torch.manual_seed(noise)
        return {}

    server.register_endpoint("select", select)
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).split(":")[-1]
    env.update(JOINT_TOKEN=token)
    threading.Thread(target=server.run, daemon=True).start()
    clips = []
    summary = dict(
        noise=noise,
        reset=0,
        task="A",
        expert_demo=idx,
        expert_matched_reset=False,
        acquisition_revision=plan["revision"],
    )
    for label, title in [("frozen", "Frozen GR00T"), ("n20", "E5 / 20 demos per task")]:
        handle = None
        if label == "n20":
            handle = model.action_head.action_decoder.register_forward_hook(correction)
        try:
            subprocess.run(
                [
                    env["SIM_PY"],
                    "-u",
                    "-m",
                    "joint.drawer_sim",
                    str(out),
                    port,
                    label,
                    str(noise),
                ],
                env=env,
                check=True,
            )
        finally:
            if handle is not None:
                handle.remove()
        frames = np.load(out / (label + ".npy"), mmap_mode="r")
        clips.append((title, frames))
        summary[label] = json.loads((out / (label + ".json")).read_text())["result"]
        movie(out / (label + ".mp4"), clips[-1:])
    if not correction.calls:
        raise RuntimeError("Correction never applied")
    summary["correction_calls"] = correction.calls
    summary["initial_pixels_identical"] = bool(
        np.array_equal(clips[0][1][0], clips[1][1][0])
    )
    summary["initial_state_identical"] = (
        json.loads((out / "frozen.json").read_text())["trace"][0]
        == json.loads((out / "n20.json").read_text())["trace"][0]
    )
    print("RESET CHECK", summary, flush=True)
    movie(out / "policies.mp4", clips)
    clips.append((f"Expert demo {idx} / separate scene", expert_clip(mcfg, idx)))
    movie(out / "comparison.mp4", clips)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for _, arr in clips[:2]:
        Path(arr.filename).unlink()
    print("REPLAY COMPLETE", out, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
