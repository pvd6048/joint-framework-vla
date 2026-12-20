"""Select a working simulator renderer before loading GR00T."""

import os
import subprocess


def candidates(parent):
    env = dict(
        parent, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl"
    )
    if env.get("VLU_RENDER", "mesa") != "mesa":
        yield (
            "configured EGL",
            dict(env, MUJOCO_EGL_DEVICE_ID=env.get("MUJOCO_EGL_DEVICE_ID", "0")),
        )
        return
    # Render on CPU. Never change device visibility for the policy process.
    env.update(LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="2")
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    yield "OSMesa", dict(env, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    # Mesa may enumerate DRM devices before its software device. Try explicit
    # Mesa indices on the eight-card IITG node, including software EGL.
    if "50_mesa.json" in env.get("__EGL_VENDOR_LIBRARY_FILENAMES", ""):
        for index in range(9):
            yield (
                f"Mesa EGL {index}",
                dict(env, MUJOCO_EGL_DEVICE_ID=str(index), EGL_PLATFORM="surfaceless"),
            )
    else:
        yield (
            "software EGL 0",
            dict(env, MUJOCO_EGL_DEVICE_ID="0", EGL_PLATFORM="surfaceless"),
        )


def select_renderer():
    errors = []
    for label, env in candidates(os.environ):
        print("Testing LIBERO renderer", label, flush=True)
        try:
            proc = subprocess.run(
                [env["SIM_PY"], "-u", "-m", "joint.render"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
            )
        except subprocess.TimeoutExpired:
            errors.append(f"{label} timed out")
            continue
        if proc.returncode == 0 and "LIBERO frame OK" in proc.stdout:
            print("Renderer passed:", label, flush=True)
            return env
        errors.append(f"{label} exited {proc.returncode}\n{proc.stdout[-4000:]}")
    raise RuntimeError(
        "LIBERO rendering failed before policy load.\n" + "\n".join(errors)
    )


def probe():
    from vlu.eval.libero_client import LIBERO_NOOP, make_env

    env, states = make_env("A")
    try:
        env.reset()
        env._env.set_init_state(states[0])
        obs, _, _, _ = env._env.step(LIBERO_NOOP)
        image = obs["agentview_image"]
        if image.ndim != 3 or image.shape[-1] != 3 or not image.std() > 1:
            raise RuntimeError("Blank or invalid LIBERO frame")
        print("LIBERO frame OK", image.shape, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    probe()
