"""Time and check the first detection and map sampling layers and attention.

Inputs are unpadded FP16 head-major Q/K/V, expected FP32 attention outputs,
3D points, probabilities and expected FP32 feature sums on the FP16 pyramid.
The reference capture is separate from the Hexagon environment.
"""

import argparse
from pathlib import Path
import json

import numpy as np
from tilelang.hexagon.runtime.sequence import Run
from tilelang.hexagon.runtime.session import Session

from . import heads


def fixtures(golden, folder):
    def read(name):
        return np.load(folder / f"{name}.npy", allow_pickle=False)

    def pad(a):
        return np.pad(a, ((0, 0), (0, -a.shape[1] % 64), (0, 0))).reshape(-1, 64)

    with np.load(golden, allow_pickle=False) as g:
        arena = g["packed.0"][0].astype("e")
        matrix = g["input.projection_mat"][0]
        scores = g["after.det.temp_confidence"][0]
        x = g["det.instance_feature"][0]
    w = np.stack([np.linspace(0.5, 1.8, 256), np.linspace(-0.2, 0.23, 256)]).astype("f")
    z = x - x.mean(axis=1, keepdims=True)
    y = z / np.sqrt((z * z).mean(axis=1, keepdims=True) + 1e-5) * w[0] + w[1]
    cases = [
        ("top", [scores], np.argsort(-scores, kind="stable")[:600].astype("i"), 0, 1),
        ("norm", [np.pad(x, ((0, 28), (0, 0))), w], np.pad(y, ((0, 28), (0, 0))), 0, 1),
    ]
    for n in [900, 600]:
        bias = np.pad(np.zeros(n, "f"), (0, -n % 64), constant_values=-1e30)
        cases.append((f"attention{n}", [pad(read(k + str(n))) for k in "qkv"] + [bias], pad(read(f"y{n}")), 120, 120))
    for n, stripe in [(900, 300), (100, 16)]:
        cases.append((f"sampling{n}", [arena, read(f"x{n}"), read(f"w{n}"), matrix], read(f"yagg{n}"), n, stripe))
    return cases


def checks(name, actual, ref):
    if name == "norm":
        actual, ref = actual[:900], ref[:900]
    if name.startswith("attention"):
        actual, ref = [x.reshape(8, 960, 64)[:, :900] for x in (actual, ref)]
    if name == "top":
        np.testing.assert_array_equal(actual, ref)
        return {}
    rel = float(np.linalg.norm(actual - ref) / np.linalg.norm(ref))
    cosine = float(np.vdot(actual, ref) / (np.linalg.norm(actual) * np.linalg.norm(ref)))
    maximum = float(np.abs(actual - ref).max())
    if name.startswith("attention"):
        if not (rel <= 0.05 and cosine >= 0.999):
            raise AssertionError((name, rel, cosine))
    elif not (rel <= 1e-4 and maximum <= 1e-4 * (1 + np.abs(ref).max())):
        raise AssertionError((name, rel, maximum))
    return dict(relative_l2=rel, cosine=cosine, max_abs=maximum)


def measure(golden, folder, warm=5, reps=30):
    cases = fixtures(golden, folder)
    kernels = [(heads.top_indices(), [1]), (heads.layer_norm(), [2])]
    kernels.extend((heads.attention(keys=n), [4]) for n in (900, 600))
    kernels.extend((heads.sampling(n, patches=use_dma), [4]) for n in (900, 100) for use_dma in (False, True))
    results = {}
    with Session(kernels) as session:
        print("Worker capacity", session.worker_capacity, flush=True)
        functions = iter(session.kernels)
        for key, arrays, ref, count, stripe in cases:
            names = [key + ".direct", key + ".dma"] if key.startswith("sampling") else [key]
            args = [session.buffer(x.nbytes) for x in arrays]
            for a, x in zip(args, arrays):
                a.write(np.ascontiguousarray(x))
            output = {name: session.buffer(ref.nbytes) for name in names}
            calls = {}

            def submit(name, step, first_only=False, calls=calls, count=count):
                fn, params = calls[name]
                ops = [Run(fn, (*params, i, min(step, count - i))) for i in range(0, count, step)] if count else [Run(fn, params)]
                response = session.run_sequence(ops[:1] if first_only else ops)
                ms = [a.arm_call_ns * 1e-6 for a in response.runs]
                if not ms or max(ms) >= 40:
                    raise RuntimeError(f"Split {name} further: {ms}")
                return ms

            for name in names:
                calls[name] = next(functions), (*args, output[name])
                step = min(4, stripe)
                cold = []
                while True:
                    cold.extend(submit(name, step, True))
                    if step == stripe:
                        break
                    if cold[-1] > 12:
                        raise RuntimeError(f"Reduce stripe for {name} at {step}")
                    step = min(stripe, step * 2)
                results[name] = dict(cold=cold, warm=[], samples=[], stripe=stripe)
            for rep in range(warm + reps):
                for name in names[:: 1 if rep % 2 == 0 else -1]:
                    results[name]["warm" if rep < warm else "samples"].append(submit(name, stripe))
            for name, buf in output.items():
                values = np.frombuffer(buf.read(), ref.dtype).reshape(ref.shape)
                results[name].update(checks(name, values, ref))
                print(json.dumps(dict(name=name, **results[name])), flush=True)
                buf.free()
            for buf in args:
                buf.free()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    measure(args.golden, args.folder)
