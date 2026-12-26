# Run SparseDrive small stage 2

[Prepare the public checkpoint, calibration views and frame inputs](IMAGE.md).
Use a [configured Hexagon environment](../../../docs/hexagon_backend.md)
with `HEXAGON_DSP_ARCH=v73` for the SA8650P or `v79` for the SM8750.
Keep `SD_DATA` from preparation and run from the repository root.

```bash
export PYTHONPATH="$PWD/examples/hexagon:${PYTHONPATH:-}"
python - <<'PY'
import os
from pathlib import Path

from sparsedrive.device import open_runner
from sparsedrive.frames import load_frame

root = Path(os.environ["SD_DATA"])
with open_runner(root / "prepared.pth", root / "encoder") as runner:
    for i in range(81):
        frame = load_frame(root / "frames" / f"{i:03}.npz")
        result = runner.run(frame)
        print(i, result.outputs["final_planning"], result.milliseconds)
PY
```

The input is six normalized RGB views in FP32 `img` (1, 6, 3, 256, 704),
FP32 `projection_mat` (1, 6, 4, 4), a timestamp in seconds,
`gt_ego_fut_cmd` (1, 3) in right, left, straight order and one
`img_metas` record containing `T_global` and `T_global_inv` (4, 4).
Keep timestamps and transforms in FP64 until computing the differences.
`load_frame` also supplies the image dimensions for the upstream model.

Keep one runner for the whole stream, including the gap between the
two mini validation scenes. Call `runner.reset()` to start a new stream.
The signed 32-bit ID counter can use 900 IDs per frame, so reset before
exceeding 2,386,092 frames even if all intervals are invalid.
For identical motion logits the decoder takes the first maximum, while
PyTorch `topk` may break the tie differently and change the selected plan.

## Execution

The encoder uses fitted INT8 weights, byte RGB and a byte pyramid.
The heads use FP16 matrix products, FP32 geometry and persistent state.
Each perception head refines its predictions six times.
The Session requests performance mode and TURBO_L3 core and bus targets.
The phone also requests DDR performance and 100 µs FastRPC PM QoS.
The board keeps the driver default for PM QoS.

| Target | Workers | Batch schedule |
|---|---|---|
| SA8650P, v73 | 4 on each of domains 3 and 4 | Image, three pairs of parallel detection and map rounds, join, motion and planning, publish, decode |
| SM8750, v79 | 6 on domain 3 | Image with detection 1–2, detection 3–6, map 1–3, map 4–6 with motion, planning and decode |

On the board the first cDSP predicts motion for object rows 0 through
447. The second handles rows 448 through 899 and the ego vehicle.
Both match tracks against the entire previous frame. The state swap
happens after decoding and optional checks. A failed comparison leaves
the previous generation available for retry. Each batch item has a
40 ms guard. It cannot interrupt an active DSP call. If the Session
closes on timeout, open a new runner and replay from the stream start.
Check the grouping again for a different camera overlap or system load.

`result.milliseconds["device"]` measures the batch on the target.
`runner.backend.times` breaks it down by item. The total includes
host packing, metadata, transfers, unpacking and the state swap.
It excludes input preprocessing, setup and optional checks.

### Measured configuration

At application revision `e7271f5e` (integrated in `b775db3e`), a native
ARM client measured the following times from normalized FP32 images
and metadata in memory through decoded outputs and feedback. This
includes ARM packing and transfers and excludes JPEG preprocessing,
setup, file I/O and the PC connection. The Python loop above also
incurs PC transport. We used TileLang 0.1.16, Hexagon SDK 6.6.0.0,
Tools 19.0.07 and the power requests above. Each of four launches
started cold and ran frames 000–015. The table pools 12 frames after
four warm-ups per launch.

| Device | Median wall time, ms | p10–p90, ms |
|---|---:|---:|
| Dual SA8650P | 77.19 | 76.44–78.15 |
| SM8750 | 77.87 | 76.49–79.36 |

In a separate two-camera overlap test the longest item was 25.38 ms
on the board and 31.33 ms on the phone, rounded up. These peaks
include two warm-ups and seven repeats for each of nine training
cases. Two mini validation scenes cannot establish deployment accuracy.

## Checks

The host tests need no dataset. To check the pixel path on hardware,
provide a trusted decoded archive for that target. It contains an ordered
`tokens` array and 17 arrays per frame named `000.boxes_3d`, etc.
The test compares every field of every supplied frame byte for byte.
The same command checks intermediate activations against host convolutions.

```bash
export TL_HEXAGON_DEVICE_TEST=1
export TL_SD_FRAMES="$SD_DATA/frames" TL_SD_PREPARED="$SD_DATA/prepared.pth"
export TL_SD_WEIGHTS="$SD_DATA/encoder" TL_SD_STEM_OUTPUTS="$DECODED_ARCHIVE"
python -m pytest -q -rs testing/python/hexagon/test_tilelang_hexagon_sparsedrive_*.py
```

Set `TL_SD_DUAL=1` on the board for the two-domain DMA check.
The optional upstream comparisons require additional captures from an
initialized FP32 model. Set `TL_SD_GOLDEN` to the directory containing
`000.npz` through `003.npz` with the upstream pyramid, intermediate
predictions, retained state and decoded arrays. These are distinct
from the input frames. Use `compare_golden` only with `FloatHeads`
and its upstream stage and state names. The device runner returns
resident descriptors for intermediate results.

For the sampler test also set `TL_SD_HEAD_INPUTS` to the frame 003
capture directory. Restore the incoming state, then capture the first
deformable aggregation of each upstream head. For detection use N = 900
and P = 13. For map use N = 100 and P = 300. Save the following FP32
NumPy arrays without the batch dimension. Replace N with its numeric
value in each filename.

| File | Shape | Contents |
|---|---|---|
| `xN.npy` | (N, P, 3) | 3D points before camera projection |
| `wN.npy` | (N, P, 6, 4, 8) | Softmax probabilities by point, camera, level and group |
| `yaggN.npy` | (N, 256) | Aggregation before output projection with pyramid features rounded to FP16 |
