# SparseDrive heads

Use the prepared stage 2 checkpoint with its `tilelang_weights` dictionary.
Follow the [encoder setup](IMAGE.md) for the convolution weights and ranges.
Use `rgb8=False` with the FP16 stem calibration or `rgb8=True` with the
byte stem. The runner accepts the same normalized images in both cases.
Keep one Session and one runner alive for a stream, in frame order.
The example uses four workers per cDSP on the dual board.
For a single cDSP set `dual = False` and use four workers on v73 or six on v79.
On the SM8750 we also set `options["rpc_pm_qos"] = True` before opening the
Session to request 100 µs CPU wake-up latency. This is optional and leaves
the grouping unchanged. We kept the driver default on the board.

```python
import json
import os
from pathlib import Path

import numpy as np
import torch

from tilelang.hexagon.runtime.session import Session
from sparsedrive.device import Heads
from sparsedrive.image_conv import quant_range
from sparsedrive.image_packed import PackedEncoder, packed_kernels
from sparsedrive.runner import Runner

weights = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
ranges = json.loads(Path(os.environ["RANGES"]).read_text())
q = np.array([quant_range(*ranges[f"p{i}"]) for i in range(2, 6)], "f").T.copy()
dual, workers = True, 4
options = dict(processes=2, domains=[3, 4]) if dual else {}
precision = dict(direct=True, byte=True, rgb8=True)
image = packed_kernels(**precision, batch_c5=True)
heads = Heads(weights, workers, quantization=q)
with Session(image + heads.program.lower(), **options) as session:
    encoder = PackedEncoder(session, os.environ["WEIGHTS"], ranges, dual=dual, **precision)
    runner = Runner(heads.bind(session, index=len(image), encoder=encoder))
    for frame in frames:
        result = runner.run(frame)
        print(result.outputs["final_planning"], result.milliseconds)
```

Each frame supplies normalized FP32 RGB `img` shaped (1, 6, 3, 256, 704),
FP32 `projection_mat` shaped (1, 6, 4, 4), a timestamp in seconds,
a three-element route command `gt_ego_fut_cmd` and a one-element list
`img_metas` containing `T_global` and `T_global_inv` as 4 by 4 matrices.
Keep timestamps and transforms at source precision until computing the
time and pose differences. Call `runner.reset()` to start a new stream.

For saved features omit the encoder, bind with index zero and use
`runner.run(frame, pyramid=features)`. Supply a contiguous (89760, 256)
camera-major array, P2 through P5 in order within each camera. Use UINT8
with the exact encoder scales and zero points, or FP16 with `quantization=None`.
The checked CPU path uses `Runner(FloatHeads(model))` with an initialized
upstream model in inference mode.

The batched C5 encoder shares filters across three views. The runner
submits all camera stages together, then refines detections and map
lines six times each before motion, planning and decoding.

With one cDSP, six workers and `HEXAGON_DSP_ARCH=v79`, the batched
byte pyramid uses four calls, in order.

| Item in `heads.times` | Work |
|---|---|
| `image_det` | All camera stages and detection rounds 1–2 |
| `det` | Detection rounds 3–6 |
| `map` | Map rounds 1–3 |
| `map_joint_decoded` | Map rounds 4–6, joint prediction and decoding |

When supplying saved features, using an FP16 pyramid or running without
batched C5 on that target, each perception call covers three rounds.
Other single-cDSP configurations use pairs. In these cases the last
call combines joint prediction and decoding.

With two cDSPs, detection and map run independently for two rounds per call.
They publish their outputs before joint prediction. The first cDSP
handles object rows 0 through 447. The second handles rows 448 through
899 and the ego vehicle. Both match tracks against the entire previous
frame. Each updates only its own rows. The outputs sit between the two
resident generations of state, so one cache operation can publish the
outputs and the new state before decoding. The runner swaps generations
only after decoding and optional checks succeed.
Each batch item has a 40 ms budget. The guard cannot interrupt a running
DSP call. If an item reaches the limit, the runtime closes the Session.
Create a fresh Session, bind the encoder and heads again and replay the
stream from its start or a saved state. A failed comparison with a live
Session leaves the preceding generation available for retry.

`result.milliseconds["device"]` spans the batch on the device.
`heads.times` breaks this interval down by item in milliseconds.
`result.milliseconds["total"]` includes host packing, metadata, transfers,
unpacking and the state swap. It excludes input preprocessing, setup and
optional checks. Enable `intermediates=True` in `Heads` for all refinement
outputs during golden comparisons.

Detection computes projections, masked attention and the output merge
in one kernel. Detection, map and the 51-key motion attention use an
FP16 approximation of the exponential. They sum the mass in FP32.
The ten-key motion branch uses FP32 exponentials. The approximation
changes outputs, so compare complete sequences with their own feedback.

## Timing the refinements

With one cDSP we tested nine two-camera overlap cases on a training
frame with the FP16 stem and byte pyramid. This table gives peak item
times in ms rounded up across two warm-ups and seven repeats per case.
The cases include synthetic views and calibrated camera pairs.
Both devices used the SDK and power settings below. The phone also
requested DDR performance. These measurements timed the perception
rounds separately from the encoder and joint prediction.

| Device | Workers | Rounds per item | Detection | Map |
|---|---:|---:|---:|---:|
| SA8650P v73 | 4 | 2 | 22.74 | 25.28 |
| SM8750 v79 | 6 | 3 | 24.47 | 25.98 |

On the SM8750 we repeated these cases with PM QoS and the full
pipeline. With three calls, a single call containing the last three
detection rounds and first three map rounds reached 43.22 ms. We split
that call and moved one detection round off the image call. The four
calls above peaked at 29.86, 29.96, 23.07 and 30.18 ms respectively.
These are observed peaks, rounded up, under the same overlap assumption.

The earlier dual cDSP measurements below assume the six-camera rig
has at most two overlapping views per point. On the SA8650P with four workers per cDSP,
the longest batch item across 81 mini validation frames was 20.28 ms.
These timings do not establish deployment accuracy.
With every point visible to two cameras there are 240,000 map samples
and 93,600 object samples per round. Isolated sampler peaks were 11.453 ms
for map and 5.872 ms for detection, rounded up.

We also timed both complete refinements on the two cDSPs, including
the other kernels. We kept the byte pyramid, weights and computed logits
and substituted points and camera matrices at the samplers. The peak
was 24.25 ms using calibrated overlap regions and 26.69 ms using synthetic
views with camera pairs varying by point. Each case had two warm-ups
and seven repeats. Peaks include warm-ups. These measurements used
Hexagon SDK 6.6.0.0, Tools 19.0.07 and performance mode with TURBO_L3
core and bus requests.

Check the grouping again for a different rig, power mode or system
load. For wider overlap, time one refinement per call first. In a
six-view stress test a single map sampler took up to 26.96 ms, enough
for two rounds to exceed the Session limit.

## Golden tests

Run the opt-in device suites separately. The image tests take one frame
file in `TL_SD_GOLDEN`. For the heads, point it at the directory containing
`000.npz` through `003.npz`. The tests below use the prepared checkpoint
above and the four upstream captures. The two-process test runs on the
dual board. Use a separate test invocation for the image suite.

Set `TL_SD_HEAD_INPUTS` to the directory with the sampler captures for
frame 003. Save the first deformable aggregation of each upstream head
with the frame's incoming state restored. For each pair `(N, P)` of query
and point counts, use `(900, 13)` for detection and `(100, 300)` for map.
Save these FP32 NumPy arrays without the batch dimension, replacing
`N` in the filenames with the numeric query count.

| File | Shape | Contents |
|---|---|---|
| `xN.npy` | (N, P, 3) | 3D points before camera projection |
| `wN.npy` | (N, P, 6, 4, 8) | Softmax probabilities by point, camera, level and group |
| `yaggN.npy` | (N, 256) | Aggregation before output projection, using pyramid features rounded to FP16 |

```bash
export TL_HEXAGON_DEVICE_TEST=1
export TL_SD_GOLDEN="$FRAME_DIRECTORY"
export TL_SD_HEAD_INPUTS="$SAMPLER_CAPTURE_DIRECTORY"
python -m pytest -q -rs testing/python/hexagon/test_tilelang_hexagon_sparsedrive_{attention,dense,dual,front,geometry,heads,motion,motion_fast,perception,runner,sampler}.py
```

For the FP16 stem device regression, set `TL_HEXAGON_DEVICE_TEST=1`,
`TL_SD_PREPARED`, `TL_SD_WEIGHTS` and `TL_SD_RANGES` for the calibrated
model. Point `TL_SD_GOLDEN` at two consecutive input captures (`000.npz`
and `001.npz`) and `TL_SD_STEM_OUTPUTS` at the matching decoded archive
from a trusted run on the same target. On v73 the test runs on one cDSP
and then both. It compares all 17 fields
under keys such as `000.boxes_3d` and `001.final_planning` byte for byte.
