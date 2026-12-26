# Prepare SparseDrive small stage 2

Start with a trusted checkout of [SparseDrive](https://github.com/swc-17/SparseDrive/tree/fbadea693cbef3f3daea7705e521c0dd3321605c),
the public [stage 2 checkpoint](https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth)
and [nuScenes v1.0-mini](https://www.nuscenes.org/nuscenes#download).
The dataset root should contain `samples/` and `v1.0-mini/sample.json`.
The preparation tools execute `projects/configs/sparsedrive_small_stage2.py`
from the checkout. They use the JSON tables and camera JPEGs directly.
No training framework, map expansion or CAN bus download is needed.

Run from the TileLang repository root with Python 3.11.
For JPEG and pose processing we used NumPy 1.26.4, OpenCV headless 4.8.1.78,
Pillow 12.3.0 and pyquaternion 0.9.9 in a separate environment.
Set `FRAME_PYTHON` to that interpreter. We used NumPy 2.4.6 and PyTorch
2.13.0 CPU in the TileLang environment for the checkpoint and calibration.

```bash
export PYTHONPATH="$PWD/examples/hexagon:${PYTHONPATH:-}"
export UPSTREAM=/path/to/SparseDrive
export CHECKPOINT=/path/to/sparsedrive_stage2.pth
export MINI=/path/to/nuScenes
export FRAME_PYTHON=/path/to/frame-env/bin/python
export SD_DATA="$PWD/sparsedrive-data"
mkdir -p "$SD_DATA"
echo "a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad  $CHECKPOINT" | sha256sum -c -
"$FRAME_PYTHON" -m sparsedrive.frames "$UPSTREAM" "$MINI" "$SD_DATA"
python -m sparsedrive.prepare "$UPSTREAM" "$CHECKPOINT" "$SD_DATA/prepared.pth"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=12
python -m sparsedrive.image_calibrate "$CHECKPOINT" "$SD_DATA/cal" "$SD_DATA/encoder"
```

The two checkpoint readers map the original archive on CPU.
`prepared.pth` contains the `tilelang_weights` dictionary. It has 1,284
tensors, including folded convolutions, padded matrices, split attention
projections and the endpoint coordinates for the trajectory modes.
The runtime checks names, dtypes and shapes before building the heads.
The encoder uses the original FP32 filters for calibration.
Keep its 61 fitted layer files and `byte_ranges.json` together.
The range file from the versions above has SHA-256
`8f717a1744e759ba82f865ba1bbd3d31fc144a4f1b80ddba4d84e86ad9803c66`.

## Frames and calibration

The camera order is front, front right, front left, back, back left and
back right. The test transform resizes 1600 by 900 to 704 by 396 with
Pillow and drops the top 140 rows. It adjusts each projection for the
same resize and crop. The camera poses include the time offset between
each camera exposure and the top LiDAR sample.
The RGB means are (123.675, 116.28, 103.53) and the standard deviations
are (58.395, 57.12, 57.375).

Each of the eight mini training scenes contributes four frames.
For a scene with N frames in linked order, the 48 views at zero-based
index floor(4N/8) determine the activation ranges and channel scales.
The raw files in `cal/` hold little-endian FP32 normalized RGB in
height, width, channel order. Subdirectories `1`, `3` and `7` contain views
at floor(jN/8) for the corresponding j. The fit uses all 192 views,
with a fixed sampling seed of 2001. It clips activation histograms,
equalizes channels on both sides of sums and fits rounded weights and
biases to the observed patches.

The 81 validation frames in `frames/` are ordered by timestamp across
both scenes. Their turn command uses the displacement six frames ahead,
clamped to the end of the scene, in the current LiDAR frame.
A lateral displacement of at least 2 m means right, at most −2 m means
left and the remaining range means straight. Live use would need a
navigation input. Validation frames do not participate in calibration.

## Encoder layout

The [runner](HEADS.md) recovers the resized RGB bytes from the normalized
FP32 images by inverting the channel transform, rounding to nearest even
and clipping to 0 through 255. The fitted stem folds normalization into
the filter and bias and pads the border with RGB (124, 116, 104).
It assumes images originated as byte pixels.

Nine kernels process six views. Each group of three shares C5 filters.
Convolutions use signed INT8 weights and unsigned byte activations.
The final feature buffer has 89,760 rows of 256 bytes in camera order.
Each camera contributes four levels in order, with shapes 64 by 176,
32 by 88, 16 by 44 and 8 by 22. There is no row padding in this buffer.
The sampler uses one scale and zero point per level to recover
`(code - zero) * scale`. All missing pixels contribute real zero.
