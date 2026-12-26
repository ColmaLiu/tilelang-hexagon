# SparseDrive image encoder

Use the original stage 2 training checkpoint. The conversion folds batch
normalization in FP32 and writes one NumPy archive per convolution. Keep
the exported weights and calibration files outside the repository.

```bash
export PYTHONPATH="$PWD/examples/hexagon:$PYTHONPATH"
python -m sparsedrive.image "$CHECKPOINT" "$WEIGHTS"
python -m sparsedrive.image_calibrate "$WEIGHTS" "$CALIBRATION" "$RANGES" --clip --endpoints
```

Calibration expects one normalized six-camera frame from each of the eight
mini-train scenes. Name each little-endian FP32 array
`cal_SSSS_C.raw`, with a four-digit scene and a camera number from 0 to 5.
Each array is 256 by 704 by 3 in row-major RGB order. Use `--clip` for a
second pass fitting activation ranges to training histograms. Add
`--endpoints` to include the RGB input and each pyramid output.

For the direct byte path, `--balance` includes both options above and
compensates for channel-dependent rounding errors offline. Start with the
original folded weights. Use the new weights and ranges together.

```bash
python -m sparsedrive.image_calibrate "$WEIGHTS" "$CALIBRATION" "$BALANCED_RANGES" --balance "$BALANCED_WEIGHTS"
export WEIGHTS="$BALANCED_WEIGHTS"
export RANGES="$BALANCED_RANGES"
```

The converter measures channel means and peaks on the same training views.
It scales the pooled image, the two inner activations in each bottleneck
and the four lateral sums. A shared positive scale at all lateral levels
commutes with addition and nearest upsampling. Each consumer divides its
input weights by the same scale. A bias correction then accounts for the
mean weight rounding error and the final converter rounding. The resulting
parameters target the UINT8 stem and outputs. Retain the original parameters
for FP16 inference. Repack the filters and refresh the sampler's four pairs
of scales and zero points when changing calibration.

## Fit byte weights on 192 training views

Use `--fit DIR` for the all-byte path, starting from the original folded
weights. It includes the same range calibration and channel balancing
as `--balance`. In each training scene of length N, use the frame at
zero-based index floor(4N/8) for the 48 files in the calibration directory.
Add subdirectories `1`, `3` and `7` with the same 48 filenames and format,
taking frame floor(jN/8) for directory j. Keep the frames at floor(5N/8)
aside for testing.

```bash
python -m sparsedrive.image_calibrate "$WEIGHTS" "$CALIBRATION" "$FIT_RANGES" --fit "$FIT_WEIGHTS"
export WEIGHTS="$FIT_WEIGHTS"
export RANGES="$FIT_RANGES"
```

Only the original 48 views set the activation ranges and channel scales.
The tool samples input patches on all 192 views with a fixed seed. For
each filter it tries alternative scales, propagates rounding error to
the remaining coefficients and keeps the lowest estimated output error,
including the original peak-based rounding as a candidate. A bias update
compensates for the mean error on the sampled patches and converter
rounding. The files use the same packing code and sampler interface.
Use `rgb8=True` and load both outputs from the same run.

On an Intel Core i5-1335U with PyTorch 2.13.0 CPU, one full calibration
took 4 min 57 s and peaked at 1,031 MiB resident memory. This includes
the range passes, fitting and writing the files. The tool uses one
thread for the range passes and two for fitting. It reads one view and
one layer file at a time. Set `OPENBLAS_NUM_THREADS=1` when running it
on a shared host.

### Preserve the resized RGB bytes

For the stage 2 inference pipeline, add `--pixel-stem` to `--fit`.
Use the same normalized training inputs and original folded weights.

```bash
python -m sparsedrive.image_calibrate "$WEIGHTS" "$CALIBRATION" "$PIXEL_RANGES" --fit "$PIXEL_WEIGHTS" --pixel-stem
```

Use the resulting weights and ranges together with `rgb8=True`. The
calibration marks the input with `pixel_rgb` and the range [0, 255].
The caller still supplies normalized FP32 images. Packing inverts the
stage 2 normalization and rounds each channel to its original byte.
This assumes resizing and cropping happen in byte precision before
normalization. A pipeline that resamples in floating point can lose
fractional pixels here.

Calibration divides each input filter channel by its standard deviation
and fits the new weights to centered pixel patches. The bias subtracts
the weighted RGB mean using the scale the hardware will actually apply.
The convolution pads each channel with its nearest representable mean
(124, 116, 104). The remaining layers and the four sampler scales are
unchanged from the same fit without this option.

## FP16 stem

For the FP16 stem with a byte backbone and pyramid, start again with
the original folded weights. Point `WEIGHTS` at that directory before
running this command. Use separate destinations for this calibration.

```bash
python -m sparsedrive.image_calibrate "$WEIGHTS" "$CALIBRATION" "$HALF_RANGES" --balance "$HALF_WEIGHTS" --fp16-stem
export WEIGHTS="$HALF_WEIGHTS"
export RANGES="$HALF_RANGES"
```

This calibration keeps the original stem filter and bias. It keeps the
clipped range of the pooled output without rescaling its channels.
The remaining layers use inner and lateral equalization and byte bias
correction as above. Set `rgb8=False` in both `packed_kernels` and
`PackedEncoder` below and in the [heads example](HEADS.md). The stem
uses FP16 RGB and converts its pooled output to UINT8.

## Packed INT8 encoder

Set up a Hexagon Session environment for the target. Select two processes
on domains 3 and 4 only on a board with two cDSPs. The example assumes
`images` is normalized FP32 input shaped (1, 6, 3, 256, 704). With a byte stem, all convolutions use
signed weights and unsigned activations with INT32 accumulation. The
accelerator converts each result to bytes. Shortcut sums keep two signed
contributions until the final rounding step.

```python
import json
import os
from pathlib import Path
from tilelang.hexagon.runtime.session import Session
from sparsedrive.image_packed import PackedEncoder, packed_kernels

dual = False
options = dict(processes=2, domains=[3, 4]) if dual else {}
ranges = json.loads(Path(os.environ["RANGES"]).read_text())
precision = dict(direct=True, byte=True, rgb8=True)
with Session(packed_kernels(**precision, batch_c5=True), **options) as session:
    encoder = PackedEncoder(session, os.environ["WEIGHTS"], ranges, dual=dual, **precision)
    encoder.write_images(images)
    timings = encoder.run()
    # Consume encoder.arena in this Session before writing the next frame.
```

With `batch_c5=True`, each cDSP finishes C4 for three views before
sharing the C5 filters across them. The three pyramids then run in
camera order. The result layout and parameter format stay the same.
`run()` submits all six views together. When building a custom schedule,
include every `stages(i)` in order, for i in 0 through 5 on one cDSP
or 0 through 2 on two cDSPs. The third view in a group finishes all
three outputs. Omit `batch_c5` for independent single-camera calls.

To share the Session, append the encoder kernels to a larger list and
pass their starting index to `PackedEncoder` as `start`. The default handoff
synchronizes every mapping for consumers using cached loads. Use
`dma_consumers=True` only if all reads of the output use DMA. The returned
times are device agent milliseconds. Set `profile=True` to measure stages
separately, with the extra submissions that entails.

The UINT8 or FP16 arena has 89,760 rows of 256 channels. Each of six cameras
occupies 14,960 rows in the order front, front right, front left, back,
back left, back right. The four row-major scales P2 through P5 start at
rows 0, 11,264, 14,080 and 14,784 within each camera. Their heights and
widths are (64, 176), (32, 88), (16, 44) and (8, 22). No pixel padding
appears in the arena.

For UINT8, `encoder.quantization` has two FP32 rows with one column per
level. Decode each channel as `(code - zero) * scale` with scales in row
zero and zero points in row one. Missing pixels contribute real zero.
Set `byte=False` to produce FP16 features from the last INT32 convolution
of each level. For an INT32 reference conversion in
the backbone, set both `direct` and `byte` to false.

## Accuracy checks and fallback

Packed INT8 has measurable drift from float. Agreement with integer CPU
convolutions checks implementation correctness. Use `compare_features` to
measure float drift separately and evaluate task metrics with the full
temporal pipeline. Mini data alone cannot establish deployment accuracy.

For the FP16 path use `image_conv.image_kernels(arch, fused=True)`, bind
`image_encoder.ImageEncoder(session, index, weights, dual=dual)`, write
`image_encoder.pack_rgb(images)` and call `image_pipeline.pipeline_frame(encoder)`. For
INT8 smoothing alone, build with `integer=True, smoothing_only=True` and
also pass `ranges` to the constructor. Both paths use the same arena.

Set `TL_HEXAGON_DEVICE_TEST=1`, `TL_SD_GOLDEN` to a reference frame NPZ,
`TL_SD_WEIGHTS` to the folded directory and `TL_SD_RANGES` to the calibration
JSON to enable device checks in the SparseDrive image tests. The packed
tests compare the front view with independent NCHW CPU convolutions.

On a board with two cDSPs, also set `TL_SD_DUAL=1` to test the DMA
handoff across domains. Both readers check the entire arena before and
after reversing camera order in the same allocation.
