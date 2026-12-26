"""Offline output-aware rounding for the direct byte image encoder."""

import numpy as np
import torch
from torch.nn import functional as F


class PatchStats:
    """Accumulate first and second moments of input windows in HWIO panel order."""

    batch_size = 4

    def __init__(self, layer):
        width = layer.channels * layer.size**2
        samples = 512 if layer.name == "stem" else 192 if width <= 576 else 96 if width <= 1152 else 64
        self.samples = min(samples, layer.shape[0] * layer.shape[1])
        self.windows = torch.empty(self.batch_size, self.samples, width)
        self.count = 0
        self.total = torch.zeros(width, dtype=torch.float64)
        self.gram = torch.zeros(width, width)

    def add(self, layer, x, generator):
        h, w, _ = layer.shape
        sites = torch.randperm(h * w, generator=generator)[: self.samples]
        y, z = (sites // w) * layer.stride, (sites % w) * layer.stride
        if layer.size == 1:
            patches = x[0, :, y, z].T
        else:
            padded = F.pad(x, (layer.size // 2,) * 4)[0].permute(1, 2, 0)
            offsets = torch.arange(layer.size)
            patches = padded[y[:, None, None] + offsets[:, None], z[:, None, None] + offsets].flatten(1)
        self.windows[self.count % self.batch_size].copy_(patches)
        self.count += 1
        if self.count % self.batch_size == 0:
            batch = self.windows.flatten(0, 1)
            self.gram.addmm_(batch.T, batch)
            self.total += batch.sum(0, dtype=torch.float64)

    def moments(self, factors):
        if not self.count or self.count % self.batch_size:
            raise ValueError("Expected complete batches of views")
        count = self.count * self.samples
        mean = self.total / count
        cov = self.gram / count
        cov.addr_(mean.float(), mean.float(), alpha=-1)
        if factors is not None:
            scale = torch.from_numpy(factors).repeat(len(mean) // len(factors))
            mean *= scale
            cov.mul_(scale).mul_(scale[:, None])
        return mean, cov


def sequential_round(weights, step, order, inverse, pivot, peak_code):
    """Propagate each rounding residual to the inputs still to be quantized."""
    x = (weights / step[:, None]).index_select(1, order)
    # The packer recovers the step from the largest stored magnitude.
    anchor = order.argsort()[pivot]
    # Update the trailing columns once per block instead of once per coefficient.
    for start in range(0, x.shape[1], 96):
        stop = min(start + 96, x.shape[1])
        block = x[:, start:stop].contiguous()
        errors = torch.empty_like(block)
        for i in range(stop - start):
            j = i + start
            value = block[:, i]
            code = torch.where(anchor == j, peak_code, value.round().clamp_(-127, 127))
            errors[:, i] = (value - code) / inverse[j, j]
            block[:, i + 1 :].addr_(errors[:, i], inverse[j, j + 1 : stop], alpha=-1)
            value.copy_(code)
        if stop < x.shape[1]:
            x[:, stop:].addmm_(errors, inverse[start:stop, stop:], alpha=-1)
        x[:, start:stop] = block
    return x.index_select(1, order.argsort())


def fit_codes(weights, covariance, minimum):
    """Fit signed codes and one scale per row under a damped output MSE."""
    # Damp the covariance before conditioning on the highest-energy coordinates.
    cov = covariance.clone()
    diag = cov.diagonal().clamp_min_(0)
    damping = max(float(diag.mean()), 1e-12) * 0.001
    diag.mul_(1.008).add_(damping)
    peak, pivot = weights.abs().max(1)
    rows = torch.arange(len(weights))
    initial = (peak / 127).clamp_min(minimum)
    best = (weights / initial[:, None]).round().clamp_(-127, 127)
    step = initial.clone()

    def loss(codes, scale):
        diff = codes * scale[:, None] - weights
        return ((diff @ cov) * diff).sum(1)

    error = loss(best, step)

    def consider(codes):
        # Solve the least-squares scale for fixed codes, one output at a time.
        projected = codes @ cov
        scale = ((weights * projected).sum(1) / (codes * projected).sum(1).clamp_min(1e-24)).clamp_min(minimum)
        scale[codes.abs().amax(1) != 127] = minimum
        candidate = loss(codes, scale)
        keep = candidate < error
        best[keep], step[keep], error[keep] = codes[keep], scale[keep], candidate[keep]

    def anchored(scale):
        return torch.where(
            scale > minimum * 1.000001, 127 * weights[rows, pivot].sign(), (weights[rows, pivot] / minimum).round().clamp_(-127, 127)
        )

    consider(best.clone())
    for importance in (1, diag):
        scale = initial
        for _ in range(4):
            codes = (weights / scale[:, None]).round().clamp_(-127, 127)
            codes[rows, pivot] = anchored(scale)
            scale = ((weights * codes * importance).sum(1) / (codes.square() * importance).sum(1).clamp_min(1e-24)).clamp_min(minimum)
        codes = (weights / scale[:, None]).round().clamp_(-127, 127)
        codes[rows, pivot] = anchored(scale)
        consider(codes)

    order = diag.argsort(descending=True)
    reverse = order.flip(0)
    ordered = cov.index_select(0, reverse).index_select(1, reverse)
    lower = torch.linalg.cholesky(ordered)
    del ordered
    inverse = torch.eye(len(order))
    torch.linalg.solve_triangular(lower, inverse, upper=False, out=inverse)
    del lower
    inverse = inverse.flip((0, 1))
    trials = [step.clone()]
    if len(order) <= 640:
        trials.append(initial)
    if len(order) <= 200:
        trials.extend((initial * ratio).clamp_min(minimum) for ratio in (0.95, 0.975, 0.99, 0.995, 1.005, 1.01, 1.025))
    for scale in trials:
        consider(sequential_round(weights, scale, order, inverse, pivot, anchored(scale)))
    return best.to(torch.int8), step


@torch.inference_mode()
def fit_layer(weight, bias, stats, factors, sx, sy, add):
    """Serialize the fitted codes as ordinary OIHW weights for the existing packer."""
    mean, cov = stats.moments(factors)
    w = torch.from_numpy(weight.transpose(0, 2, 3, 1).reshape(len(weight), -1).copy())
    minimum = sy / sx * 2.0**-18
    codes, step = fit_codes(w, cov, minimum)
    codes = codes.numpy()
    scale = np.minimum(step.double().numpy(), sy / sx * (1 / 32 if add else 0.999999))
    fitted = (codes * scale[:, None]).astype(np.float32)
    actual = np.maximum(abs(fitted).max(1).astype(np.float64) / 127, minimum)
    if not np.array_equal(np.rint(fitted / actual[:, None]), codes):
        raise ValueError("Unable to recover fitted weight codes")
    delta = w.numpy().astype(np.float64) - codes * actual[:, None]
    corrected = (bias + delta @ mean.numpy()).astype(np.float32)
    return fitted.reshape(len(weight), *weight.shape[2:], weight.shape[1]).transpose(0, 3, 1, 2).copy(), corrected, actual
