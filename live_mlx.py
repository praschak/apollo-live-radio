"""Apple Silicon implementation of Apollo's six BSNet blocks for live playback.

The checkpoint, analysis and synthesis stay in PyTorch. The expensive inner
layers use channels-last tensors and MLX's fused attention and normalization.
"""

import mlx.core as mx
import numpy as np
import torch


def _weights(module, dtype):
    return {
        name: mx.array(value.detach().cpu().numpy(), dtype=dtype)
        for name, value in module.named_parameters()
    }


def _project(x, weights, key):
    # A 1x1 convolution is a dense projection at each time/band position.
    matrix = weights[key + ".weight"][:, :, 0].T
    bias = weights.get(key + ".bias")
    if bias is None:
        return x @ matrix
    return mx.addmm(bias, x, matrix)


@mx.compile
def _silu(x):
    return x * mx.sigmoid(x)


@mx.compile
def _gate(x):
    gate, z = mx.split(_silu(x), 2, axis=-1)
    return _silu(gate) * z


def _bands(x, w, heads, theta):
    batch, bands, channels = x.shape
    width = channels // heads
    norm = mx.fast.rms_norm(x, w["input_norm.weight"], 1e-5)
    qkv = _project(norm, w, "weight").reshape(batch, bands, heads, 3 * width)
    q, k, v = mx.split(qkv.transpose(0, 2, 1, 3), 3, axis=-1)

    def rotate(tensor):
        return mx.fast.rope(
            tensor, width, traditional=True, base=theta, scale=1.0, offset=0
        )

    attended = mx.fast.scaled_dot_product_attention(
        rotate(q), rotate(k), v, scale=width ** -0.5
    )
    combined = attended.transpose(0, 2, 1, 3).reshape(batch, bands, channels)
    x = x + _project(combined, w, "output")
    norm = mx.fast.rms_norm(x, w["MLP.0.weight"], 1e-5)
    return x + _project(_gate(_project(norm, w, "MLP.1")), w, "MLP_output")


@mx.compile
def _depthwise(padded, kernel, bias):
    # Independent seven-tap filters along time. Fuse the multiply-adds
    # instead of materializing an unfolded tensor for all 80 bands.
    length = padded.shape[1] - kernel.shape[2] + 1
    result = bias
    for index in range(kernel.shape[2]):
        result = result + padded[:, index:index + length] * kernel[:, 0, index]
    return result


def _time(x, weights):
    for w in weights:
        pad = w["0.weight"].shape[2] // 2
        padded = mx.pad(x, [(0, 0), (pad, pad), (0, 0), (0, 0)])
        y = _depthwise(padded, w["0.weight"], w["0.bias"])
        y = mx.fast.rms_norm(y, w["1.weight"], 1e-5)
        x = x + _project(_silu(_project(y, w, "2")), w, "4")
    return x


class LiveBlocks(torch.nn.Module):
    def __init__(self, layers, dtype=mx.float16):
        super().__init__()
        self.dtype = dtype
        self.layers = [
            (
                _weights(layer.band_net, dtype),
                [_weights(block.conv, dtype) for block in layer.seq_net.blocks],
                layer.band_net.num_head,
                layer.band_net.theta,
            )
            for layer in layers
        ]

    def forward(self, features):
        batch, bands, channels, frames = features.shape
        x = mx.array(features.cpu().numpy(), dtype=self.dtype).transpose(0, 3, 1, 2)
        for band, time, heads, theta in self.layers:
            x = _bands(x.reshape(batch * frames, bands, channels), band, heads, theta)
            x = _time(x.reshape(batch, frames, bands, channels), time)
            mx.eval(x)
        output = np.array(x.transpose(0, 2, 3, 1).astype(mx.float32))
        return torch.from_numpy(output).to(features.device)
