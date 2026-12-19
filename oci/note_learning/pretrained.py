"""Frozen embeddings of complete notes from a causal language model.

No truncation, information extraction, patient labels or auxiliary trials.
An earlier token cannot attend to right padding. Select the last real
token and also compute the mean attended token state over all content.
"""

import numpy as np
import torch
import torch.nn.functional as F


def batches(lengths, max_tokens, *, max_rows=256):
    """Sort complete notes into right-padded batches."""
    if min(max_tokens, max_rows) < 1 or lengths.ndim != 1 or not len(lengths) or min(lengths) < 1:
        raise ValueError("invalid lengths or budget")
    order = np.argsort(lengths, kind="stable")
    # Start with the longest notes so the memory check occurs first.
    order = order[::-1]
    off = 0
    while off < len(order):
        number = min(max_rows, max(max_tokens // int(lengths[order[off]]), 1))
        yield order[off : off + number].copy()
        off += number


def prepare(buffer, offsets, idx, device):
    sizes = offsets[idx + 1] - offsets[idx]
    begin = torch.as_tensor(offsets[idx], device=device, dtype=torch.long)
    length = torch.as_tensor(sizes, device=device, dtype=torch.long)
    relative = torch.arange(int(sizes.max()), device=device, dtype=torch.long)
    valid = relative[None, :] < length[:, None]
    pos = (begin[:, None] + relative[None, :]).masked_fill_(~valid, 0)
    return buffer[pos].long().masked_fill_(~valid, 0), valid, length


@torch.no_grad()
def last_mean(net, tokens, valid, length):
    if net.training:
        raise ValueError("inference requires eval mode")
    z = net(input_ids=tokens, use_cache=False).last_hidden_state
    end = z[torch.arange(len(tokens), device=tokens.device), length - 1].float()
    avg = (z.float() * valid[:, :, None]).sum(dim=1) / length[:, None]
    return torch.stack((F.normalize(end), F.normalize(avg)), dim=1)


@torch.no_grad()
def verify(net, tokens, valid, length):
    # Test that padding neighboring inputs never incorporates an extra
    # word into another patient's representation. Low-precision GEMM may
    # produce slightly different roundoff for an individual input.
    z = last_mean(net, tokens, valid, length)
    for i in {0, len(tokens) // 2, len(tokens) - 1}:
        n = int(length[i])
        exact = last_mean(net, tokens[i : i + 1, :n], valid[i : i + 1, :n], length[i : i + 1])[0]
        if not ((exact * z[i]).sum(-1) > 0.995).all():
            raise ValueError("model seems to attend to right padding")
    return z
