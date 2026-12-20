"""Learn directions of variation in PFN representations from observed amounts.

Hold all other information in a chart fixed. Differentiate the pre-index
patient encoding with respect to the individual numeric inputs. This module
uses neither a study nor a fitted treatment estimator.
"""

from dataclasses import replace

import numpy as np
import torch

from oci.models.htr_number_summary import HTR_NUMBER_MAX_VALUE

from .evidence_direction import Changes
from .readers import PFNReader


@torch.enable_grad()
def sensitivities(net, batch, *, block=1):
    """Return the frozen encoding and one derivative per nonzero, unclipped number.

    Patients never interact in this representation. Reverse accumulation of
    the sum of a hidden coordinate across patients gives its individual
    derivative for *every* mention in a single vector-Jacobian product.
    """
    if net.training or not isinstance(net, PFNReader) or net.cfg.kind != "pfn":
        raise ValueError("expected a frozen numeric reader")
    if type(block) is not int or block < 1:
        raise ValueError("positive gradient block size required")
    vals = batch.values.detach().float().requires_grad_()
    n = len(batch.lengths)
    if (
        n == 0
        or not np.all(batch.lengths > 0)
        or len(batch.days) != batch.lengths.sum()
    ):
        raise ValueError("missing patients")
    if vals.shape != (len(batch.mention_note),) or not torch.isfinite(vals).all():
        raise ValueError("invalid quantities")
    h = net(replace(batch, values=vals))
    dims = h.size(1)
    doc = batch.mention_note.to(device=h.device, dtype=torch.long)
    patient = torch.as_tensor(np.repeat(np.arange(n), batch.lengths), device=h.device)[
        doc
    ]
    # At zero the reader's sign(x) * log1p(abs(x)) has an implementation
    # derivative of zero. Exclude such mentions from the direction fit.
    usable = (vals.detach() != 0) & (vals.detach().abs() < HTR_NUMBER_MAX_VALUE)
    if not usable.any():
        return h.detach(), Changes(patient[:0], doc[:0], doc[:0], h.detach()[:0])
    columns = h.sum(0)
    eye = torch.eye(dims, dtype=columns.dtype, device=h.device)
    rows = []
    for start in range(0, dims, block):
        last = start + block >= dims
        if block == 1:
            (g,) = torch.autograd.grad(columns[start], vals, retain_graph=not last)
            rows.append(g[None, :])
        else:
            (g,) = torch.autograd.grad(
                columns,
                vals,
                grad_outputs=eye[start : start + block],
                retain_graph=not last,
                is_grads_batched=True,
            )
            rows.append(g)
    delta = torch.cat(rows).T
    if not torch.isfinite(delta).all():
        raise ArithmeticError("nonfinite gradient")
    delta = delta * (1.0 + vals.detach().abs())[:, None]
    return h.detach(), Changes(
        patient[usable], doc[usable], torch.where(usable)[0], delta[usable]
    )
