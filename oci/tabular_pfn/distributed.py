"""Synchronous, episode-parallel PFN training under torchrun.

Every rank constructs the same global schedule. A whole study stays on one
rank. Stage 3 can call several different forward methods, freeze the head
per episode or skip an episode entirely, so synchronize the accumulated
gradients explicitly at the optimizer boundary, outside the forward graph.
"""

import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class TrainingGroup:
    rank: int = 0
    size: int = 1

    @property
    def primary(self) -> bool:
        return self.rank == 0

    def local_indices(self, costs: Sequence[int]) -> list[int]:
        """Assign whole studies largest first, preserving local draw order.

        All ranks see the same costs. Stable sorts and first-minimum tie
        breaking give identical ownership without communication or RNG draws.
        """
        if self.size == 1:
            return list(range(len(costs)))
        load = [0] * self.size
        owners = [0] * len(costs)
        for i in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
            rank = min(range(self.size), key=load.__getitem__)
            owners[i] = rank
            load[rank] += costs[i]
        return [i for i, rank in enumerate(owners) if rank == self.rank]

    def barrier(self) -> None:
        if self.size > 1:
            devices = [torch.cuda.current_device()] if dist.get_backend() == "nccl" else None
            dist.barrier(device_ids=devices)

    def log(self, *args, **kwargs) -> None:
        if self.primary:
            print(*args, **kwargs)

    @torch.no_grad()
    def sync_model(self, model: torch.nn.Module) -> None:
        if self.size > 1:
            for tensor in (*model.parameters(), *model.buffers()):
                dist.broadcast(tensor, src=0)

    @torch.no_grad()
    def sum_gradients(self, parameters: Iterable[torch.nn.Parameter], device: torch.device) -> None:
        """Losses already have the global accumulation divisor. Sum, don't average again.

        A missing gradient contributes zero, but parameters unused on *all*
        ranks must keep grad=None so AdamW skips momentum and weight decay.
        """
        if self.size == 1:
            return
        params = list(parameters)
        used = torch.tensor([p.grad is not None for p in params], device=device, dtype=torch.int32)
        dist.all_reduce(used, op=dist.ReduceOp.MAX)
        bucket = []
        nbytes = 0
        for param, active in zip(params, used.tolist()):
            if not active:
                continue
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            grad = param.grad
            size = grad.numel() * grad.element_size()
            if bucket and (nbytes + size > 25 * 1024**2 or bucket[0].dtype != grad.dtype):
                _sum_bucket(bucket)
                bucket = []
                nbytes = 0
            bucket.append(grad)
            nbytes += size
        if bucket:
            _sum_bucket(bucket)

    def metrics(
        self, device: torch.device, sums: dict, samples: dict[str, Sequence[float]]
    ) -> dict:
        """Sum counters and compute global means, including empty per-rank streams."""
        data = [*sums.values(), *(sum(v) for v in samples.values()), *(len(v) for v in samples.values())]
        if self.size > 1:
            packed = torch.tensor(data, device=device, dtype=torch.float64)
            dist.all_reduce(packed)
            data = packed.tolist()
        result = {k: type(v)(data[i]) for i, (k, v) in enumerate(sums.items())}
        for i, key in enumerate(samples, start=len(sums)):
            count = data[i + len(samples)]
            result[key] = data[i] / count if count else None
        return result


SINGLE_PROCESS = TrainingGroup()


def _sum_bucket(grads: list[torch.Tensor]) -> None:
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    for grad, part in zip(grads, flat.split([g.numel() for g in grads])):
        grad.copy_(part.view_as(grad))


@contextmanager
def training_session(device: str) -> Iterator[TrainingGroup]:
    """Bind each torchrun worker to its visible local GPU before allocating a model."""
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size == 1:
        yield SINGLE_PROCESS
        return
    requested = torch.device(device)
    if requested.type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"])
        if requested.index is not None:
            raise ValueError("Use --device cuda and select GPUs with CUDA_VISIBLE_DEVICES under torchrun")
        if local_rank >= torch.cuda.device_count():
            raise ValueError(f"LOCAL_RANK={local_rank} exceeds the available CUDA devices")
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    elif requested.type == "cpu":
        backend = "gloo"
    else:
        raise ValueError("Distributed PFN training supports --device cuda or cpu")
    # Rank zero may run several long-context monitors between optimizer steps.
    dist.init_process_group(backend=backend, timeout=timedelta(hours=2))
    try:
        group = TrainingGroup(dist.get_rank(), dist.get_world_size())
        group.log(f"[torchrun] {group.size} processes, {backend}, global gradient accumulation", flush=True)
        yield group
        group.barrier()
    finally:
        dist.destroy_process_group()
