"""Run the fitted local vocabulary projection on CPU with GPU neural readers.

Accelerator random number generators and linear algebra can give different
orientations to the study vocabulary. This switch fixes that computation
to the CPU. It cannot guarantee bitwise agreement of the other readers.
"""

from dataclasses import dataclass, field, fields, replace

import torch

from oci.note_learning import inference

from .number_inference import JoinedReader


@dataclass(frozen=True)
class HostLocal(inference.LearnedReader):
    """The ordinary CPU context fit with the original shared neural encoder."""

    shared_reader: inference.LearnedReader = field(kw_only=True, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if (
            self.device.type != "cpu"
            or self.reference.tokenizer != self.shared_reader.reference.tokenizer
            or self.sequence.config != self.shared_reader.sequence.config
            or self.basis.basis.shape != self.shared_reader.basis.basis.shape
        ):
            raise ValueError("incompatible shared and local text models")

    def shared(self, docs):
        with torch.autocast(self.shared_reader.device.type, enabled=False):
            return self.shared_reader.shared(docs)


def on_host(reader, root):
    if type(reader) is not inference.LearnedReader:
        raise TypeError("expected an unmodified history reader")
    if reader.device.type == "cpu":
        return reader
    # Share the accelerator's sequence evaluations. The CPU reader is small
    # and its serialized weights are checked by the standard loader.
    local = inference.load(root, device="cpu").reader
    params = {f.name: getattr(local, f.name) for f in fields(local) if f.init}
    return HostLocal(
        **{
            **params,
            "rank": reader.rank,
            "power": reader.power,
            "max_adaptation": reader.max_adaptation,
            "local_method": reader.local_method,
        },
        shared_reader=reader,
    )


def attach(model, root):
    if not isinstance(model.reader, JoinedReader):
        raise TypeError("need a joined history and numeric reader")
    combined = model.reader
    new = on_host(combined.history, root)
    if new is combined.history:
        return model
    return replace(model, reader=replace(combined, history=new))
