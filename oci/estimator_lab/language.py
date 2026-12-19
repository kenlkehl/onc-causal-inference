"""Optional local language-model reader for dated pretreatment charts."""

from dataclasses import dataclass

import numpy as np


class SentenceEncoder:
    """Frozen local model, fixed padding length per bucket at prediction time."""

    def __init__(self, path, *, device="cpu", batch_size=96):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if batch_size <= 0:
            raise ValueError("need positive batch size")
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, padding_side="left", local_files_only=True, trust_remote_code=False
        )
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = (
            AutoModel.from_pretrained(
                path,
                dtype=dtype,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
        if self.tokenizer.pad_token_id is None:
            raise ValueError("the tokenizer must define a padding token")

    def __call__(self, texts):
        import torch

        if not texts:
            raise ValueError("no text supplied")
        arrays = self.tokenizer(list(texts), padding=False, truncation=True, max_length=128)[
            "input_ids"
        ]
        lengths = np.array([len(row) for row in arrays])
        if lengths.min() == 0:
            raise ValueError("empty sentence tokens")
        numbers = np.searchsorted([8, 16, 32, 64, 128], lengths)
        out = None
        with torch.inference_mode():
            for group, length in enumerate([8, 16, 32, 64, 128]):
                indices = np.flatnonzero(numbers == group)
                for j in range(0, len(indices), self.batch_size):
                    ids = indices[j : j + self.batch_size]
                    rows = np.full(
                        (self.batch_size, length), self.tokenizer.pad_token_id, dtype=np.int64
                    )
                    mask = np.zeros_like(rows)
                    for i, k in enumerate(ids):
                        rows[i, -lengths[k] :] = arrays[k]
                        mask[i, -lengths[k] :] = 1
                    rows[len(ids) :] = rows[0]
                    mask[len(ids) :] = mask[0]
                    hidden = (
                        self.model(
                            input_ids=torch.as_tensor(rows, device=self.device),
                            attention_mask=torch.as_tensor(mask, device=self.device),
                            use_cache=False,
                        )
                        .last_hidden_state[: len(ids), -1]
                        .float()
                    )
                    e = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
                    if out is None:
                        out = np.zeros((len(texts), e.shape[1]), np.float32)
                    out[ids] = e
        if not np.isfinite(out).all():
            raise ValueError("invalid embeddings")
        return out


@dataclass(frozen=True)
class StatementReader:
    """Use context observations to build anonymous semantic coordinates."""

    embed: object
    cues: tuple
    threshold: float = 0.34
    grouped: bool = False

    @classmethod
    def load(cls, path, *, device="cpu", batch=96, threshold=None, expanded=False, grouped=False):
        if threshold is None:
            threshold = 0.56 if grouped else 0.34
        if not 0 <= threshold < 1:
            raise ValueError("invalid similarity threshold")
        from .meaning import anchors, polarity

        encoder = SentenceEncoder(path, device=device, batch_size=batch)
        z = encoder(anchors(expanded=expanded))
        cue = tuple(v.astype(np.float32) for v in polarity(z, expanded=expanded))
        return cls(encoder, cue, threshold, grouped)

    def project(self, context, query, background, width):
        from .clauses import clauses, compile_clauses
        from .phrases import Reader, local_terms
        from .semantic import Neighborhood

        scan = Reader()
        keys, _, quality, _ = local_terms([scan(r) for r in context], background, limit=3072)
        records = [clauses(r) for r in context] + [clauses(r) for r in query]
        n = len(context)
        text, x, k, w = compile_clauses(
            records if query else records + [set()], n, keys, quality, allow_empty=True
        )
        if not k:
            return np.empty((n, 0)), np.empty((len(query), 0))
        # No query text is encoded before the context dictionary is fitted.
        z = self.embed(text[:k])
        if self.grouped:
            from .group_words import StatementGroups

            model = StatementGroups.fit(
                x[:n, :k],
                z,
                w[:k],
                self.cues,
                width=width,
                threshold=self.threshold,
            )
        else:
            model = Neighborhood.fit(
                x[:n, :k],
                z,
                w[:k],
                method="direction",
                polarity=self.cues,
                width=width,
                threshold=self.threshold,
            )
        a = model.transform(x[:n, :k], z)
        if not query:
            return a, np.empty((0, a.shape[1]))
        if len(text) > k:
            z = np.vstack([z, self.embed(text[k:])])
        b = model.transform(x[n:], z)
        return a, b
