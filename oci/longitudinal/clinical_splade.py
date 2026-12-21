"""Dual-channel pruned-vocabulary Clinical SPLADE on BiomedBERT-base.

Trains an intrinsically interpretable sparse clinical note encoder initialized from
``microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`` (12L / 768d) with:

1. **Corpus-driven pruned whole-word vocabulary** (``V_p <= 5,000`` clean tokens,
   derived strictly from the read-only training corpus with zero hardcoded clinical
   keyword lists).
2. **Contextual token polarity gate** splitting token-level ``log1p(ReLU(logits))``
   into dual nonnegative sparse channels:
   - ``z_aff`` (affirmed findings): ``max_t g_aff(h_t) * act_tv``
   - ``z_neg`` (negated / uncertain findings): ``max_t (1 - g_aff(h_t)) * act_tv``
3. **Multi-objective training** reusing the curated 2M oncology sentences, 735K
   bidirectional negation flips, and 250K 512-token windows paired with
   ``google/embeddinggemma-biomed`` (text-only 270M, 768-d, native ``STS`` prompt)
   relational teacher similarity:
   - Polarity-masked teacher relational MSE + sharp softmax KL distillation
   - Negation-flip repulsion + dual-channel swap alignment + per-token polarity CE
   - Multi-sentence 256-token window self-distillation (matching detached sentence max)
   - Global-batch FLOPS sparsity (quadratic warmup) + 15% full-vocab MLM anchor
   - Lightweight 64-token hidden-state isotropy regularizer for ``AutoModel`` /
     ``NeuralNumericMentionEncoder`` compatibility.

Saved checkpoints are standard HuggingFace ``BertModel`` + ``AutoTokenizer``
directories augmented with ``splade_head.safetensors``, ``pruned_vocab.json``,
and ``splade_config.json`` so both ``FrozenClinicalSpladeEmbedder`` and
``NeuralNumericMentionEncoder`` load them offline (``local_files_only=True``).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    BertForMaskedLM,
    BertModel,
    PreTrainedTokenizerBase,
)

from .tinyoncbert import (
    POLARITY_AFFIRMED,
    POLARITY_NEGATED,
    POLARITY_UNCERTAIN,
    mask_tokens_bert,
    split_clinical_sentences,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
DEFAULT_TEACHER_MODEL = "google/embeddinggemma-biomed"
DEFAULT_TEACHER_PROMPT_NAME = "STS"
DEFAULT_CURATED_DIR = (
    "/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d/work/curated"
)
DEFAULT_WORK_DIR = "artifacts/clinical_splade_biomedbert/work"
DEFAULT_OUTPUT_DIR = "artifacts/clinical_splade_biomedbert"

# Strictly general English function-word stopwords (ZERO clinical/domain words).
_GENERAL_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does",
        "doing", "down", "during", "each", "either", "else", "ever", "every", "few",
        "for", "from", "further", "get", "got", "had", "has", "have", "having", "he",
        "her", "here", "hers", "herself", "him", "himself", "his", "how", "however",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "least", "less",
        "let", "like", "likely", "may", "me", "might", "more", "most", "much", "must",
        "my", "myself", "neither", "no", "non", "none", "nor", "not", "now", "of",
        "off", "often", "on", "once", "one", "only", "onto", "or", "other", "others",
        "our", "ours", "ourselves", "out", "over", "own", "per", "rather", "re",
        "same", "shall", "she", "should", "since", "so", "some", "someone", "something",
        "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "this", "those", "though", "through", "thus", "to",
        "too", "toward", "towards", "under", "until", "up", "upon", "us", "use", "used",
        "using", "very", "via", "was", "we", "well", "were", "what", "whatever", "when",
        "where", "whereas", "whether", "which", "while", "who", "whom", "whose", "why",
        "will", "with", "within", "without", "would", "yet", "you", "your", "yours",
        "yourself", "yourselves",
    }
)

_WHOLE_ALNUM_RE = re.compile(r"^[a-z0-9]+$")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ClinicalSpladeConfig:
    """Configuration for pruned-vocab dual-channel Clinical SPLADE training."""

    base_model: str = DEFAULT_BASE_MODEL
    teacher_model: str = DEFAULT_TEACHER_MODEL
    teacher_prompt_name: str = DEFAULT_TEACHER_PROMPT_NAME
    curated_dir: str = DEFAULT_CURATED_DIR
    work_dir: str = DEFAULT_WORK_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR

    # Pruned vocabulary builder (strictly corpus-driven, zero domain word lists)
    max_vocab: int = 8000
    df_min: float = 1e-5
    df_max: float = 0.30

    # Teacher precomputation
    teacher_batch_size: int = 1024
    teacher_max_length: int = 128

    # Data splits & sequence lengths
    val_sentences: int = 4096
    val_windows: int = 512
    sentence_max_length: int = 64
    window_max_length: int = 256
    max_sentences_per_window: int = 8

    # Loss weights
    lambda_rel: float = 1.0
    lambda_kl: float = 0.5
    kl_temp: float = 0.08
    lambda_neg: float = 0.6
    neg_margin: float = 0.12
    lambda_swap: float = 0.4
    lambda_pol: float = 0.20
    lambda_win: float = 0.50
    lambda_flops: float = 8e-3
    flops_warmup_frac: float = 0.30
    lambda_mlm: float = 0.20
    mlm_probability: float = 0.15
    lambda_dense: float = 0.10
    window_every: int = 4
    polarity_mask_tea_thresh: float = 0.20

    # Optimization & runtime
    epochs: int = 2
    per_gpu_batch_size: int = 256
    per_gpu_window_batch_size: int = 32
    lr: float = 5e-5
    head_lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 500
    num_workers: int = 4
    seed: int = 42


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------


def _init_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend="nccl",
                device_id=torch.device(f"cuda:{local_rank}"),
                timeout=datetime.timedelta(minutes=30),
            )
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def _is_main(rank: int) -> bool:
    return rank == 0


def _barrier(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.barrier()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Curated corpus loading (read-only)
# ---------------------------------------------------------------------------


def load_curated_manifest(curated_dir: str | Path) -> dict[str, Any]:
    p = Path(curated_dir) / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"Curated manifest not found at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_curated_sentences(
    curated_dir: str | Path,
) -> tuple[list[str], np.ndarray, list[str], dict[str, Any]]:
    """Load all 2M curated sentences, polarities, and precomputed negation flips (read-only)."""
    cdir = Path(curated_dir)
    manifest = load_curated_manifest(cdir)
    texts: list[str] = []
    pol_chunks: list[np.ndarray] = []
    flips: list[str] = []
    for shard in manifest["sentence_shards"]:
        tbl = pq.read_table(cdir / shard, columns=["text", "polarity", "flipped_text"])
        texts.extend(tbl.column("text").to_pylist())
        pol_chunks.append(tbl.column("polarity").to_numpy(zero_copy_only=False).astype(np.int8))
        flips.extend(tbl.column("flipped_text").to_pylist())
    polarities = np.concatenate(pol_chunks, axis=0)
    return texts, polarities, flips, manifest


def load_curated_windows(curated_dir: str | Path) -> list[str]:
    """Load all 250K curated 512-token clinical windows (read-only)."""
    cdir = Path(curated_dir)
    manifest = load_curated_manifest(cdir)
    windows: list[str] = []
    for shard in manifest["window_shards"]:
        tbl = pq.read_table(cdir / shard, columns=["text"])
        windows.extend(tbl.column("text").to_pylist())
    return windows


# ---------------------------------------------------------------------------
# Component 1: Deterministic Corpus-Driven Pruned Vocabulary Builder
# ---------------------------------------------------------------------------


def _is_eligible_vocab_token(tok: str, tok_id: int, special_ids: set[int]) -> bool:
    if tok_id in special_ids:
        return False
    if not tok or tok.startswith("##") or tok.startswith("["):
        return False
    if len(tok) < 2:
        return False
    if not _WHOLE_ALNUM_RE.match(tok):
        return False
    if tok.isdigit():
        return False
    if not any(ch.isalpha() for ch in tok):
        return False
    if tok in _GENERAL_ENGLISH_STOPWORDS:
        return False
    return True


def build_pruned_vocab(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    curated_dir: str = DEFAULT_CURATED_DIR,
    out_path: str | Path,
    max_vocab: int = 8000,
    df_min: float = 1e-5,
    df_max: float = 0.30,
    batch_size: int = 16384,
) -> dict[str, Any]:
    """Build deterministic corpus-driven pruned vocabulary strictly from training sentences.

    Uses balanced ``max_{event_type} df(tok | event_type)`` ranking so clinical-note
    concepts are never drowned out by pathology/NGS/imaging shards (zero hardcoded keywords).
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, use_fast=True)
    vocab = tokenizer.get_vocab()
    vocab_size = len(vocab)
    special_ids = set(int(x) for x in tokenizer.all_special_ids)

    eligible_mask = np.zeros(vocab_size, dtype=bool)
    id_to_tok: list[str] = [""] * vocab_size
    for tok, tid in vocab.items():
        if 0 <= tid < vocab_size:
            id_to_tok[tid] = tok
            if _is_eligible_vocab_token(tok, tid, special_ids):
                eligible_mask[tid] = True

    cdir = Path(curated_dir)
    manifest = load_curated_manifest(cdir)
    doc_counts = np.zeros(vocab_size, dtype=np.int64)
    etype_counts: dict[str, np.ndarray] = {}
    etype_docs: dict[str, int] = {}
    n_docs = 0
    t0 = time.time()

    for shard in manifest["sentence_shards"]:
        tbl = pq.read_table(cdir / shard, columns=["text", "event_type"])
        texts = tbl.column("text").to_pylist()
        etypes = tbl.column("event_type").to_pylist()
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_et = etypes[start : start + batch_size]
            enc = tokenizer(
                batch,
                add_special_tokens=False,
                truncation=True,
                max_length=128,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for ids, et in zip(enc["input_ids"], batch_et):
                et_arr = etype_counts.get(et)
                if et_arr is None:
                    et_arr = np.zeros(vocab_size, dtype=np.int64)
                    etype_counts[et] = et_arr
                    etype_docs[et] = 0
                etype_docs[et] += 1
                for tid in set(ids):
                    if 0 <= tid < vocab_size and eligible_mask[tid]:
                        doc_counts[tid] += 1
                        et_arr[tid] += 1
            n_docs += len(batch)

    dfs = doc_counts.astype(np.float64) / float(max(n_docs, 1))
    max_et_df = np.zeros(vocab_size, dtype=np.float64)
    for et, et_arr in etype_counts.items():
        et_df = et_arr.astype(np.float64) / float(max(etype_docs[et], 1))
        max_et_df = np.maximum(max_et_df, et_df)

    cands = [
        tid
        for tid in range(vocab_size)
        if eligible_mask[tid]
        and float(max_et_df[tid]) >= float(df_min)
        and float(dfs[tid]) <= float(df_max)
    ]
    # Deterministic balanced ranking: highest max_{event_type} df within [df_min, df_max]
    cands.sort(key=lambda tid: (-round(float(max_et_df[tid]), 10), -int(doc_counts[tid]), id_to_tok[tid], tid))
    kept = cands[: int(max_vocab)]
    kept.sort(key=lambda tid: (id_to_tok[tid], tid))

    terms = [id_to_tok[tid] for tid in kept]
    kept_counts = [int(doc_counts[tid]) for tid in kept]
    kept_dfs = [round(float(dfs[tid]), 8) for tid in kept]
    kept_max_et_dfs = [round(float(max_et_df[tid]), 8) for tid in kept]
    sha_payload = "\n".join(f"{tid}:{tok}" for tid, tok in zip(kept, terms)).encode("utf-8")
    vocab_sha256 = hashlib.sha256(sha_payload).hexdigest()

    payload: dict[str, Any] = {
        "version": 2,
        "base_model": str(base_model),
        "corpus_signature": manifest.get("signature", ""),
        "n_docs": int(n_docs),
        "n_eligible_syntactic": int(np.sum(eligible_mask)),
        "n_candidates_df": int(len(cands)),
        "max_vocab": int(max_vocab),
        "df_min": float(df_min),
        "df_max": float(df_max),
        "vocab_size": int(len(kept)),
        "vocab_sha256": vocab_sha256,
        "vocab_token_ids": kept,
        "vocab_terms": terms,
        "doc_counts": kept_counts,
        "dfs": kept_dfs,
        "max_event_type_dfs": kept_max_et_dfs,
    }
    tmp_p = out_p.with_suffix(".tmp.json")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    LOGGER.info(
        "Built pruned vocab at %s: %d terms (from %d syntactic / %d DF-filtered) in %.1fs (sha=%s)",
        out_p,
        len(kept),
        int(np.sum(eligible_mask)),
        len(cands),
        time.time() - t0,
        vocab_sha256[:12],
    )
    return payload


# ---------------------------------------------------------------------------
# Component 1.5: 2-GPU google/embeddinggemma-biomed Text-Only Teacher Precompute
# ---------------------------------------------------------------------------


def precompute_teacher_embeddings(
    *,
    curated_dir: str = DEFAULT_CURATED_DIR,
    work_dir: str = DEFAULT_WORK_DIR,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    prompt_name: str = DEFAULT_TEACHER_PROMPT_NAME,
    batch_size: int = 1024,
    max_length: int = 128,
    overwrite: bool = False,
) -> Path:
    """Precompute 2M L2-normalized text-only teacher embeddings across 1..N GPUs."""
    from sentence_transformers import SentenceTransformer

    rank, world_size, local_rank, dev = _init_dist()
    wdir = Path(work_dir)
    if _is_main(rank):
        wdir.mkdir(parents=True, exist_ok=True)
    _barrier(world_size)

    out_npy = wdir / "teacher_embeddinggemma_biomed_fp16.npy"
    meta_json = wdir / "teacher_meta.json"
    manifest = load_curated_manifest(curated_dir)
    expected_n = int(manifest["num_sentences_actual"])

    if (not overwrite) and out_npy.exists() and meta_json.exists():
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            arr = np.load(out_npy, mmap_mode="r")
            if (
                meta.get("teacher_model") == teacher_model
                and meta.get("prompt_name") == prompt_name
                and meta.get("corpus_signature") == manifest.get("signature")
                and int(meta.get("max_length", -1)) == int(max_length)
                and arr.shape[0] == expected_n
            ):
                if _is_main(rank):
                    LOGGER.info("Reusing cached teacher embeddings at %s %s", out_npy, arr.shape)
                return out_npy
        except Exception as exc:
            if _is_main(rank):
                LOGGER.warning("Ignoring stale teacher cache (%s); recomputing.", exc)

    # Ensure rank 0 populates HF cache first to avoid concurrent download races
    if _is_main(rank):
        LOGGER.info("Loading text-only teacher %s on %s (prompt=%s)...", teacher_model, dev, prompt_name)
        teacher = SentenceTransformer(
            teacher_model,
            device=str(dev),
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
    _barrier(world_size)
    if not _is_main(rank):
        teacher = SentenceTransformer(
            teacher_model,
            device=str(dev),
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
    teacher.max_seq_length = int(max_length)
    teacher.eval()

    # Load all texts (read-only) and shard contiguously across ranks
    cdir = Path(curated_dir)
    all_texts: list[str] = []
    for shard in manifest["sentence_shards"]:
        all_texts.extend(pq.read_table(cdir / shard, columns=["text"]).column("text").to_pylist())
    n_total = len(all_texts)
    assert n_total == expected_n, f"Sentence count mismatch: {n_total} vs {expected_n}"

    chunk_sz = (n_total + world_size - 1) // world_size
    start = rank * chunk_sz
    end = min(n_total, start + chunk_sz)
    my_texts = all_texts[start:end]
    del all_texts

    # Length-sort locally for minimal padding waste, then scatter back to original order
    t0 = time.time()
    n_local = len(my_texts)
    order = np.argsort(np.fromiter((len(s) for s in my_texts), dtype=np.int32, count=n_local), kind="mergesort")
    sorted_texts = [my_texts[int(i)] for i in order]

    # Probe dim
    with torch.inference_mode():
        probe = teacher.encode(
            sorted_texts[:2],
            prompt_name=prompt_name,
            batch_size=2,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    dim = int(probe.shape[1])
    shard_out = np.zeros((n_local, dim), dtype=np.float16)

    super_chunk = max(batch_size * 16, 16384)
    with torch.inference_mode():
        for off in range(0, n_local, super_chunk):
            hi = min(n_local, off + super_chunk)
            embs = teacher.encode(
                sorted_texts[off:hi],
                prompt_name=prompt_name,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            embs_f32 = np.asarray(embs, dtype=np.float32)
            norms = np.linalg.norm(embs_f32, axis=1, keepdims=True)
            embs_f32 = embs_f32 / np.maximum(norms, 1e-12)
            orig_idx = order[off:hi]
            shard_out[orig_idx] = embs_f32.astype(np.float16)
            if _is_main(rank) and ((off // super_chunk) % 8 == 0 or hi == n_local):
                el = time.time() - t0
                rate = hi / max(el, 1e-6)
                LOGGER.info(
                    "[rank 0] teacher precompute %d/%d (%.1f%%) | %.0f sent/s | elapsed %.1fs",
                    hi,
                    n_local,
                    100.0 * hi / max(n_local, 1),
                    rate,
                    el,
                )

    shard_path = wdir / f"_teacher_shard_r{rank}.npy"
    np.save(shard_path, shard_out)
    del shard_out, sorted_texts, my_texts
    _barrier(world_size)

    if _is_main(rank):
        t_merge = time.time()
        # Pass 1: compute exact 2M-sentence corpus mean vector (removes embeddinggemma's ~0.81 cone
        # offset so unrelated clinical sentences have ~0.0 centered cosine instead of ~0.81!).
        mean_acc = np.zeros(dim, dtype=np.float64)
        total_check = 0
        for r in range(world_size):
            sp = wdir / f"_teacher_shard_r{r}.npy"
            part = np.load(sp, mmap_mode="r")
            for off in range(0, int(part.shape[0]), 65536):
                blk = np.asarray(part[off : off + 65536], dtype=np.float64)
                mean_acc += blk.sum(axis=0)
                total_check += int(blk.shape[0])
            del part
        assert total_check == n_total
        mu_corpus = (mean_acc / float(n_total)).astype(np.float32)
        np.save(wdir / "teacher_corpus_mean_f32.npy", mu_corpus)

        # Pass 2: center by exact 2M mean, re-normalize to unit sphere, write final fp16 memmap
        tmp_npy = wdir / "teacher_embeddinggemma_biomed_fp16.tmp.npy"
        full_mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float16, shape=(n_total, dim))
        cursor = 0
        for r in range(world_size):
            sp = wdir / f"_teacher_shard_r{r}.npy"
            part = np.load(sp, mmap_mode="r")
            sz = int(part.shape[0])
            for off in range(0, sz, 65536):
                hi = min(sz, off + 65536)
                blk = np.asarray(part[off:hi], dtype=np.float32) - mu_corpus[None, :]
                norms = np.linalg.norm(blk, axis=1, keepdims=True)
                blk = blk / np.maximum(norms, 1e-12)
                full_mm[cursor + off : cursor + hi] = blk.astype(np.float16)
            cursor += sz
            del part
            sp.unlink(missing_ok=True)
        assert cursor == n_total
        full_mm.flush()
        del full_mm
        os.replace(tmp_npy, out_npy)

        # Automated pre-train sanity verification (on centered isotropic teacher space)
        ver = np.load(out_npy, mmap_mode="r")
        sample_idx = np.linspace(0, n_total - 1, num=min(4096, n_total), dtype=np.int64)
        sample = np.asarray(ver[sample_idx], dtype=np.float32)
        n_bad = int(np.sum(~np.isfinite(sample)))
        snorms = np.linalg.norm(sample, axis=1)
        S_sub = sample[:512] @ sample[:512].T
        off_sub = S_sub[~np.eye(min(512, len(sample)), dtype=bool)]

        diag_texts = [
            "Patient had two falls at home last month and uses a walker.",
            "Recurrent falling episodes with impaired mobility requiring assistive device.",
            "Patient denies any falls or gait instability.",
            "Hemoglobin 10.4 g/dL, platelets 142 K/uL.",
        ]
        with torch.inference_mode():
            de = teacher.encode(
                diag_texts,
                prompt_name=prompt_name,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        de_c = np.asarray(de, dtype=np.float32) - mu_corpus[None, :]
        de_c = de_c / np.maximum(np.linalg.norm(de_c, axis=1, keepdims=True), 1e-12)
        ds = de_c @ de_c.T
        meta = {
            "teacher_model": teacher_model,
            "prompt_name": prompt_name,
            "corpus_centered": True,
            "corpus_signature": manifest.get("signature", ""),
            "shape": [int(n_total), int(dim)],
            "dtype": "float16",
            "n_nonfinite_sample": n_bad,
            "norm_min": float(np.min(snorms)),
            "norm_mean": float(np.mean(snorms)),
            "norm_max": float(np.max(snorms)),
            "offdiag_mean": float(off_sub.mean()),
            "offdiag_std": float(off_sub.std()),
            "diag_cos_synonym": float(ds[0, 1]),
            "diag_cos_negated": float(ds[0, 2]),
            "diag_cos_unrelated": float(ds[0, 3]),
            "elapsed_s": float(time.time() - t0),
        }
        meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        LOGGER.info(
            "Saved centered teacher memmap %s shape=%s (merge %.1fs, total %.1fs) | "
            "offdiag=%.4f+/-%.4f | diag cos syn=%.4f neg=%.4f unrel=%.4f",
            out_npy,
            (n_total, dim),
            time.time() - t_merge,
            time.time() - t0,
            meta["offdiag_mean"],
            meta["offdiag_std"],
            meta["diag_cos_synonym"],
            meta["diag_cos_negated"],
            meta["diag_cos_unrelated"],
        )
        if n_bad > 0:
            raise RuntimeError(f"Detected {n_bad} non-finite values in teacher embeddings!")

    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _barrier(world_size)
    return out_npy


# ---------------------------------------------------------------------------
# Component 2: Dual-Channel Pruned-Vocab BiomedClinicalSpladeModel
# ---------------------------------------------------------------------------


class BiomedClinicalSpladeModel(nn.Module):
    """BiomedBERT-base (12L/768d) + pretrained pruned MLM head + contextual polarity gate."""

    def __init__(
        self,
        *,
        bert: BertModel,
        mlm_transform: nn.Module,
        pruned_token_ids: Sequence[int],
        splade_bias_init: torch.Tensor,
        full_mlm_bias_init: torch.Tensor | None = None,
        cls_token_id: int = 2,
        sep_token_id: int = 3,
        pad_token_id: int = 0,
        mask_token_id: int = 4,
        dropout: float = 0.1,
        n_channels: int = 2,
    ) -> None:
        super().__init__()
        if int(n_channels) not in (2, 3):
            raise ValueError(f"n_channels must be 2 or 3, got {n_channels}")
        self.bert = bert
        self.mlm_transform = mlm_transform
        self.register_buffer(
            "pruned_token_ids",
            torch.tensor(list(pruned_token_ids), dtype=torch.long),
            persistent=True,
        )
        self.splade_bias = nn.Parameter(splade_bias_init.detach().float().clone())
        self.full_mlm_bias: nn.Parameter | None = (
            nn.Parameter(full_mlm_bias_init.detach().float().clone())
            if full_mlm_bias_init is not None
            else None
        )
        hidden_size = int(bert.config.hidden_size)
        self.polarity_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 3),
        )
        self.cls_token_id = int(cls_token_id)
        self.sep_token_id = int(sep_token_id)
        self.pad_token_id = int(pad_token_id)
        self.mask_token_id = int(mask_token_id)
        self.pruned_vocab_size = int(len(pruned_token_ids))
        self.n_channels = int(n_channels)

    @classmethod
    def from_pretrained_base(
        cls,
        base_model: str,
        pruned_token_ids: Sequence[int],
        tokenizer: PreTrainedTokenizerBase,
        *,
        local_files_only: bool = True,
        n_channels: int = 2,
    ) -> BiomedClinicalSpladeModel:
        base_mlm = BertForMaskedLM.from_pretrained(base_model, local_files_only=local_files_only)
        bert = base_mlm.bert
        mlm_transform = base_mlm.cls.predictions.transform
        full_bias = base_mlm.cls.predictions.bias.detach().float().clone()
        idx_t = torch.tensor(list(pruned_token_ids), dtype=torch.long)
        splade_bias = full_bias[idx_t].clone()
        return cls(
            bert=bert,
            mlm_transform=mlm_transform,
            pruned_token_ids=pruned_token_ids,
            splade_bias_init=splade_bias,
            full_mlm_bias_init=full_bias,
            cls_token_id=int(tokenizer.cls_token_id or 2),
            sep_token_id=int(tokenizer.sep_token_id or 3),
            pad_token_id=int(tokenizer.pad_token_id or 0),
            mask_token_id=int(tokenizer.mask_token_id or 4),
            dropout=float(getattr(bert.config, "hidden_dropout_prob", 0.1)),
            n_channels=int(n_channels),
        )

    def _content_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        exclude_mask_token: bool = False,
    ) -> torch.Tensor:
        m = (
            (attention_mask > 0)
            & (input_ids != self.cls_token_id)
            & (input_ids != self.sep_token_id)
            & (input_ids != self.pad_token_id)
        )
        if exclude_mask_token:
            m = m & (input_ids != self.mask_token_id)
        # Fallback to attention_mask if a degenerate sequence had only special tokens
        empty_rows = m.sum(dim=1) == 0
        if bool(empty_rows.any().item()):
            m = torch.where(empty_rows.unsqueeze(1), attention_mask > 0, m)
        return m

    def encode_splade_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        exclude_mask_token: bool = False,
        pool_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute token-level sparse activations, polarity gates, and channel max pools.

        When ``pool_mask`` ``(B, L)`` is supplied, BERT self-attention still attends across the
        full ``attention_mask`` while max-pooling aggregates only interior tokens where
        ``content_mask & (pool_mask > 0)`` (eliminating chunk-boundary truncation artifacts).
        """
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        trans = self.mlm_transform(hidden)
        w_sub = self.bert.embeddings.word_embeddings.weight.index_select(0, self.pruned_token_ids)
        logits = F.linear(trans, w_sub, self.splade_bias.to(dtype=trans.dtype)).float()
        pol_logits_tok = self.polarity_head(hidden).float()  # (B, L, 3)

        cmask = self._content_mask(
            input_ids, attention_mask, exclude_mask_token=exclude_mask_token
        )
        if pool_mask is not None:
            pm = cmask & (pool_mask.to(device=cmask.device) > 0)
            empty_pm = pm.sum(dim=1) == 0
            if bool(empty_pm.any().item()):
                pm = torch.where(empty_pm.unsqueeze(1), cmask, pm)
            pool_f = pm.unsqueeze(-1).float()
        else:
            pool_f = cmask.unsqueeze(-1).float()
        cmask_f = cmask.unsqueeze(-1).float()  # (B, L, 1)

        act_tok = torch.log1p(F.relu(logits)) * pool_f  # (B, L, V_p)
        pol_probs = F.softmax(pol_logits_tok, dim=-1)
        g_aff = pol_probs[..., 0:1]          # (B, L, 1)
        if self.n_channels == 3:
            g_neg = pol_probs[..., 1:2]      # (B, L, 1) strictly negated
            g_unc = pol_probs[..., 2:3]      # (B, L, 1) strictly uncertain / conditional
            z_aff = (g_aff * act_tok).max(dim=1).values  # (B, V_p)
            z_neg = (g_neg * act_tok).max(dim=1).values  # (B, V_p)
            z_unc = (g_unc * act_tok).max(dim=1).values  # (B, V_p)
            z_full = torch.cat([z_aff, z_neg, z_unc], dim=-1)  # (B, 3*V_p)
        else:
            g_neg = 1.0 - g_aff              # (B, L, 1) v1 legacy merged neg+unc
            g_unc = None
            z_aff = (g_aff * act_tok).max(dim=1).values  # (B, V_p)
            z_neg = (g_neg * act_tok).max(dim=1).values  # (B, V_p)
            z_unc = None
            z_full = torch.cat([z_aff, z_neg], dim=-1)   # (B, 2*V_p)

        denom = cmask_f.sum(dim=1).clamp_min(1.0)
        pol_logits_sent = (pol_logits_tok * cmask_f).sum(dim=1) / denom  # (B, 3)
        h_mean = (hidden.float() * cmask_f).sum(dim=1) / denom           # (B, H)

        out_dict: dict[str, torch.Tensor] = {
            "hidden": hidden,
            "h_mean": h_mean,
            "act_tok": act_tok,
            "g_aff": g_aff,
            "g_neg": g_neg,
            "z_aff": z_aff,
            "z_neg": z_neg,
            "z_full": z_full,
            "pol_logits_tok": pol_logits_tok,
            "pol_logits_sent": pol_logits_sent,
            "content_mask": cmask,
        }
        if g_unc is not None and z_unc is not None:
            out_dict["g_unc"] = g_unc
            out_dict["z_unc"] = z_unc
        return out_dict

    def compute_mlm_loss(
        self,
        mlm_input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mlm_labels: torch.Tensor,
    ) -> torch.Tensor:
        masked_pos = mlm_labels != -100
        if not bool(masked_pos.any().item()):
            return self.splade_bias.new_tensor(0.0, dtype=torch.float32)
        hidden = self.bert(input_ids=mlm_input_ids, attention_mask=attention_mask).last_hidden_state
        sel_h = hidden[masked_pos]
        trans = self.mlm_transform(sel_h)
        w_full = self.bert.embeddings.word_embeddings.weight
        b_full = self.full_mlm_bias.to(dtype=trans.dtype) if self.full_mlm_bias is not None else None
        logits = F.linear(trans, w_full, b_full).float()
        return F.cross_entropy(logits, mlm_labels[masked_pos])

    def forward(
        self,
        mode: str = "encode",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor] | torch.Tensor:
        """Unified DDP-safe dispatch for encode, mlm, and training steps."""
        if mode == "encode":
            return self.encode_splade_tokens(
                kwargs["input_ids"],
                kwargs["attention_mask"],
                exclude_mask_token=bool(kwargs.get("exclude_mask_token", False)),
            )
        if mode == "mlm":
            return self.compute_mlm_loss(
                kwargs["mlm_input_ids"],
                kwargs["attention_mask"],
                kwargs["mlm_labels"],
            )
        raise ValueError(f"Unsupported forward mode={mode!r}")


# ---------------------------------------------------------------------------
# Checkpoint save & offline loader (100% AutoModel & SPLADE compatible)
# ---------------------------------------------------------------------------


def save_clinical_splade_checkpoint(
    model: BiomedClinicalSpladeModel,
    tokenizer: PreTrainedTokenizerBase,
    vocab_payload: dict[str, Any],
    cfg: ClinicalSpladeConfig,
    output_dir: str | Path,
    extra_summary: dict[str, Any] | None = None,
) -> Path:
    """Save HF BertModel + AutoTokenizer + lightweight splade_head.safetensors + vocab JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Standard HuggingFace BertModel + Tokenizer (loads cleanly via AutoModel.from_pretrained)
    model.bert.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    # 2. Lightweight Clinical SPLADE head sidecar (~2.5 MB)
    head_tensors: dict[str, torch.Tensor] = {
        "splade_bias": model.splade_bias.detach().float().cpu().contiguous(),
    }
    for k, v in model.mlm_transform.state_dict().items():
        head_tensors[f"mlm_transform.{k}"] = v.detach().float().cpu().contiguous()
    for k, v in model.polarity_head.state_dict().items():
        head_tensors[f"polarity_head.{k}"] = v.detach().float().cpu().contiguous()
    safetensors_save_file(head_tensors, str(out / "splade_head.safetensors"))

    # 3. Immutable vocabulary + SPLADE metadata
    (out / "pruned_vocab.json").write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
    channels = ["aff", "neg", "unc"] if model.n_channels == 3 else ["aff", "neg"]
    splade_cfg = {
        "architecture": "BiomedClinicalSpladeModel",
        "version": 2 if model.n_channels == 3 else 1,
        "base_model": cfg.base_model,
        "teacher_model": cfg.teacher_model,
        "teacher_prompt_name": cfg.teacher_prompt_name,
        "dual_channel": model.n_channels == 2,
        "n_channels": int(model.n_channels),
        "channels": channels,
        "pruned_vocab_size": int(vocab_payload["vocab_size"]),
        "total_sparse_dim": int(model.n_channels * int(vocab_payload["vocab_size"])),
        "vocab_sha256": str(vocab_payload["vocab_sha256"]),
        "cls_token_id": int(model.cls_token_id),
        "sep_token_id": int(model.sep_token_id),
        "pad_token_id": int(model.pad_token_id),
        "mask_token_id": int(model.mask_token_id),
        "hidden_size": int(model.bert.config.hidden_size),
        "num_hidden_layers": int(model.bert.config.num_hidden_layers),
        "train_config": asdict(cfg),
    }
    (out / "splade_config.json").write_text(json.dumps(splade_cfg, indent=2), encoding="utf-8")
    if extra_summary is not None:
        (out / "train_summary.json").write_text(json.dumps(extra_summary, indent=2), encoding="utf-8")
    return out


def is_clinical_splade_checkpoint(model_dir: str | Path) -> bool:
    p = Path(model_dir)
    return (
        p.is_dir()
        and (p / "splade_config.json").is_file()
        and (p / "splade_head.safetensors").is_file()
        and (p / "pruned_vocab.json").is_file()
    )


def load_clinical_splade_checkpoint(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    local_files_only: bool = True,
) -> tuple[BiomedClinicalSpladeModel, PreTrainedTokenizerBase, dict[str, Any], dict[str, Any]]:
    """Load a saved Clinical SPLADE checkpoint strictly offline."""
    p = Path(model_dir)
    splade_cfg = json.loads((p / "splade_config.json").read_text(encoding="utf-8"))
    vocab_payload = json.loads((p / "pruned_vocab.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(p), local_files_only=local_files_only, use_fast=True)

    load_kw: dict[str, Any] = {"local_files_only": local_files_only, "add_pooling_layer": False}
    if dtype is not None and dtype != torch.float32:
        load_kw["dtype"] = dtype
    try:
        bert = BertModel.from_pretrained(str(p), **load_kw)
    except TypeError:
        if "dtype" in load_kw:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
        bert = BertModel.from_pretrained(str(p), **load_kw)

    from transformers.models.bert.modeling_bert import BertPredictionHeadTransform

    mlm_transform = BertPredictionHeadTransform(bert.config)
    head_sd = safetensors_load_file(str(p / "splade_head.safetensors"))
    mt_sd = {k[len("mlm_transform.") :]: v for k, v in head_sd.items() if k.startswith("mlm_transform.")}
    pol_sd = {k[len("polarity_head.") :]: v for k, v in head_sd.items() if k.startswith("polarity_head.")}
    mlm_transform.load_state_dict(mt_sd, strict=True)

    n_ch = int(splade_cfg.get("n_channels", len(splade_cfg.get("channels", ["aff", "neg"]))))
    model = BiomedClinicalSpladeModel(
        bert=bert,
        mlm_transform=mlm_transform,
        pruned_token_ids=vocab_payload["vocab_token_ids"],
        splade_bias_init=head_sd["splade_bias"],
        full_mlm_bias_init=None,
        cls_token_id=int(splade_cfg["cls_token_id"]),
        sep_token_id=int(splade_cfg["sep_token_id"]),
        pad_token_id=int(splade_cfg["pad_token_id"]),
        mask_token_id=int(splade_cfg["mask_token_id"]),
        dropout=float(getattr(bert.config, "hidden_dropout_prob", 0.1)),
        n_channels=n_ch,
    )
    model.polarity_head.load_state_dict(pol_sd, strict=True)
    if dtype is not None:
        model.to(device=device, dtype=dtype)
        # Keep splade_bias in float32 for clean log1p(relu) stability
        model.splade_bias.data = model.splade_bias.data.float()
    else:
        model.to(device=device)
    model.eval()
    return model, tokenizer, vocab_payload, splade_cfg


# ---------------------------------------------------------------------------
# Datasets & Collators
# ---------------------------------------------------------------------------


class _SpladeSentenceDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        polarities: np.ndarray,
        flips: Sequence[str],
        teacher_embs: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.texts = texts
        self.polarities = polarities
        self.flips = flips
        self.teacher_embs = teacher_embs
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> tuple[str, int, str, np.ndarray]:
        row = int(self.indices[idx])
        emb = np.asarray(self.teacher_embs[row], dtype=np.float32)
        return self.texts[row], int(self.polarities[row]), self.flips[row], emb


class _SpladeWindowDataset(Dataset):
    def __init__(self, windows: Sequence[str], indices: np.ndarray) -> None:
        self.windows = windows
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> str:
        return self.windows[int(self.indices[idx])]


def _make_sentence_collator(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    mlm_probability: float,
):
    vocab_size = len(tokenizer)
    mask_id = int(tokenizer.mask_token_id)

    def collate(batch: list[tuple[str, int, str, np.ndarray]]) -> dict[str, torch.Tensor]:
        texts = [b[0] for b in batch]
        polarities = torch.tensor([b[1] for b in batch], dtype=torch.long)
        teacher_embs = torch.from_numpy(np.stack([b[3] for b in batch], axis=0))

        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        mlm_ids, mlm_labels = mask_tokens_bert(
            enc["input_ids"],
            enc["attention_mask"],
            enc["special_tokens_mask"],
            vocab_size=vocab_size,
            mask_token_id=mask_id,
            mlm_probability=mlm_probability,
        )

        flip_idx: list[int] = []
        flip_texts: list[str] = []
        for i, b in enumerate(batch):
            if b[2]:
                flip_idx.append(i)
                flip_texts.append(b[2])

        out: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "mlm_input_ids": mlm_ids,
            "mlm_labels": mlm_labels,
            "polarities": polarities,
            "teacher_embs": teacher_embs,
            "flip_indices": torch.tensor(flip_idx, dtype=torch.long),
        }
        if flip_texts:
            f_enc = tokenizer(
                flip_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out["flip_input_ids"] = f_enc["input_ids"]
            out["flip_attention_mask"] = f_enc["attention_mask"]
        return out

    return collate


def _make_window_collator(
    tokenizer: PreTrainedTokenizerBase,
    window_max_length: int,
    sentence_max_length: int,
    max_sentences_per_window: int,
):
    def collate(raw_windows: list[str]) -> dict[str, Any]:
        # Truncate each window cleanly to window_max_length tokens first, then decode exact window
        # substring so sentence splitting only sees sentences actually inside the 256-tok window!
        w_enc = tokenizer(
            raw_windows,
            padding=True,
            truncation=True,
            max_length=window_max_length,
            return_tensors="pt",
        )
        decoded_windows = tokenizer.batch_decode(w_enc["input_ids"], skip_special_tokens=True)
        sent_texts: list[str] = []
        sent_owner: list[int] = []
        for wi, wtxt in enumerate(decoded_windows):
            pieces = split_clinical_sentences(wtxt)
            if not pieces:
                pieces = [wtxt.strip()] if wtxt.strip() else ["clinical note"]
            if len(pieces) > max_sentences_per_window:
                # Deterministic evenly spaced selection spanning the entire window
                idxs = np.linspace(0, len(pieces) - 1, num=max_sentences_per_window, dtype=np.int64)
                pieces = [pieces[int(j)] for j in idxs]
            for sp in pieces:
                sent_texts.append(sp)
                sent_owner.append(wi)

        s_enc = tokenizer(
            sent_texts,
            padding=True,
            truncation=True,
            max_length=sentence_max_length,
            return_tensors="pt",
        )
        return {
            "win_input_ids": w_enc["input_ids"],
            "win_attention_mask": w_enc["attention_mask"],
            "sent_input_ids": s_enc["input_ids"],
            "sent_attention_mask": s_enc["attention_mask"],
            "sent_owner": torch.tensor(sent_owner, dtype=torch.long),
            "n_windows": len(raw_windows),
        }

    return collate


# ---------------------------------------------------------------------------
# Losses (Polarity-Masked Relational + Dual-Channel Swap + FLOPS + Window Max)
# ---------------------------------------------------------------------------


def _flops_global_loss(z_full: torch.Tensor, world_size: int) -> torch.Tensor:
    """Exact global-batch FLOPS regularizer (tiny 40 KB all-reduce across DDP ranks)."""
    z_mean_local = z_full.mean(dim=0)
    if world_size > 1 and dist.is_initialized():
        z_mean_global = z_mean_local.detach().clone()
        dist.all_reduce(z_mean_global, op=dist.ReduceOp.SUM)
        z_mean_global.div_(float(world_size))
        z_mean_eff = z_mean_local + (z_mean_global - z_mean_local).detach()
    else:
        z_mean_eff = z_mean_local
    return (z_mean_eff * z_mean_eff).sum()


def _polarity_loss_sent_and_tok(
    pol_logits_sent: torch.Tensor,
    pol_logits_tok: torch.Tensor,
    content_mask: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    loss_sent = F.cross_entropy(pol_logits_sent, targets)
    bsz, seq_len, _ = pol_logits_tok.shape
    tok_targets = targets.unsqueeze(1).expand(bsz, seq_len)
    flat_mask = content_mask.reshape(-1)
    if bool(flat_mask.any().item()):
        loss_tok = F.cross_entropy(
            pol_logits_tok.reshape(-1, 3)[flat_mask],
            tok_targets.reshape(-1)[flat_mask],
        )
        return 0.5 * (loss_sent + loss_tok)
    return loss_sent


def compute_sentence_step(
    ddp_model: nn.Module,
    batch: dict[str, torch.Tensor],
    cfg: ClinicalSpladeConfig,
    *,
    flops_weight: float,
    world_size: int,
    amp_dtype: torch.dtype,
    use_cuda: bool,
) -> dict[str, torch.Tensor]:
    """Compute full dual-channel Clinical SPLADE sentence-batch objective."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    polarities = batch["polarities"]
    teacher_embs = F.normalize(batch["teacher_embs"].float(), p=2, dim=-1, eps=1e-6)
    bsz = int(input_ids.shape[0])

    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
        out = ddp_model(mode="encode", input_ids=input_ids, attention_mask=attention_mask)

    z_aff = out["z_aff"].float()
    z_neg = out["z_neg"].float()
    z_full = out["z_full"].float()
    h_mean = out["h_mean"].float()
    z_norm = F.normalize(z_full, p=2, dim=-1, eps=1e-6)
    h_norm = F.normalize(h_mean, p=2, dim=-1, eps=1e-6)

    # 1. Polarity-masked teacher relational MSE (ReLU-clamped to match nonnegative SPLADE cosine
    #    range [0, 1] so unrelated sentences stay orthogonal at 0.0!) + sharp softmax KL
    S_tea = teacher_embs @ teacher_embs.T
    S_tea_pos = F.relu(S_tea)
    S_stu = z_norm @ z_norm.T
    S_hid = h_norm @ h_norm.T

    eye_mask = torch.eye(bsz, device=z_full.device, dtype=torch.bool)
    opp_pol = (
        ((polarities.unsqueeze(1) == POLARITY_AFFIRMED) & (polarities.unsqueeze(0) == POLARITY_NEGATED))
        | ((polarities.unsqueeze(1) == POLARITY_NEGATED) & (polarities.unsqueeze(0) == POLARITY_AFFIRMED))
    )
    pol_conflict = opp_pol & (S_tea > cfg.polarity_mask_tea_thresh)
    valid_pair = (~eye_mask) & (~pol_conflict)
    valid_f = valid_pair.float()
    denom_pairs = valid_f.sum().clamp_min(1.0)

    rel_loss = (((S_stu - S_tea_pos) ** 2) * valid_f).sum() / denom_pairs
    dense_aux_loss = (((S_hid - S_tea) ** 2) * valid_f).sum() / denom_pairs

    neg_inf = torch.tensor(-1e4, device=z_full.device, dtype=torch.float32)
    tea_logits = torch.where(valid_pair, S_tea / cfg.kl_temp, neg_inf)
    stu_logits = torch.where(valid_pair, S_stu / cfg.kl_temp, neg_inf)
    has_valid_row = valid_pair.any(dim=1)
    if bool(has_valid_row.any().item()):
        p_tea = F.softmax(tea_logits[has_valid_row], dim=-1)
        log_p_stu = F.log_softmax(stu_logits[has_valid_row], dim=-1)
        kl_loss = F.kl_div(log_p_stu, p_tea, reduction="batchmean")
    else:
        kl_loss = z_full.new_tensor(0.0)

    # 2. Polarity supervision (sentence + per-token) + negation-flip repulsion & channel swap
    pol_loss = _polarity_loss_sent_and_tok(
        out["pol_logits_sent"], out["pol_logits_tok"], out["content_mask"], polarities
    )

    flip_idx = batch["flip_indices"]
    neg_loss = z_full.new_tensor(0.0)
    swap_loss = z_full.new_tensor(0.0)
    neg_flip_cos_mean = z_full.new_tensor(0.0)

    if flip_idx.numel() > 0 and "flip_input_ids" in batch:
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
        ):
            out_f = ddp_model(
                mode="encode",
                input_ids=batch["flip_input_ids"],
                attention_mask=batch["flip_attention_mask"],
            )
        zf_aff = out_f["z_aff"].float()
        zf_neg = out_f["z_neg"].float()
        zf_full = out_f["z_full"].float()
        zf_norm = F.normalize(zf_full, p=2, dim=-1, eps=1e-6)

        cos_flip = (z_norm[flip_idx] * zf_norm).sum(dim=-1)
        neg_flip_cos_mean = cos_flip.detach().mean()
        neg_loss = F.relu(cos_flip - cfg.neg_margin).mean()

        # Flipped sentences have inverted binary polarity (0 <-> 1)
        orig_pol_f = polarities[flip_idx]
        flip_targets = (1 - orig_pol_f).clamp(0, 1)
        pol_loss_flip = _polarity_loss_sent_and_tok(
            out_f["pol_logits_sent"], out_f["pol_logits_tok"], out_f["content_mask"], flip_targets
        )
        pol_loss = 0.5 * (pol_loss + pol_loss_flip)

        # Dual-channel swap alignment: z+(aff) <-> z-(neg) in both directions
        is_orig_aff = orig_pol_f == POLARITY_AFFIRMED
        is_orig_neg = orig_pol_f == POLARITY_NEGATED
        swap_terms: list[torch.Tensor] = []

        if bool(is_orig_aff.any().item()):
            a_o = F.normalize(z_aff[flip_idx][is_orig_aff], p=2, dim=-1, eps=1e-6)
            n_f = F.normalize(zf_neg[is_orig_aff], p=2, dim=-1, eps=1e-6)
            swap_terms.append((1.0 - (a_o * n_f.detach()).sum(dim=-1)).mean())
            swap_terms.append((1.0 - (n_f * a_o.detach()).sum(dim=-1)).mean())
            # Suppress affirmed leakage on the negated flipped sentence
            leak_f = zf_aff[is_orig_aff].sum(dim=-1) / (
                zf_aff[is_orig_aff].sum(dim=-1) + zf_neg[is_orig_aff].sum(dim=-1) + 1e-4
            )
            swap_terms.append(0.5 * leak_f.mean())

        if bool(is_orig_neg.any().item()):
            n_o = F.normalize(z_neg[flip_idx][is_orig_neg], p=2, dim=-1, eps=1e-6)
            a_f = F.normalize(zf_aff[is_orig_neg], p=2, dim=-1, eps=1e-6)
            swap_terms.append((1.0 - (n_o * a_f.detach()).sum(dim=-1)).mean())
            swap_terms.append((1.0 - (a_f * n_o.detach()).sum(dim=-1)).mean())
            # Suppress affirmed leakage on the negated original sentence
            leak_o = z_aff[flip_idx][is_orig_neg].sum(dim=-1) / (
                z_aff[flip_idx][is_orig_neg].sum(dim=-1) + z_neg[flip_idx][is_orig_neg].sum(dim=-1) + 1e-4
            )
            swap_terms.append(0.5 * leak_o.mean())

        if swap_terms:
            swap_loss = sum(swap_terms) / float(len(swap_terms))

    # Also penalize affirmed leakage on all negated sentences in the batch
    neg_mask = polarities == POLARITY_NEGATED
    if bool(neg_mask.any().item()):
        neg_leak_ratio = (
            z_aff[neg_mask].sum(dim=-1)
            / (z_aff[neg_mask].sum(dim=-1) + z_neg[neg_mask].sum(dim=-1) + 1e-4)
        ).mean()
        swap_loss = swap_loss + 0.25 * neg_leak_ratio
    else:
        neg_leak_ratio = z_full.new_tensor(0.0)

    # 3. Global-batch FLOPS sparsity regularization
    flops_loss = _flops_global_loss(z_full, world_size)

    # 4. 15% Full-vocab MLM anchor
    if cfg.lambda_mlm > 0.0:
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
        ):
            mlm_loss = ddp_model(
                mode="mlm",
                mlm_input_ids=batch["mlm_input_ids"],
                attention_mask=attention_mask,
                mlm_labels=batch["mlm_labels"],
            ).float()
    else:
        mlm_loss = z_full.new_tensor(0.0)

    total = (
        cfg.lambda_rel * rel_loss
        + cfg.lambda_kl * kl_loss
        + cfg.lambda_neg * neg_loss
        + cfg.lambda_swap * swap_loss
        + cfg.lambda_pol * pol_loss
        + flops_weight * flops_loss
        + cfg.lambda_mlm * mlm_loss
        + cfg.lambda_dense * dense_aux_loss
    )

    with torch.no_grad():
        mean_l0 = (z_full > 1e-3).float().sum(dim=-1).mean()
        vocab_util = ((z_full > 1e-3).any(dim=0)).float().mean()

    return {
        "loss": total,
        "rel_loss": rel_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "neg_loss": neg_loss.detach(),
        "swap_loss": swap_loss.detach(),
        "pol_loss": pol_loss.detach(),
        "flops_loss": flops_loss.detach(),
        "mlm_loss": mlm_loss.detach(),
        "dense_aux_loss": dense_aux_loss.detach(),
        "neg_flip_cos": neg_flip_cos_mean.detach(),
        "channel_leak_ratio": neg_leak_ratio.detach(),
        "mean_l0": mean_l0.detach(),
        "vocab_util": vocab_util.detach(),
    }


def compute_window_step(
    ddp_model: nn.Module,
    raw_model: BiomedClinicalSpladeModel,
    wbatch: dict[str, Any],
    *,
    amp_dtype: torch.dtype,
    use_cuda: bool,
) -> dict[str, torch.Tensor]:
    """Multi-sentence 256-token window self-distillation matching detached sentence-level max."""
    win_ids = wbatch["win_input_ids"]
    win_mask = wbatch["win_attention_mask"]
    sent_ids = wbatch["sent_input_ids"]
    sent_mask = wbatch["sent_attention_mask"]
    sent_owner = wbatch["sent_owner"]
    n_win = int(wbatch["n_windows"])

    # Compute detached sentence-level elementwise max target per window
    with torch.no_grad():
        was_training = raw_model.training
        raw_model.eval()
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
        ):
            s_out = raw_model.encode_splade_tokens(sent_ids, sent_mask)
        if was_training:
            raw_model.train()
        z_sent = s_out["z_full"].float()
        dim = int(z_sent.shape[1])
        z_tgt = torch.zeros((n_win, dim), device=z_sent.device, dtype=torch.float32)
        z_tgt.scatter_reduce_(
            0,
            sent_owner.unsqueeze(1).expand(-1, dim),
            z_sent,
            reduce="amax",
            include_self=True,
        )

    with torch.autocast(
        device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
    ):
        w_out = ddp_model(mode="encode", input_ids=win_ids, attention_mask=win_mask)
    z_win = w_out["z_full"].float()

    z_win_n = F.normalize(z_win, p=2, dim=-1, eps=1e-6)
    z_tgt_n = F.normalize(z_tgt, p=2, dim=-1, eps=1e-6)
    cos_loss = (1.0 - (z_win_n * z_tgt_n).sum(dim=-1)).mean()

    active_union = (z_tgt > 1e-3) | (z_win > 1e-3)
    if bool(active_union.any().item()):
        mag_loss = F.smooth_l1_loss(z_win[active_union], z_tgt[active_union], beta=0.5)
    else:
        mag_loss = z_win.new_tensor(0.0)

    win_loss = 0.6 * cos_loss + 0.4 * mag_loss

    with torch.no_grad():
        # Top-50 recall of sentence-peak terms inside the single-pass 256-tok window
        k = min(50, int(z_tgt.shape[1]))
        top_tgt = torch.topk(z_tgt, k=k, dim=-1).indices
        top_win = torch.topk(z_win, k=k, dim=-1).indices
        hits = (top_tgt.unsqueeze(2) == top_win.unsqueeze(1)).any(dim=-1).float().mean()
        win_l0 = (z_win > 1e-3).float().sum(dim=-1).mean()

    return {
        "win_loss": win_loss,
        "win_cos": (1.0 - cos_loss).detach(),
        "win_recall_at_50": hits.detach(),
        "win_mean_l0": win_l0.detach(),
    }


@torch.no_grad()
def evaluate_validation(
    raw_model: BiomedClinicalSpladeModel,
    val_sent_loader: DataLoader,
    val_win_loader: DataLoader,
    cfg: ClinicalSpladeConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_cuda: bool,
) -> dict[str, float]:
    raw_model.eval()
    rel_sum, neg_cos_sum, leak_sum, l0_sum, n_sb = 0.0, 0.0, 0.0, 0.0, 0
    neg_n = 0
    active_any: torch.Tensor | None = None

    for batch in val_sent_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(
            device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
        ):
            out = raw_model.encode_splade_tokens(batch["input_ids"], batch["attention_mask"])
        z_aff = out["z_aff"].float()
        z_neg = out["z_neg"].float()
        z_full = out["z_full"].float()
        z_n = F.normalize(z_full, p=2, dim=-1, eps=1e-6)
        t_n = F.normalize(batch["teacher_embs"].float(), p=2, dim=-1, eps=1e-6)
        bsz = int(z_full.shape[0])
        eye = torch.eye(bsz, device=device, dtype=torch.bool)
        S_stu = z_n @ z_n.T
        S_tea = F.relu(t_n @ t_n.T)
        rel_sum += float(((S_stu[~eye] - S_tea[~eye]) ** 2).mean().item())
        l0_sum += float((z_full > 1e-3).float().sum(dim=-1).mean().item())
        act_b = (z_full > 1e-3).any(dim=0)
        active_any = act_b if active_any is None else (active_any | act_b)

        neg_m = batch["polarities"] == POLARITY_NEGATED
        if bool(neg_m.any().item()):
            leak_sum += float(
                (z_aff[neg_m].sum(-1) / (z_aff[neg_m].sum(-1) + z_neg[neg_m].sum(-1) + 1e-4)).mean().item()
            )
            neg_n += 1

        fi = batch["flip_indices"]
        if fi.numel() > 0 and "flip_input_ids" in batch:
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32
            ):
                of = raw_model.encode_splade_tokens(batch["flip_input_ids"], batch["flip_attention_mask"])
            zf_n = F.normalize(of["z_full"].float(), p=2, dim=-1, eps=1e-6)
            neg_cos_sum += float((z_n[fi] * zf_n).sum(dim=-1).mean().item())
        n_sb += 1

    w_rec_sum, w_cos_sum, w_l0_sum, n_wb = 0.0, 0.0, 0.0, 0
    for wbatch in val_win_loader:
        wb = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in wbatch.items()
        }
        res_w = compute_window_step(raw_model, raw_model, wb, amp_dtype=amp_dtype, use_cuda=use_cuda)
        w_rec_sum += float(res_w["win_recall_at_50"].item())
        w_cos_sum += float(res_w["win_cos"].item())
        w_l0_sum += float(res_w["win_mean_l0"].item())
        n_wb += 1

    raw_model.train()
    return {
        "val_rel_mse": rel_sum / max(n_sb, 1),
        "val_neg_flip_cos": neg_cos_sum / max(n_sb, 1),
        "val_channel_leak_ratio": leak_sum / max(neg_n, 1),
        "val_sent_mean_l0": l0_sum / max(n_sb, 1),
        "val_vocab_util": float(active_any.float().mean().item()) if active_any is not None else 0.0,
        "val_win_recall_at_50": w_rec_sum / max(n_wb, 1),
        "val_win_cos": w_cos_sum / max(n_wb, 1),
        "val_win_mean_l0": w_l0_sum / max(n_wb, 1),
    }


# ---------------------------------------------------------------------------
# Main DDP Training Loop
# ---------------------------------------------------------------------------


def train_clinical_splade(cfg: ClinicalSpladeConfig) -> Path:
    rank, world_size, local_rank, device = _init_dist()
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    _seed_everything(cfg.seed + rank)

    wdir = Path(cfg.work_dir)
    odir = Path(cfg.output_dir)
    if _is_main(rank):
        wdir.mkdir(parents=True, exist_ok=True)
        odir.mkdir(parents=True, exist_ok=True)
    _barrier(world_size)

    vocab_path = wdir / "pruned_vocab.json"
    if _is_main(rank) and not vocab_path.exists():
        build_pruned_vocab(
            base_model=cfg.base_model,
            curated_dir=cfg.curated_dir,
            out_path=vocab_path,
            max_vocab=cfg.max_vocab,
            df_min=cfg.df_min,
            df_max=cfg.df_max,
        )
    _barrier(world_size)
    vocab_payload = json.loads(vocab_path.read_text(encoding="utf-8"))

    teacher_npy = wdir / "teacher_embeddinggemma_biomed_fp16.npy"
    if not teacher_npy.exists():
        raise FileNotFoundError(
            f"Teacher embeddings missing at {teacher_npy}. Run `precompute-teacher` first."
        )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, local_files_only=True, use_fast=True)
    texts, polarities, flips, manifest = load_curated_sentences(cfg.curated_dir)
    windows = load_curated_windows(cfg.curated_dir)
    n_sent = len(texts)
    n_win = len(windows)

    rng = np.random.default_rng(cfg.seed)
    perm_s = rng.permutation(n_sent)
    n_val_s = min(cfg.val_sentences, max(128, n_sent // 100))
    val_s_idx = np.sort(perm_s[:n_val_s])
    tr_s_idx = perm_s[n_val_s:]

    perm_w = rng.permutation(n_win)
    n_val_w = min(cfg.val_windows, max(32, n_win // 100))
    val_w_idx = np.sort(perm_w[:n_val_w])
    tr_w_idx = perm_w[n_val_w:]

    if _is_main(rank):
        LOGGER.info("Preloading teacher embeddings into RAM from %s...", teacher_npy)
    teacher_embs_ram = np.load(teacher_npy)
    tr_sent_ds = _SpladeSentenceDataset(texts, polarities, flips, teacher_embs_ram, tr_s_idx)
    val_sent_ds = _SpladeSentenceDataset(texts, polarities, flips, teacher_embs_ram, val_s_idx)
    tr_win_ds = _SpladeWindowDataset(windows, tr_w_idx)
    val_win_ds = _SpladeWindowDataset(windows, val_w_idx)

    sent_collate = _make_sentence_collator(tokenizer, cfg.sentence_max_length, cfg.mlm_probability)
    win_collate = _make_window_collator(
        tokenizer, cfg.window_max_length, cfg.sentence_max_length, cfg.max_sentences_per_window
    )

    tr_sent_sampler = (
        DistributedSampler(tr_sent_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed, drop_last=True)
        if world_size > 1
        else None
    )
    tr_win_sampler = (
        DistributedSampler(tr_win_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed + 17, drop_last=True)
        if world_size > 1
        else None
    )

    tr_sent_loader = DataLoader(
        tr_sent_ds,
        batch_size=cfg.per_gpu_batch_size,
        shuffle=(tr_sent_sampler is None),
        sampler=tr_sent_sampler,
        num_workers=cfg.num_workers,
        pin_memory=use_cuda,
        drop_last=True,
        collate_fn=sent_collate,
        persistent_workers=cfg.num_workers > 0,
    )
    tr_win_loader = DataLoader(
        tr_win_ds,
        batch_size=cfg.per_gpu_window_batch_size,
        shuffle=(tr_win_sampler is None),
        sampler=tr_win_sampler,
        num_workers=max(1, cfg.num_workers // 2),
        pin_memory=use_cuda,
        drop_last=True,
        collate_fn=win_collate,
        persistent_workers=True,
    )
    val_sent_loader = DataLoader(
        val_sent_ds,
        batch_size=cfg.per_gpu_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=use_cuda,
        drop_last=False,
        collate_fn=sent_collate,
    )
    val_win_loader = DataLoader(
        val_win_ds,
        batch_size=cfg.per_gpu_window_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=use_cuda,
        drop_last=False,
        collate_fn=win_collate,
    )

    raw_model = BiomedClinicalSpladeModel.from_pretrained_base(
        cfg.base_model,
        vocab_payload["vocab_token_ids"],
        tokenizer,
        local_files_only=True,
    ).to(device)

    ddp_model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )

    # Separate param groups: backbone + MLM transform vs. polarity head + splade_bias
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    head_keys = ("polarity_head", "splade_bias")
    groups: list[dict[str, Any]] = [
        {"params": [], "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.lr, "weight_decay": 0.0},
        {"params": [], "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.head_lr, "weight_decay": 0.0},
    ]
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(k in name for k in head_keys)
        is_nd = any(nd in name for nd in no_decay)
        g_idx = (2 if is_head else 0) + (1 if is_nd else 0)
        groups[g_idx]["params"].append(param)
    groups = [g for g in groups if g["params"]]

    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = len(tr_sent_loader)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    flops_warmup_steps = max(1, int(total_steps * cfg.flops_warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    metrics_path = odir / "metrics.jsonl"
    if _is_main(rank):
        LOGGER.info(
            "Starting Clinical SPLADE DDP train: world=%d | epochs=%d | steps/ep=%d | total_steps=%d | "
            "global_bs=%d | V_p=%d (dual=%d) | dtype=%s",
            world_size,
            cfg.epochs,
            steps_per_epoch,
            total_steps,
            cfg.per_gpu_batch_size * world_size,
            vocab_payload["vocab_size"],
            2 * int(vocab_payload["vocab_size"]),
            str(amp_dtype),
        )
        metrics_path.write_text("", encoding="utf-8")

    global_step = 0
    win_epoch = 0
    if tr_win_sampler is not None:
        tr_win_sampler.set_epoch(win_epoch)
    win_iter = iter(tr_win_loader)
    t_start = time.time()
    last_val: dict[str, float] = {}

    for epoch in range(cfg.epochs):
        if tr_sent_sampler is not None:
            tr_sent_sampler.set_epoch(epoch)
        ddp_model.train()

        for batch in tr_sent_loader:
            global_step += 1
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            frac = min(1.0, float(global_step) / float(flops_warmup_steps))
            flops_w = cfg.lambda_flops * (frac * frac)

            optimizer.zero_grad(set_to_none=True)
            s_res = compute_sentence_step(
                ddp_model,
                batch,
                cfg,
                flops_weight=flops_w,
                world_size=world_size,
                amp_dtype=amp_dtype,
                use_cuda=use_cuda,
            )
            loss = s_res["loss"]

            win_metrics: dict[str, float] = {}
            if cfg.window_every > 0 and (global_step % cfg.window_every == 0):
                try:
                    wbatch = next(win_iter)
                except StopIteration:
                    win_epoch += 1
                    if tr_win_sampler is not None:
                        tr_win_sampler.set_epoch(win_epoch)
                    win_iter = iter(tr_win_loader)
                    wbatch = next(win_iter)
                wbatch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in wbatch.items()
                }
                w_res = compute_window_step(
                    ddp_model, raw_model, wbatch, amp_dtype=amp_dtype, use_cuda=use_cuda
                )
                loss = loss + cfg.lambda_win * w_res["win_loss"]
                win_metrics = {
                    "win_loss": float(w_res["win_loss"].detach().item()),
                    "win_recall_at_50": float(w_res["win_recall_at_50"].item()),
                    "win_mean_l0": float(w_res["win_mean_l0"].item()),
                }

            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            if _is_main(rank) and (global_step % cfg.log_every == 0 or global_step == 1 or global_step == total_steps):
                el = time.time() - t_start
                sps = global_step / max(el, 1e-6)
                eta_m = (total_steps - global_step) / max(sps, 1e-6) / 60.0
                rec = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "flops_w": float(flops_w),
                    "loss": float(loss.detach().item()),
                    "rel_loss": float(s_res["rel_loss"].item()),
                    "kl_loss": float(s_res["kl_loss"].item()),
                    "neg_loss": float(s_res["neg_loss"].item()),
                    "swap_loss": float(s_res["swap_loss"].item()),
                    "pol_loss": float(s_res["pol_loss"].item()),
                    "flops_loss": float(s_res["flops_loss"].item()),
                    "mlm_loss": float(s_res["mlm_loss"].item()),
                    "dense_aux_loss": float(s_res["dense_aux_loss"].item()),
                    "neg_flip_cos": float(s_res["neg_flip_cos"].item()),
                    "channel_leak_ratio": float(s_res["channel_leak_ratio"].item()),
                    "mean_l0": float(s_res["mean_l0"].item()),
                    "vocab_util": float(s_res["vocab_util"].item()),
                    "elapsed_s": round(el, 1),
                    **win_metrics,
                }
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                LOGGER.info(
                    "ep=%d step=%d/%d | loss=%.4f rel=%.4f kl=%.4f neg=%.4f(cos=%.3f) leak=%.3f "
                    "mlm=%.3f L0=%.1f util=%.3f | %.2f st/s ETA=%.1fm",
                    epoch + 1,
                    global_step,
                    total_steps,
                    rec["loss"],
                    rec["rel_loss"],
                    rec["kl_loss"],
                    rec["neg_loss"],
                    rec["neg_flip_cos"],
                    rec["channel_leak_ratio"],
                    rec["mlm_loss"],
                    rec["mean_l0"],
                    rec["vocab_util"],
                    sps,
                    eta_m,
                )

            if global_step % cfg.eval_every == 0 or global_step == total_steps:
                _barrier(world_size)
                if _is_main(rank):
                    last_val = evaluate_validation(
                        raw_model, val_sent_loader, val_win_loader, cfg, device, amp_dtype, use_cuda
                    )
                    val_rec = {"step": global_step, "epoch": epoch + 1, **last_val}
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(val_rec) + "\n")
                    LOGGER.info(
                        "[VAL step=%d] rel_mse=%.5f neg_cos=%.4f leak=%.4f sent_L0=%.1f "
                        "vocab_util=%.3f win_rec@50=%.3f win_cos=%.4f win_L0=%.1f",
                        global_step,
                        last_val["val_rel_mse"],
                        last_val["val_neg_flip_cos"],
                        last_val["val_channel_leak_ratio"],
                        last_val["val_sent_mean_l0"],
                        last_val["val_vocab_util"],
                        last_val["val_win_recall_at_50"],
                        last_val["val_win_cos"],
                        last_val["val_win_mean_l0"],
                    )
                _barrier(world_size)

        # Save end-of-epoch checkpoint on rank 0
        if _is_main(rank):
            summary = {
                "completed_epochs": epoch + 1,
                "global_step": global_step,
                "elapsed_s": round(time.time() - t_start, 1),
                "corpus_signature": manifest.get("signature", ""),
                "last_val": last_val,
            }
            save_clinical_splade_checkpoint(raw_model, tokenizer, vocab_payload, cfg, odir, summary)
            LOGGER.info("Saved Clinical SPLADE checkpoint after epoch %d to %s", epoch + 1, odir)
        _barrier(world_size)

    return odir


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pruned-vocabulary dual-channel Clinical SPLADE")
    sub = p.add_subparsers(dest="cmd", required=True)

    pv = sub.add_parser("build-vocab", help="Build corpus-driven pruned BiomedBERT vocabulary")
    pv.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    pv.add_argument("--curated-dir", default=DEFAULT_CURATED_DIR)
    pv.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pv.add_argument("--max-vocab", type=int, default=8000)
    pv.add_argument("--df-min", type=float, default=1e-5)
    pv.add_argument("--df-max", type=float, default=0.30)

    pt = sub.add_parser("precompute-teacher", help="Precompute google/embeddinggemma-biomed teacher")
    pt.add_argument("--curated-dir", default=DEFAULT_CURATED_DIR)
    pt.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pt.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    pt.add_argument("--prompt-name", default=DEFAULT_TEACHER_PROMPT_NAME)
    pt.add_argument("--batch-size", type=int, default=1024)
    pt.add_argument("--max-length", type=int, default=128)
    pt.add_argument("--overwrite", action="store_true")

    tr = sub.add_parser("train", help="Train dual-channel Clinical SPLADE (1 or 2 GPUs via torchrun)")
    tr.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    tr.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    tr.add_argument("--curated-dir", default=DEFAULT_CURATED_DIR)
    tr.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    tr.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    tr.add_argument("--max-vocab", type=int, default=8000)
    tr.add_argument("--df-min", type=float, default=1e-5)
    tr.add_argument("--df-max", type=float, default=0.30)
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--per-gpu-batch-size", type=int, default=256)
    tr.add_argument("--per-gpu-window-batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=5e-5)
    tr.add_argument("--head-lr", type=float, default=2e-4)
    tr.add_argument("--lambda-flops", type=float, default=8e-3)
    tr.add_argument("--window-every", type=int, default=4)
    tr.add_argument("--log-every", type=int, default=50)
    tr.add_argument("--eval-every", type=int, default=500)
    tr.add_argument("--num-workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = _build_parser().parse_args(argv)
    if args.cmd == "build-vocab":
        build_pruned_vocab(
            base_model=args.base_model,
            curated_dir=args.curated_dir,
            out_path=Path(args.work_dir) / "pruned_vocab.json",
            max_vocab=args.max_vocab,
            df_min=args.df_min,
            df_max=args.df_max,
        )
    elif args.cmd == "precompute-teacher":
        precompute_teacher_embeddings(
            curated_dir=args.curated_dir,
            work_dir=args.work_dir,
            teacher_model=args.teacher_model,
            prompt_name=args.prompt_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
            overwrite=args.overwrite,
        )
    elif args.cmd == "train":
        cfg = ClinicalSpladeConfig(
            base_model=args.base_model,
            teacher_model=args.teacher_model,
            curated_dir=args.curated_dir,
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            max_vocab=args.max_vocab,
            df_min=args.df_min,
            df_max=args.df_max,
            epochs=args.epochs,
            per_gpu_batch_size=args.per_gpu_batch_size,
            per_gpu_window_batch_size=args.per_gpu_window_batch_size,
            lr=args.lr,
            head_lr=args.head_lr,
            lambda_flops=args.lambda_flops,
            window_every=args.window_every,
            log_every=args.log_every,
            eval_every=args.eval_every,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        train_clinical_splade(cfg)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
