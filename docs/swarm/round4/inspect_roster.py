"""Generator-only roster and consistency audit, never fit an estimator."""

import json
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r6_dgps as r6
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    resolve_tokenizer_piece_counter,
)


def fingerprint(d):
    return sha256(
        json.dumps(
            d,
            sort_keys=True,
            separators=(",", ":"),
            default=lambda x: (
                x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
            ),
        ).encode()
    ).hexdigest()


def splitdigest(s, query):
    x, h = (s.X_manual_q, s.histories_q) if query else (s.X_manual_ctx, s.histories_ctx)
    n = s.n_q if query else s.n_ctx
    xs, rows = [], []
    for i in range(n):
        array = x[i] if x is not None else None
        item = asdict(h[i]) if h is not None else None
        xs.append(fingerprint(array))
        rows.append(fingerprint([array, item]))
    return [
        fingerprint(sorted(xs)) if x is not None else None,
        fingerprint(sorted(rows)),
    ]


def record(s, t):
    s.validate()
    x = replace(
        s,
        study_id="study",
        manual_feature_names=tuple(f"column_{i}" for i in range(s.d_manual)),
    )
    return {
        "id": s.study_id,
        "original": s.input_digest(),
        "key": x.input_digest(),
        "target": fingerprint(asdict(t)),
        "ctx": splitdigest(s, False),
        "q": splitdigest(s, True),
        "a": fingerprint(s.A_ctx),
        "y": fingerprint(s.Y_ctx),
    }


def check_truth(law, s, t):
    assert s.study_id == t.study_id
    assert s.modality == t.modality == law.modality
    assert s.outcome_type == t.outcome_type == law.outcome_type
    assert s.n_q == t.n_q and s.n_ctx == t.n_ctx
    assert all(
        a.shape == (s.n_q,) and np.isfinite(a).all()
        for a in (t.mu0_q, t.mu1_q, t.prop_q, t.cate_q, t.sigma0_sq_q, t.sigma1_sq_q)
    )
    assert (
        np.isfinite([t.outcome_scale, t.ate_query, t.ate_pop]).all()
        and t.outcome_scale > 0
    )
    assert np.array_equal(t.mu1_q - t.mu0_q, t.cate_q) and t.ate_query == np.mean(
        t.cate_q
    )
    assert np.all((0 <= t.prop_q) & (t.prop_q <= 1))
    assert (np.ptp(t.cate_q) == 0) == law.is_null_cate == t.is_null_cate
    assert (not np.any(t.cate_q)) == law.is_exact_zero_effect == t.is_exact_zero_effect
    if law.identification_stratum == "identifiable":
        assert (
            np.all((0 < t.prop_q) & (t.prop_q < 1))
            and np.isfinite(t.eif_se_n)
            and t.eif_se_n > 0
        )
    else:
        assert np.isnan(t.eif_se_n)
        q = t.metadata["manski_query_bounds"]
        p = t.metadata["manski_ate_bounds"]
        assert q[0] < t.ate_query < q[1] and p[0] < t.ate_pop < p[1]
    if s.histories_ctx:
        for hs in (s.histories_ctx, s.histories_q):
            assert all(all(n.day < 0 for n in h.notes) for h in hs)


def inspect():
    records = []
    dev = []
    laws = r6.get_adversarial_healthcare_r6_sealed_eval_laws()
    assert len(laws) == len({law.law_id for law in laws}) == 8
    assert all(law.default_reps == 2 for law in laws)
    states = set()
    for k, law in enumerate(laws):
        for d in range(law.default_reps):
            for stream in range(7):
                states.add(
                    np.random.default_rng([r6._SEED, k, d, stream]).bit_generator.state[
                        "state"
                    ]["state"]
                )
            s, t = law.sample_draw(d)
            check_truth(law, s, t)
            r = record(s, t)
            assert r == record(*law.sample_draw(d))
            records.append(r)
    assert len(states) == 112
    manifest = r6.compute_r6_sealed_eval_manifest()
    _pieces, provenance = resolve_tokenizer_piece_counter()
    assert manifest["tokenizer_sha256"] == provenance["tokenizer_sha256"]
    print("holdout checked", len(records), manifest["manifest_sha256"], flush=True)
    for fun, ids in [
        (r4._get_cached_r4_law, r4.ADVERSARIAL_R4_LAW_IDS[:1]),
        (r5._get_cached_r5_law, r5.ADVERSARIAL_R5_LAW_IDS[:8]),
    ]:
        for law_id in ids:
            law = fun(law_id, "dev")
            s, t = law.sample_draw(0)
            assert t.metadata["split"] == "dev"
            dev.append(record(s, t))
            print("dev checked", law_id, flush=True)
    assert len(dev) == 9
    seen = {}
    flags = []
    for index, r in enumerate(records + dev):
        for field in ("id", "original", "key", "target", "ctx", "q", "a", "y"):
            vals = r[field] if field in ("ctx", "q") else [r[field]]
            for j, val in enumerate(vals):
                if val is None:
                    continue
                key = ("profile" if field in ("ctx", "q") else field, j, val)
                if key in seen:
                    flags.append([index, field, j, *seen[key]])
                else:
                    seen[key] = (index, field, j)
    if flags:
        raise ValueError(flags)
    print("collisions", flags)
    print(
        "digest lists",
        fingerprint(sorted(r["key"] for r in records)),
        fingerprint(sorted(r["target"] for r in records)),
    )


if __name__ == "__main__":
    inspect()
