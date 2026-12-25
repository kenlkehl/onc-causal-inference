"""An API smoke check on invented rows. Run from the lab root with its Python on PYTHONPATH."""

from dataclasses import fields
import numpy as np
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def history(x, y, z):
    def series(v):
        return ((-61.0, 2.0 - v), (-31.0, 2.0 + v), (-1.0, 2.0))

    return PatientHistory(
        labs={"l": series(x)}, vitals={"v": series(y)}, pros={"p": series(z)}
    )


def main():
    # Each history has the same two prior values, same latest value and visit days.
    # Reverse only the two earlier readings of a single channel at a time.
    ids = np.arange(96)
    a = (ids % 2).astype(np.int8)
    x, y, z = [np.where(ids // d % 2, 1, -1) for d in (2, 4, 8)]
    rows = tuple(history(*row) for row in zip(x, y, z))
    queries = tuple(
        history(*row) for row in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))
    )
    study = FactualStudy(
        study_id="trajectory-smoke",
        modality="multimodal",
        outcome_type="continuous",
        A_ctx=a,
        Y_ctx=10.0 + x + 2 * y + 3 * z + 0.5 * a + 0.03 * np.sin(ids),
        n_q=4,
        histories_ctx=rows,
        histories_q=queries,
    )
    study.validate()
    print("History fields", [f.name for f in fields(PatientHistory)])
    fe = MultimodalLongitudinalFeaturizerV2()
    tr, va, q = fe.fit_transform_fold_with_query(
        study, ids[:80], ids[80:], cache=fe.prepare_cache(study)
    )
    block = q.blocks["longitudinal_ts"]
    print("Feature block", block.shape)
    names = q.feature_names["longitudinal_ts"]
    for j, channel in enumerate(("labs__l", "vitals__v", "pros__p"), 1):
        k = names.index("ts__" + channel + "__slope30")
        print(channel, "slope feature", block[:, k].round(6))
        assert block[j, k] != block[0, k]
        assert all(block[i, k] == block[0, k] for i in range(1, 4) if i != j)
    fit = UnifiedCausalPipelineV35(neural_device="cpu", n_fold_jobs=1)
    result = fit.fit_predict(study, seed=0)
    result.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
    print("Query means under arm 0", result.mu0.round(6))
    print("Query means under arm 1", result.mu1.round(6))
    print("ATE, selected alpha", result.ate, result.extra.get("selected_alpha"))
    print(
        "Abstained, text active",
        result.extra.get("abstained"),
        result.extra.get("neural_text_active"),
    )
    assert not result.extra.get("abstained") and not result.extra.get(
        "neural_text_active"
    )
    assert np.all(np.abs(result.mu0[0] - result.mu0[1:]) > 1e-6)


if __name__ == "__main__":
    main()
