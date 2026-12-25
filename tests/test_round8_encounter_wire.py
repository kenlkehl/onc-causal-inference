"""Native, non-executable baseline histories. No trial or generator access."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from scripts.swarm import round4_factual, round7_factual
from scripts.swarm import round8_factual as f

VISIT = PatientEncounter(-4, "inpatient", ("C34.90", "I10", "I10"), ("00320",), -2)


def old():
    h = PatientHistory(
        notes=(PatientNote(-1.0, "chart", "old"),), labs={"x": ((-2.0, 1.0),)}
    )
    return FactualStudy(
        "dummy",
        "continuous",
        "multimodal",
        np.array([0, 1]),
        np.array([1.0, 2.0]),
        1,
        histories_ctx=(h, PatientHistory()),
        histories_q=(PatientHistory(),),
    )


def both():
    s = old()
    a, b = s.histories_ctx
    q = s.histories_q[0]
    v = replace(VISIT, cpt=None, icd10cm=(), setting=None)
    return replace(
        s,
        histories_ctx=(replace(a, encounters=(VISIT, v)), replace(b, encounters=())),
        histories_q=(replace(q, encounters=(v, VISIT)),),
    )


@pytest.mark.parametrize("module", [round4_factual, round7_factual])
def test_legacy_payload_stable_but_refuses_dropping_visit_feed(tmp_path, module):
    s = old()
    assert not s.has_encounter_feed
    # Recreated independently on the unchanged 60fe614d export.
    assert (
        s.input_digest()
        == "7b53c0f9d72bb28c531a291cb9105731c34df34f1e0c69abf2e8311e8e3d8227"
    )
    p = tmp_path / "old.npz"
    module.export_input(s, p)
    assert (
        module.load_input(p).input_digest()
        == "9c19b7535556416997f88a73b5aa5071e230e4dac908c7007762392023bf3639"
    )
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["description"]))
        assert set(meta["histories_ctx"][0]) == {"notes", "vitals", "labs", "pros"}
    for x in (both(), replace(s, histories_q=(PatientHistory(encounters=()),))):
        with pytest.raises(ValueError, match="legacy"):
            module.export_input(x, tmp_path / "nothing.npz")
        assert not (tmp_path / "nothing.npz").exists()
    with pytest.raises(ValueError, match="history"):
        module._history(dict(meta["histories_ctx"][0], encounters=[]))


@pytest.mark.parametrize(
    "kw",
    [
        {"day": 1},
        {"day": np.nan},
        {"day": np.inf},
        {"day": -np.inf},
        {"day": None},
        {"day": "0"},
        {"day": True},
        {"day": np.bool_(False)},
        {"day": np.array(-10.0)},
        {"available_day": -6},
        {"available_day": 1e-16},
        {"available_day": "-2"},
        {"available_day": np.nan},
        {"available_day": -np.inf},
        {"available_day": True},
        {"cpt": ("CODE=1",)},
        {"cpt": "12345"},
        {"icd10cm": ["C34"]},
        {"cpt": (321,)},
        {"cpt": ("",)},
        {"icd10cm": ("C34\n",)},
        {"icd10cm": ("A.1.2",)},
        {"setting": 1},
        {"setting": ""},
        {"setting": " OP"},
        {"setting": "OP\nD"},
    ],
)
def test_encounter_contract(kw):
    with pytest.raises(ValueError):
        replace(VISIT, **kw)


@pytest.mark.parametrize("records", [{}, [VISIT], ("C34",), ({"day": 1},)])
def test_strict_history(records):
    with pytest.raises(ValueError):
        PatientHistory(encounters=records).validate()


def test_bind_every_encounter_field_and_position(tmp_path):
    s = old()
    alt = replace(VISIT, cpt=None, setting=None)
    feeds = [
        (),
        (VISIT,),
        (VISIT, VISIT),
        (VISIT, alt),
        (alt, VISIT),
        (replace(VISIT, day=-5),),
        (replace(VISIT, available_day=None),),
        (replace(VISIT, available_day=0),),
        (replace(VISIT, setting="outpatient"),),
        (replace(VISIT, icd10cm=("I10", "C34.90")),),
        (replace(VISIT, cpt=None),),
        (replace(VISIT, cpt=()),),
        (replace(VISIT, cpt=("00321",)),),
        (replace(VISIT, icd10cm=()),),
        (replace(VISIT, icd10cm=None),),
        (PatientEncounter(0),),
    ]
    d = {s.input_digest()}
    for records in feeds:
        for side in ("histories_ctx", "histories_q"):
            rows = getattr(s, side)
            x = replace(s, **{side: (replace(rows[0], encounters=records), *rows[1:])})
            assert x.has_encounter_feed
            x.validate()
            d.add(x.input_digest())
            p = tmp_path / f"{len(d)}.npz"
            key = f.export_input(x, p)
            check = f.load_input(p)
            assert key == check.input_digest() == f.stripped(x).input_digest()
            assert check.histories_ctx == x.histories_ctx
            assert check.histories_q == x.histories_q
    assert len(d) == 1 + 2 * len(feeds)


def test_cleaning_retains_all_visits_and_availability():
    from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units
    from oci.swarm_pipeline.unified_v3 import _strip_cadence_from_study

    s = both()
    q = replace(s.histories_q[0], notes=(PatientNote(-4, "chart", "weight 70 kg"),))
    s = replace(s, histories_q=(q,))
    for x in (_strip_cadence_from_study(s), canonicalize_study_notes_units(s)):
        for side in ("histories_ctx", "histories_q"):
            assert [h.encounters for h in getattr(x, side)] == [
                h.encounters for h in getattr(s, side)
            ]


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_field",
        "extra_field",
        "after",
        "null_code",
        "string_code",
        "extra_history",
        "wrong_type",
        "treatment",
        "query_outcomes",
        "alias",
    ],
)
def test_payload_rejects_wrong_or_unexpected_fields(tmp_path, mutation):
    s = both()
    path = tmp_path / "s.npz"
    f.export_input(s, path)
    meta, arr = f._unpack(path, "description")
    hist = meta["histories_q"][0]
    v = hist["encounters"][1]
    if mutation == "missing_field":
        del v["available_day"]
    elif mutation == "extra_field":
        v["mu1"] = 1
    elif mutation == "after":
        v["available_day"] = 0.1
    elif mutation == "null_code":
        v["cpt"] = [None]
    elif mutation == "string_code":
        v["icd10cm"] = "C34"
    elif mutation == "extra_history":
        hist["outcome"] = 1
    elif mutation == "wrong_type":
        v["day"] = False
    elif mutation == "treatment":
        arr["A_ctx"] = np.array([0.5, 1.0])
    elif mutation == "query_outcomes":
        arr["Y_q"] = np.ones(s.n_q)
    else:
        meta["study_id"] = "scenario"
    np.savez_compressed(path, description=f.canonical(meta), **arr)
    with pytest.raises(ValueError):
        f.load_input(path)


def test_extra_fields_in_memory_and_changed_times_are_rechecked(tmp_path):
    s = both()
    v = replace(VISIT)
    s = replace(s, histories_q=(PatientHistory(encounters=(v,)),))
    object.__setattr__(v, "day", 1)
    with pytest.raises(ValueError):
        s.validate()
    object.__setattr__(v, "day", -5)
    object.__setattr__(v, "y", 1)
    with pytest.raises(ValueError, match="event fields"):
        f.export_input(s, tmp_path / "forbidden.npz")
