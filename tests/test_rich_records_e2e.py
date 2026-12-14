"""Fake-writer end-to-end corpus: layout, resume, determinism, row schema, documented columns, repairs."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from synthetic_data.rich_records.cohorts import build_cohorts
from synthetic_data.rich_records.contract import DOCUMENTED_COLUMNS, NOTE_SEPARATOR, NULLABLE_COLUMNS
from synthetic_data.rich_records.corpus import GenerateConfig, file_sha256, generate
from synthetic_data.rich_records.qc import CHECKS, value_mentions
from synthetic_data.rich_records.record import RECORD_SCHEMA
from synthetic_data.rich_records.simulate import simulate_patient
from synthetic_data.rich_records.writer import CachedWriter, FakeWriter

COHORTS = ["lung_q01", "testis_q01"]


def _config(out: Path, **kw) -> GenerateConfig:
    base = dict(output=out, question_ids=COHORTS, patients_per_cohort=20, shard_size=10, workers=2)
    base.update(kw)
    return GenerateConfig(**base)


def _files(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and "cache" not in p.relative_to(root).parts}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("rich_records") / "corpus"
    cfg = _config(out)
    manifest = generate(cfg, CachedWriter(FakeWriter(), out / "cache"), log=lambda _m: None)
    return out, cfg, manifest


def _rows(directory: Path) -> list[dict]:
    return [r for p in sorted(directory.glob("*.parquet")) for r in pq.read_table(p).to_pylist()]


def _read(out: Path, cohort: str, kind: str) -> list[dict]:
    return _rows(out / "cohorts" / cohort / kind)


def test_layout_counts_and_manifest(corpus):
    out, cfg, m = corpus
    cache = [p.relative_to(out / "cache") for p in (out / "cache").rglob("*") if p.is_file()]
    done = sorted(p.relative_to(out / "cohorts") for p in (out / "cohorts").glob("*/done/part-*.json"))
    assert sorted(Path(p.parts[1], "done", p.name).with_suffix(".json") for p in cache) == done  # one file a shard
    assert all(p.parts[0] == "shards" and p.suffix == ".jsonl" for p in cache)
    assert m["schema_version"] == "rich_records_v1" and m["contract_version"] == "record_realism_v1"
    assert m["writer"]["family"] == "fake"
    assert m["counts"]["patients_planned"] == 40 and m["counts"]["patients_kept"] == 40
    assert m["drop_rule"]["met"] and m["drop_rule"]["drop_fraction"] == 0.0 and m["drop_rule"]["max_drop_fraction"] == 0.1
    assert not (out / "drop_report.json").exists()
    assert m["counts"]["notes_kept"] == m["counts"]["notes_checked"] > 600
    assert set(m["measurement"]["qc_pass_rate_final"]) == set(CHECKS)
    assert all(v == 1.0 for v in m["measurement"]["qc_pass_rate_first_response"].values())
    rendered = m["measurement"]["rendered"]
    for key in ("median", "p10", "p90", "p99"):
        assert rendered["per_patient"]["words"][key] > 0
        assert rendered["per_patient"]["notes"][key] > 0
        assert rendered["per_type"]["phone_portal"]["words_per_note"][key] > 0
    assert 0.4 < rendered["per_patient"]["llm_share"] < 0.6
    assert m["settings"]["narrative_length_scale"] == 1.0
    assert m["settings"]["narrative_length_scale_by_type"] == {}
    assert sum(b["patients"] for b in m["measurement"]["kept_fraction_by_planned_notes"].values()) == 40
    text = (out / "manifest.json").read_text()
    assert str(out) not in text and "/tmp" not in text
    for rel, digest in {**m["files"], **m["oracle_files"]}.items():
        assert file_sha256(out / rel) == digest, rel
    for cohort in COHORTS:
        info = json.loads((out / "cohorts" / cohort / "cohort.json").read_text())
        assert info["cancer"] and info["icd10cm"]
        assert len(info["disease_features"]) == 8
        oracle = _rows(out / "oracle" / cohort)
        assert len(oracle) == 20
        assert all(k == "patient_id" or k.startswith("true_") for k in oracle[0])
        docs = _read(out, cohort, "documented")
        assert not any(k.startswith("true_") for k in docs[0])


def test_resume_is_a_noop(corpus):
    out, cfg, m = corpus
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.parquet")}
    manifest_bytes = (out / "manifest.json").read_bytes()

    class Refuse(FakeWriter):
        def complete(self, request):
            raise AssertionError("a finished corpus must not send requests")

    messages = []
    generate(cfg, Refuse(), log=messages.append)
    assert "0 shards to render" in messages[0]
    assert (out / "manifest.json").read_bytes() == manifest_bytes
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*.parquet")} == before


def test_rerun_is_byte_identical(corpus, tmp_path):
    out, cfg, m = corpus
    other = tmp_path / "again"
    generate(_config(other, workers=3), CachedWriter(FakeWriter(), tmp_path / "cache2"), log=lambda _m: None)
    assert _files(other) == _files(out)


def test_resume_refuses_a_different_identity(corpus):
    out, cfg, m = corpus
    with pytest.raises(SystemExit, match="different identity"):
        generate(_config(out, seed=cfg.seed + 1), FakeWriter(), log=lambda _m: None)
    with pytest.raises(SystemExit, match="different identity"):
        generate(_config(out, narrative_length_scale=1.5), FakeWriter(), log=lambda _m: None)
    with pytest.raises(SystemExit, match="different identity"):
        generate(_config(out, narrative_length_scale_by_type={"social_work": 2.0}), FakeWriter(),
                 log=lambda _m: None)


def test_cohort_sizes_vary_and_extend_the_same_patients(corpus, tmp_path):
    ids = [c.id for c in build_cohorts()]
    sizes = GenerateConfig(output=Path("unused"), cohort_size_range=(250, 5200)).cohort_sizes_for(ids)
    assert sorted(sizes.values())[0] == 250 and sorted(sizes.values())[-1] == 5200
    assert len(set(sizes.values())) > 60 and sorted(sizes, key=sizes.get) != sorted(ids)
    q = sorted(sizes.values())
    assert 900 < q[len(q) // 2] < 1400  # log-spaced: the median is near the geometric mean
    assert GenerateConfig(output=Path("unused"), cohort_size_range=(250, 5200), seed=7).cohort_sizes_for(ids) != sizes
    with pytest.raises(ValueError, match="not both"):
        GenerateConfig(output=Path("unused"), cohort_size_range=(10, 20), cohort_sizes={"lung_q01": 3})
    with pytest.raises(ValueError, match="exactly the run's cohorts"):
        GenerateConfig(output=Path("unused"), cohort_sizes={"lung_q01": 3}).cohort_sizes_for(COHORTS)

    # Explicit sizes: a larger cohort holds the smaller run's patients unchanged, plus more.
    out, cfg, m = corpus
    other = tmp_path / "sized"
    sized = _config(other, cohort_sizes={"lung_q01": 30, "testis_q01": 10})
    m2 = generate(sized, CachedWriter(FakeWriter(), out / "cache"), log=lambda _m: None)
    assert {c["cohort"]: c["patients"] for c in m2["cohorts"]} == {"lung_q01": 30, "testis_q01": 10}
    assert m2["settings"]["cohort_sizes"] == {"lung_q01": 30, "testis_q01": 10}
    assert "cohort_sizes" not in m["settings"] and m2["counts"]["patients_planned"] == 40
    small = {r["patient_id"]: r for r in _read(out, "lung_q01", "records")}
    large = {r["patient_id"]: r for r in _read(other, "lung_q01", "records")}
    assert set(small) < set(large) and all(large[k] == v for k, v in small.items())
    assert set(_read(other, "testis_q01", "records")[i]["patient_id"] for i in range(10)) < \
        {r["patient_id"] for r in _read(out, "testis_q01", "records")}
    with pytest.raises(SystemExit, match="different identity"):
        generate(_config(other, cohort_sizes={"lung_q01": 30, "testis_q01": 20}), FakeWriter(), log=lambda _m: None)


def test_a_note_type_scale_changes_only_that_types_requests(tmp_path):
    asked = {}

    class Recording(FakeWriter):
        def complete(self, request):
            words = [int(w) for w in re.findall(r": about (\d+) words\.", request.messages[1]["content"])]
            asked.setdefault((request.plan.note_type, request.plan.index, request.route), words)
            return super().complete(request)

    def run(name, **kw):
        asked.clear()
        cfg = _config(tmp_path / name, question_ids=COHORTS[:1], patients_per_cohort=3, shard_size=3, **kw)
        manifest = generate(cfg, Recording(), log=lambda _m: None)
        return dict(asked), manifest

    base, _ = run("base")
    scaled, m = run("scaled", narrative_length_scale_by_type={"diagnostic_report": 2.5})
    assert m["settings"]["narrative_length_scale_by_type"] == {"diagnostic_report": 2.5}
    assert set(base) == set(scaled)
    for key, words in base.items():
        if key[0] == "diagnostic_report":
            assert scaled[key] == [max(10, round(w * 2.5 / 10.0) * 10) for w in words], key
        else:
            assert scaled[key] == words, key
    assert any(k[0] == "diagnostic_report" for k in base)
    with pytest.raises(ValueError, match="unknown note type"):
        _config(tmp_path / "bad", narrative_length_scale_by_type={"radiology": 2.0})
    for bad in ({"narrative_length_scale_by_type": {"social_work": 0.0}}, {"narrative_length_scale": float("inf")},
                {"narrative_length_scale_by_type": {"social_work": float("nan")}}):
        with pytest.raises(ValueError, match="must be a positive finite number"):
            _config(tmp_path / "bad", **bad)


def test_records_follow_the_row_schema(corpus):
    from oci.longitudinal import events

    out, cfg, m = corpus
    for cohort in COHORTS:
        for path in sorted((out / "cohorts" / cohort / "records").glob("*.parquet")):
            assert pq.read_schema(path).remove_metadata() == RECORD_SCHEMA
        table = events.read_patient_table(out / "cohorts" / cohort / "records")
        rows = table.to_pylist()
        assert len(rows) == 20
        for row in rows:
            for modality in ("notes", "labs", "encounters", "vitals", "pros"):
                events.event_times(row[modality])
                assert all(e["day_from_index"] <= -1 for e in row[modality])
            for lab in row["labs"]:
                if lab["panel"] in events.PANELS:
                    events.lab_vector(lab)  # strict: canonical components and units only
                else:
                    values, extra = events.lab_features(lab)
                    assert lab["panel"] == "LDH" and len(extra) == 2  # panel and component, hashed
            for vital in row["vitals"]:
                events.vital_vector(vital)
            for form in row["pros"]:
                events.pro_vector(form)
            for enc in row["encounters"]:
                assert events.encounter_codes(enc)
            assert len(events.patient_presence_vector(row)) == events.PATIENT_PRESENCE_SIZE
            events.patient_summary_vector(row)
        full = pq.read_table(sorted((out / "cohorts" / cohort / "records").glob("*.parquet"))[0]).to_pylist()
        for row in full:
            assert row["clinical_text"] == NOTE_SEPARATOR.join(n["text"] for n in row["notes"])


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _latest(labs, component):
    vals = [(e["day_from_index"], r["value"]) for e in labs for r in e["results"] if r["component"] == component]
    return vals


def _burst(days, width):
    days = sorted(days)
    return max((sum(1 for e in days if d <= e <= d + width) for d in days), default=0)


def test_documented_values_recompute_from_the_record(corpus):
    out, cfg, m = corpus
    for cohort in COHORTS:
        records = {r["patient_id"]: r for r in _read(out, cohort, "records")}
        docs = _read(out, cohort, "documented")
        index = _read(out, cohort, "notes_index")
        info = json.loads((out / "cohorts" / cohort / "cohort.json").read_text())
        assert len(docs) == len(records) == 20
        for d in docs:
            r = records[d["patient_id"]]
            for c in DOCUMENTED_COLUMNS:
                if c.name not in NULLABLE_COLUMNS:
                    assert not _missing(d[c.name]), c.name
            assert d["weight_kg"] == r["vitals"][-1]["weight_kg"]
            for col, comp in (("creatinine", "creatinine"), ("albumin", "albumin"), ("hemoglobin", "hemoglobin"),
                              ("platelets", "platelets"), ("anc", "neutrophils_abs"), ("ldh", "ldh"),
                              ("bilirubin", "bilirubin"), ("alt", "alt")):
                assert d[col] == _latest(r["labs"], comp)[-1][1], col
            crcl = (140 - d["age"]) * d["weight_kg"] / (72 * d["creatinine"]) * (1 if d["male"] else 0.85)
            assert abs(d["crcl"] - crcl) < 1e-4
            assert abs(d["log_ldh_ratio"] - math.log(d["ldh"] / 250)) < 1e-5
            assert d["ed_visits_90"] == sum(1 for e in r["encounters"]
                                            if e["setting"] == "emergency" and e["day_from_index"] >= -90)
            dis = [e["day_from_index"] for e in r["encounters"] if "99239" in e["cpt"]]
            if dis:
                assert d["days_since_discharge"] == -max(dis)
            else:
                assert _missing(d["days_since_discharge"])
            assert d["lab_burst_14d"] == _burst({e["day_from_index"] for e in r["labs"]}, 14)
            texts = [(n["day_from_index"], n["text"]) for n in r["notes"]]
            phone = [day for day, t in texts if t.startswith(("TELEPHONE ENCOUNTER", "PATIENT PORTAL MESSAGE"))]
            assert d["phone_contact_count_180"] == sum(1 for day in phone if day >= -180)
            portal = [day for day, t in texts if t.startswith("PATIENT PORTAL MESSAGE")]
            assert d["portal_message_count_180"] == sum(1 for day in portal if day >= -180)
            triage = [day for day, t in texts if t.startswith("TELEPHONE ENCOUNTER\nReason: symptom call")]
            assert d["triage_call_count_90"] == sum(1 for day in triage if day >= -90)
            assert d["note_count_180"] == sum(1 for day, _ in texts if day >= -180)
            assert d["note_burst_14d"] == _burst([day for day, _ in texts], 14)
            onc = [t for _, t in texts if t.startswith(("MEDICAL ONCOLOGY CONSULTATION", "ONCOLOGY CLINIC PROGRESS"))]
            stated = re.findall(r"ECOG performance status (\d)", onc[-1])
            assert stated and int(stated[-1]) == d["ecog"]
            if r["pros"]:
                fatigue = [{(x["symptom"], x["attribute"]): x["score"] for x in f["responses"]}
                           for f in r["pros"]]
                assert d["pro_fatigue"] == fatigue[-1][("fatigue", "severity")]
                assert abs(d["pro_pain_mean"] - np.mean([f[("general_pain", "severity")] for f in fatigue])) < 1e-6
                recent = [f["day_from_index"] for f in r["pros"] if f["day_from_index"] >= -180]
                assert d["has_pro_modality"] == 1 and d["pro_recency_days"] == (-recent[-1] if recent else 180)
            else:
                assert _missing(d["pro_fatigue"]) and d["has_pro_modality"] == 0 and d["pro_recency_days"] == 180
            outpatient = {e["day_from_index"] for e in r["encounters"] if e["setting"] == "outpatient"}
            assert len(outpatient) == sum(1 for e in r["encounters"] if e["setting"] == "outpatient")
            assert abs(d["pro_completion_rate"] - min(2.0, len(r["pros"]) / (len(outpatient) + 4))) < 1e-6
            assert d["polypharmacy"] == int(d["medication_count"] >= 5)
            assert d["frailty_count"] == sum(d[k] for k in ("falls", "weight_loss", "adl_help", "cognitive",
                                                             "incontinence", "slow_gait", "limited_support",
                                                             "polypharmacy"))
            notes_text = "\n".join(t for _, t in texts)
            spec = build_cohorts([cohort])[0]
            for f in spec.features:
                assert f.column in [x["column"] for x in info["disease_features"]]
                sentence = (f.present if d[f.column] else f.absent).rstrip(".")
                assert sentence in notes_text, f.column
        assert {n["patient_id"] for n in index} == set(records)


def test_note_numbers_equal_structured_values(corpus):
    out, cfg, m = corpus
    lab_names = {"wbc", "hemoglobin", "platelets", "neutrophils_abs", "creatinine", "albumin", "bilirubin", "alt",
                 "ast", "ldh", "sodium", "potassium", "calcium"}
    checked = 0
    for cohort in COHORTS:
        index = {(n["patient_id"], n["note_index"]): n for n in _read(out, cohort, "notes_index")}
        for r in _read(out, cohort, "records"):
            labs = {}
            for e in r["labs"]:
                for x in e["results"]:
                    labs.setdefault(e["day_from_index"], {})[x["component"]] = x["value"]
            vitals = {v["day_from_index"]: v for v in r["vitals"]}
            for k, note in enumerate(r["notes"]):
                meta = index[(r["patient_id"], k)]
                day = note["day_from_index"]
                assert meta["day_from_index"] == day
                ranges = [(x.start(), x.end()) for x in re.finditer(r"\(ref [^)]*\)", note["text"])]
                for mention in value_mentions(note["text"], ranges):
                    if mention.kind == "lab" and mention.component in lab_names:
                        days = [day] if meta["subtype"] != "result_notification" else range(day - 3, day)
                        assert any(labs.get(x, {}).get(mention.component) == mention.value for x in days), \
                            (meta["note_type"], mention)
                        checked += 1
                    elif mention.kind == "weight":
                        assert vitals[day]["weight_kg"] == mention.value
                        checked += 1
    assert checked > 200


class _FlakyWriter(FakeWriter):
    """Truncates the first response of every note; never repairs one chosen note."""

    def __init__(self, stuck=None):
        self.stuck = stuck

    def complete(self, request):
        raw = super().complete(request)
        plan = request.plan
        if self.stuck and (plan.index == self.stuck[1]) and request.route == self.stuck[0]:
            return raw.replace("<<<end>>>", "")
        if len(request.messages) <= 2:
            return raw.replace("<<<end>>>", "")
        return raw


def test_repairs_restarts_and_drops(tmp_path):
    from scripts.report_stream_c_pilot import report

    out = tmp_path / "flaky"
    cfg = GenerateConfig(output=out, question_ids=["lung_q02"], patients_per_cohort=4, shard_size=4, workers=1,
                         max_repairs=1, max_restarts=1)
    stuck_id = simulate_patient(build_cohorts(["lung_q02"])[0], 2, cfg.seed).patient_id
    # One of four patients dropped breaks the 10% drop rule: no manifest, a drop report instead.
    with pytest.raises(SystemExit, match="dropped more than 10%"):
        generate(cfg, _FlakyWriter(stuck=(stuck_id, 1)), log=lambda _m: None)
    assert not (out / "manifest.json").exists()
    m = json.loads((out / "drop_report.json").read_text())
    assert m["drop_rule"]["cohorts"]["lung_q02"] == {"patients": 4, "dropped": 1, "drop_fraction": 0.25,
                                                     "met": False}
    assert not m["drop_rule"]["met"] and m["drop_rule"]["kept_fraction_by_planned_notes"]
    assert m["counts"]["patients_kept"] == 3
    pilot = report(out)
    assert pilot["corpus_qc"] == "failed"
    summary = pilot["writers"]["fake"]
    assert summary["failed_checks_at_drop"] == {"structure": 1}
    assert summary["kept"] == 3 and summary["notes_retried"] == summary["notes_requested"]
    assert summary["notes_requested"] + summary["extra_requests"] == m["counts"]["writer_requests"]
    assert m["measurement"]["qc_pass_rate_first_response"]["structure"] < 0.01
    assert m["measurement"]["qc_pass_rate_final"]["structure"] > 0.95
    qc = [json.loads(line) for line in (out / "cohorts" / "lung_q02" / "qc" / "part-00000.jsonl").read_text()
          .splitlines()]
    stuck = [q for q in qc if q["patient_id"] == stuck_id]
    assert stuck[-1]["note_index"] == 1 and not stuck[-1]["passed"]
    assert len(stuck[-1]["attempts"]) == (1 + cfg.max_repairs) * (1 + cfg.max_restarts)
    assert all(len(q["attempts"]) == 2 for q in qc if q["passed"] and q["patient_id"] != stuck_id)
    ids = {r["patient_id"] for r in pq.read_table(out / "cohorts" / "lung_q02" / "records" /
                                                 "part-00000.parquet").to_pylist()}
    assert stuck_id not in ids and len(ids) == 3
    index = pq.read_table(out / "cohorts" / "lung_q02" / "notes_index" / "part-00000.parquet").to_pylist()
    assert not any(n["patient_kept"] for n in index if n["patient_id"] == stuck_id)
    fractions = m["measurement"]["kept_fraction_by_planned_notes"]
    assert sum(b["kept"] for b in fractions.values()) == 3


def test_the_cli_reads_note_type_scales():
    from synthetic_data.rich_records.cli import _type_scales

    assert _type_scales(["diagnostic_report=2.5", "social_work=2.25"]) == {"diagnostic_report": 2.5,
                                                                          "social_work": 2.25}
    assert _type_scales([]) == {}
    for bad, message in ((["social_work"], "TYPE=SCALE"), (["social_work=x"], "TYPE=SCALE"),
                         (["social_work=1.5", "social_work=2"], "given twice"), (["social_work=-1"], "positive"),
                         (["social_work=inf"], "finite"), (["social_work=nan"], "finite")):
        with pytest.raises(ValueError, match=message):
            _type_scales(bad)


def test_varied_source_cache_records_provenance_and_rejects_setting_change(tmp_path):
    from scripts.report_stream_c_pilot import report

    out = tmp_path / "varied"
    cfg = _config(out, vary_documentation=True, patients_per_cohort=30, shard_size=10, seed=20261227)
    writer = CachedWriter(FakeWriter(), out / "cache")
    m = generate(cfg, writer, log=lambda _m: None)
    assert m["settings"]["vary_documentation"] is True
    assert m["measurement"]["source_counts"]["writer"]["fake"] == {"planned": 60, "kept": 60}
    pilot = report(out)
    assert pilot["corpus_qc"] == "passed"
    assert pilot["writers"]["fake"]["extra_requests"] == 0
    assert len(m["measurement"]["source_counts"]["style"]) == 3
    assert [v["kept"] for v in pilot["by_source"]["style"].values()] == [20] * 3
    assert sum(v["kept"] for v in pilot["by_source"]["history_days"].values()) == 60
    assert pilot["by_source"]["writer_family"]["fake"]["mean_completion_tokens"] is None
    for done in (out / "cohorts").glob("*/done/*.json"):
        s = json.loads(done.read_text())["summary"]
        assert set(s["source"]) == set(s["planned_notes"])
        assert all(v[1] in (365, 730, 1825) for v in s["source"].values())
    cfg.vary_documentation = False
    with pytest.raises(SystemExit, match="vary_documentation"):
        generate(cfg, writer, log=lambda _m: None)


def test_slow_first_shard_does_not_hold_up_later_shards(tmp_path, monkeypatch):
    import threading
    from synthetic_data.rich_records import corpus
    from synthetic_data.rich_records.writer import WriterText
    from scripts.report_stream_c_pilot import report

    class UsageWriter(FakeWriter):
        def complete(self, request):
            return WriterText(super().complete(request), 100)

    rendered = threading.Event()
    original, write = corpus.render_patient, corpus._write_shard

    def slow(cohort, index, *args):
        if index == 0:
            assert rendered.wait(20), "first shard blocked other completed writes"
        return original(cohort, index, *args)

    def flush(cohort, k, *args):
        write(cohort, k, *args)
        if k == 1:
            rendered.set()

    monkeypatch.setattr(corpus, "render_patient", slow)
    monkeypatch.setattr(corpus, "_write_shard", flush)
    cfg = _config(tmp_path, question_ids=["lung_q01"], patients_per_cohort=3, shard_size=1)
    m = generate(cfg, CachedWriter(UsageWriter(), tmp_path / "cache"), log=lambda _: None)
    summary = report(tmp_path)["by_source"]["joint"]["fake/365/standard"]
    assert summary["mean_completion_tokens"] == pytest.approx(100 * m["counts"]["writer_requests"] / 3)
    assert summary["mean_repairs"] == 0


def test_refill_when_each_open_shard_has_a_straggler(tmp_path, monkeypatch):
    import threading

    from synthetic_data.rich_records import corpus

    # Four incomplete shards each occupy one worker. The other two must
    # continue with the fifth shard even before a single shard is writable.
    fifth = threading.Event()
    original = corpus.render_patient

    def delayed(cohort, index, *args):
        if index == 24:
            fifth.set()
        elif index % 6 == 0:
            assert fifth.wait(20), "idle workers never received more patients"
        return original(cohort, index, *args)

    monkeypatch.setattr(corpus, "render_patient", delayed)
    cfg = _config(tmp_path, question_ids=["lung_q01"], patients_per_cohort=25, shard_size=6, workers=6)
    writer = CachedWriter(FakeWriter(), tmp_path / "cache")
    manifest = generate(cfg, writer, log=lambda _: None)
    assert manifest["counts"]["patients_kept"] == 25
    assert len(list((tmp_path / "cohorts/lung_q01/done").glob("part-*.json"))) == 5
    cfg.workers = 2
    assert generate(cfg, writer, log=lambda _: None) == manifest


def test_parallel_render_and_resume_match_one_process(tmp_path):
    kwargs = {"question_ids": ["lung_q01"], "workers": 5, "patients_per_cohort": 7, "shard_size": 2}
    cfg = _config(tmp_path / "parallel", **kwargs)
    writer = CachedWriter(FakeWriter(), cfg.output / "cache")
    messages = []
    result = generate(cfg, writer, log=messages.append, processes=3)
    assert len(messages) == 5
    assert len({line.split(":")[0] for line in messages[1:]}) == 4
    assert writer.misses == result["counts"]["writer_requests"] and writer.hits == 0
    other = _config(tmp_path / "serial", **kwargs)
    assert generate(other, FakeWriter()) == result
    assert _files(other.output) == _files(cfg.output)
    # Verify only damaged shards return to the queue, and replay uses their original caches.
    for k in (0, 2):
        (cfg.output / "cohorts/lung_q01/records" / f"part-{k:05d}.parquet").write_bytes(b"truncated")
    resumed = CachedWriter(FakeWriter(), cfg.output / "cache")
    messages.clear()
    assert generate(cfg, resumed, log=messages.append, processes=2) == result
    assert len(messages) == 3 and "2 shards to render" in messages[0]
    assert resumed.misses == 0 and resumed.hits > 0
    assert _files(other.output) == _files(cfg.output)


class _FailingWriter(FakeWriter):
    def complete(self, request):
        raise RuntimeError("deliberate worker failure")


def test_parallel_writer_failure_stops_before_manifest(tmp_path):
    cfg = _config(tmp_path, question_ids=["lung_q01"], workers=2, patients_per_cohort=4, shard_size=1)
    writer = CachedWriter(_FailingWriter(), tmp_path / "cache")
    with pytest.raises(ValueError, match="processes"):
        generate(cfg, writer, processes=3)
    with pytest.raises(RuntimeError, match="chart renderer"):
        generate(cfg, writer, processes=2)
    assert not (tmp_path / "manifest.json").exists()
