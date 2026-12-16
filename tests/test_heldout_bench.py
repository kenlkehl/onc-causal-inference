"""Unit tests for the independent held-out benchmark generator (``heldout_bench``)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from heldout_bench import registry, schema
from heldout_bench.contexts import CONTEXTS
from heldout_bench.mechanisms import Draw, build_draw, choose_cut, modifier_value
from heldout_bench.projection import identified_ite, projected_ite
from heldout_bench.prompts import note_messages
from heldout_bench.qc import check_fact, find_forbidden, forbidden_patterns, ordering_ok
from heldout_bench.qc import check_note as qc_check_note
from heldout_bench.render import RenderSettings, render_patient
from heldout_bench.scaffold import NotePlan, build_plan
from heldout_bench.modalities import sample_longitudinal, sample_notes_only, modality_columns
from heldout_bench.transport import FakeChatClient, echo_note
from heldout_bench.world import sample_traits
from heldout_bench.writer_guard import WriterRefused, check_writer, classify

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "heldout_bench"


# ---------------------------------------------------------------------------
# Independence

def check_note(note, text, *args, **kwargs):
    """QC of one narrative section holding ``text``."""

    return qc_check_note(note, {"Note": text}, *args, **kwargs)



def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_heldout_bench_never_imports_oci_or_synthetic_data():
    # causal_programs (the shared numpy-only program language) is the one first-party import allowed.
    allowed = {"heldout_bench", "causal_programs", "numpy", "scipy", "pandas", "pyarrow", "sklearn", "threadpoolctl", "__future__"}
    stdlib = set(sys.stdlib_module_names)
    for path in sorted(PACKAGE.glob("*.py")):
        extra = _imports(path) - allowed - stdlib
        assert not extra, f"{path.name} imports {extra}"
    code = ("import sys, heldout_bench.cli, heldout_bench.export, heldout_bench.modalities, "
            "heldout_bench.program_draws, heldout_bench.program_schema; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('oci', 'synthetic_data')]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_causal_programs_imports_neither_heldout_bench_nor_oci():
    for path in sorted((REPO / "causal_programs").rglob("*.py")):
        assert not _imports(path) & {"heldout_bench", "oci", "synthetic_data"}, path


def test_nothing_in_oci_or_synthetic_data_imports_heldout_bench():
    for root in (REPO / "oci", REPO / "synthetic_data"):
        for path in root.rglob("*.py"):
            assert "heldout_bench" not in _imports(path), path


def test_schema_copies_match_their_sources():
    from oci.evaluation import heldout_data, tiers
    from oci.longitudinal import events
    from synthetic_data.longitudinal import NOTE_SEPARATOR

    assert schema.MODALITIES == events.MODALITIES
    assert schema.NOTE_SEPARATOR == NOTE_SEPARATOR
    assert schema.PANELS == events.PANELS
    for name, unit in schema.LAB_UNITS.items():
        assert events.LAB_UNITS[name] == unit
    assert schema.VITAL_FIELDS == tuple(events.VITAL_SCALES)
    assert schema.PRO_INSTRUMENT == events.PRO_INSTRUMENT
    assert schema.RECALL_DAYS == events.RECALL_DAYS
    assert schema.PRO_ITEMS == events.PRO_ITEMS
    assert schema.EXPORT_SCHEMA == heldout_data.EXPORT_SCHEMA
    assert schema.INPUT_COLUMNS == heldout_data.INPUT_COLUMNS
    assert schema.LABEL_COLUMNS == heldout_data.LABEL_COLUMNS
    assert set(heldout_data.FORBIDDEN_PREFIXES) <= set(schema.FORBIDDEN_INPUT_PREFIXES)
    assert schema.SEALED_MARKER == tiers.SEALED_MARKER
    # Bootstrap clusters (derived corpora) and the equity strata's world tables.
    assert heldout_data.DERIVED_GENERATORS == registry.DERIVED_GENERATORS
    assert set(heldout_data.SES_GENERATORS) == set(registry.GENERATORS)


def test_note_type_copies_match_the_scaffold():
    """``oci.longitudinal.note_types`` copies the note types and titles of ``scaffold._encounter``."""
    import inspect
    import textwrap

    from heldout_bench import scaffold
    from oci.longitudinal import note_types

    assert note_types.HELDOUT_NOTE_TYPES == scaffold.NOTE_TYPES
    assert set(note_types.HELDOUT_TO_CANONICAL) == set(scaffold.NOTE_TYPES)
    assert set(note_types.HELDOUT_TO_CANONICAL.values()) <= set(note_types.NOTE_TYPES)
    # Titles: the capitalized description unless the encounter sets one (string or dict of strings)
    tree = ast.parse(textwrap.dedent(inspect.getsource(scaffold._encounter)))
    literal = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "title" for t in node.targets):
            value = node.value
            if isinstance(value, ast.Subscript):
                value = value.value
            if isinstance(value, ast.Constant):
                literal.add(value.value)
            elif isinstance(value, ast.Dict):
                literal.update(v.value for v in value.values)
    expected = {desc.capitalize() for desc in scaffold.NOTE_TYPES.values()} | literal
    assert set(note_types.HELDOUT_NOTE_TITLES) == expected
    for title, kind in note_types.HELDOUT_NOTE_TITLES.items():
        canon = note_types.NOTE_TYPE_TO_ID[note_types.HELDOUT_TO_CANONICAL[kind]]
        assert note_types.note_type_index(f"[Day -3] {title}\nBody") == canon


def test_ceiling_column_copies_match_the_world_and_documented_view():
    import pandas as pd

    from heldout_bench.modalities import (
        CONTACT_FEATURES,
        LONGITUDINAL_FEATURES,
        PRESENCE_FEATURES,
        PRO_ONLY_FEATURES,
    )
    from heldout_bench.world import DEFICIT_COLUMNS, DEFICITS, add_derived, documented_view
    from oci.evaluation import sealed_ceiling

    expected_modality_summaries = set(LONGITUDINAL_FEATURES) | set(PRESENCE_FEATURES) | set(PRO_ONLY_FEATURES)
    assert set(sealed_ceiling.MECHANISM_MODALITY_SUMMARIES) == expected_modality_summaries
    # The note-contact counts are documented in every record with notes; the documented ceiling keeps them.
    assert set(sealed_ceiling.NOTE_CONTACT_COLUMNS) == set(CONTACT_FEATURES)
    assert not set(CONTACT_FEATURES) & expected_modality_summaries
    derived_deficits = set(DEFICIT_COLUMNS) - {d.name for d in DEFICITS}
    for key, context in CONTEXTS.items():
        world = sample_traits(context, 60, np.random.default_rng(3)).table
        raw = world.drop(columns=[c for c in sealed_ceiling.DERIVED_COLUMNS if c not in derived_deficits])
        before = set(raw.columns)
        add_derived(raw)
        assert (set(raw.columns) - before) | derived_deficits == set(sealed_ceiling.DERIVED_COLUMNS), key
        documented = sealed_ceiling.documented_frame(world)
        view = documented_view(world, context)
        expected_doc = {
            c for c in view.columns
            if not c.startswith("documented_") and c not in set(sealed_ceiling.MECHANISM_MODALITY_SUMMARIES)
        }
        assert set(documented.columns) == expected_doc, key
        for name in ("pack_years", "alcohol_per_week", "weight_loss_pct"):
            hidden = ~world[f"doc_{name}"].astype(bool).to_numpy()
            assert documented[name][hidden].isna().all() and documented[name][~hidden].notna().all()
            assert np.allclose(documented[name][~hidden], view[name][~hidden])
        assert isinstance(documented, pd.DataFrame)


# ---------------------------------------------------------------------------
# Registry


@pytest.mark.parametrize("arm,generator,total,secondary,shift", [
    ("validation", "notes_only", 16, 3, 2),
    ("test_iid", "notes_only", 20, 3, 3),
    ("test_shift", "notes_only", 20, 2, 6),
    ("validation", "longitudinal", 16, 1, 0),
    ("test_iid", "longitudinal", 20, 1, 4),
    ("test_shift", "longitudinal", 20, 0, 6),
    ("validation", "longitudinal_no_pros", 12, 0, 0),
    ("test_iid", "longitudinal_no_pros", 12, 0, 2),
    ("test_shift", "longitudinal_no_pros", 12, 0, 5),
    ("validation", "pros_only", 8, 0, 0),
    ("test_iid", "pros_only", 8, 0, 0),
    ("test_shift", "pros_only", 8, 0, 0),
])
def test_draw_schedule_matches_the_spec(arm, generator, total, secondary, shift):
    schedule = registry.draw_schedule(arm, generator)
    assert len(schedule) == total
    assert sum(cell != "primary" for _, cell in schedule) == secondary
    shift_classes = {"S1", "S2", "S3", "L4", "L5", "L6"}
    assert sum(m in shift_classes for m, _ in schedule) == shift


def test_shift_contexts_are_disjoint_and_seeds_differ_by_purpose(tmp_path):
    assert not set(registry.VALIDATION_CONTEXTS) & set(registry.SHIFT_CONTEXTS)
    states = {registry.seed_sequence(1, "validation", "notes_only", 0, p).generate_state(2).tobytes()
              for p in registry.PURPOSE_CODES}
    assert len(states) == len(registry.PURPOSE_CODES)
    with pytest.raises(ValueError):
        registry.entropy_for("test_iid")
    with pytest.raises(FileNotFoundError):
        registry.entropy_for("test_iid", tmp_path)
    value = registry.entropy_for("test_iid", tmp_path, create=True)
    assert registry.entropy_for("test_shift", tmp_path) == value
    assert registry.entropy_for("validation") == registry.PUBLISHED_ENTROPY["validation"]


# ---------------------------------------------------------------------------
# Writer guard


class _Served:
    def __init__(self, model, served):
        self.model = model
        self._served = served

    def served_models(self):
        return self._served


def test_writer_guard():
    assert classify("thinkingmachines/Inkling-2-Mini") == "allowed"
    assert classify("nvidia/Nemotron-3") == "denied"
    assert classify("inkling-distilled-from-qwen") == "denied"
    assert classify("meta-llama/Llama-4") == "fallback"
    assert classify("mystery-model") == "unknown"
    assert check_writer(_Served("inkling-2-mini", ["inkling-2-mini"]))["family"] == "allowed"
    for model, served, kwargs in [("gemma-4", ["gemma-4"], {}), ("mystery", ["mystery"], {}),
                                  ("llama-4", ["llama-4"], {}), ("inkling-2-mini", ["other"], {}),
                                  ("inkling-2-mini", ["inkling-2-mini", "qwen3"], {})]:
        with pytest.raises(WriterRefused):
            check_writer(_Served(model, served), **kwargs)
    assert check_writer(_Served("llama-4", ["llama-4"]), allow_fallback=True)["family"] == "fallback"
    # Any family that is not denied may write once the caller declares it (--allow-other-writer).
    assert check_writer(_Served("llama-4", ["llama-4"]), allow_other=True)["family"] == "fallback"
    assert check_writer(_Served("mystery", ["mystery"]), allow_other=True)["family"] == "unknown"
    for model in ("gemma-4", "qwen3-32b", "nemotron-super"):
        with pytest.raises(WriterRefused):
            check_writer(_Served(model, [model]), allow_other=True)
    assert classify("claude-haiku-5-5") == "allowed"


def _openai_client(tmp_path, models, replies):
    """An ``OpenAIChatClient`` whose ``/models`` lists ``models`` and whose POSTs pop ``replies``."""

    from heldout_bench.transport import OpenAIChatClient

    client = OpenAIChatClient("http://writer.invalid/v1", "inkling-2-mini", cache_dir=tmp_path / "cache")

    def request(method, path, body=None):
        if method == "GET":
            return {"data": models}
        return replies.pop(0)

    client._request = request
    return client


def _openai_reply(model, text="Note text."):
    return {"model": model, "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


def test_writer_guard_reads_root_and_response_model(tmp_path):
    # A served name aliasing denied weights is refused through its root.
    client = _openai_client(tmp_path, [{"id": "inkling-2-mini", "root": "Qwen/Qwen3-32B"}], [])
    with pytest.raises(WriterRefused):
        check_writer(client)
    # A root naming a fallback family needs the declaration; a bare weights path leaves the name's family.
    client = _openai_client(tmp_path, [{"id": "inkling-2-mini", "root": "meta-llama/Llama-4"}], [])
    with pytest.raises(WriterRefused):
        check_writer(client)
    assert check_writer(client, allow_other=True)["family"] == "fallback"
    client = _openai_client(tmp_path, [{"id": "inkling-2-mini", "root": "/weights/inkling-2-mini"}],
                            [_openai_reply("inkling-2-mini"), _openai_reply("/weights/inkling-2-mini"),
                             _openai_reply("qwen3-32b"), _openai_reply("llama-4")])
    identity = check_writer(client)
    assert identity["family"] == "allowed" and identity["root"] == "/weights/inkling-2-mini"
    messages = [{"role": "user", "content": "Write."}]
    sampling = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 50}
    assert client.complete(messages, seed=1, **sampling).text == "Note text."
    assert client.complete(messages, seed=2, **sampling).text == "Note text."
    # A response from another family (denied or a different class) is refused and never cached.
    for seed in (3, 4):
        with pytest.raises(WriterRefused):
            client.complete(messages, seed=seed, **sampling)
    assert len(list((tmp_path / "cache").glob("*/*.json"))) == 2


class _Tokens:
    def __init__(self):
        self.calls = []

    def token(self, *, force=False):
        self.calls.append(force)
        return f"tok{1 + sum(self.calls)}"


def _gateway(tmp_path, replies, **kwargs):
    """A gateway client whose POSTs pop ``replies`` (dicts, or HTTP status codes to raise)."""

    import urllib.error

    from heldout_bench.transport import DatabricksGatewayClient

    sent = []

    def post(url, headers, data):
        sent.append((url, dict(headers), json.loads(data)))
        reply = replies.pop(0)
        if isinstance(reply, int):
            raise urllib.error.HTTPError(url, reply, "x", {}, None)
        return reply

    client = DatabricksGatewayClient("ai_gateway_model_services_prod.lab_proj.lab_proj-claude-haiku-5-5",
                                     host="https://example.invalid/", cache_dir=tmp_path / "cache",
                                     tokens=_Tokens(), post=post, **kwargs)
    return client, sent


def _reply(text="Note body.", model="claude-haiku-5-5", stop="end_turn"):
    return {"model": model, "stop_reason": stop,
            "content": [{"type": "thinking", "thinking": "plan"}, {"type": "text", "text": text}],
            "usage": {"input_tokens": 100, "cache_read_input_tokens": 20, "output_tokens": 30}}


def test_databricks_gateway_client(tmp_path, monkeypatch):
    from heldout_bench import transport

    monkeypatch.setattr(transport.time, "sleep", lambda s: None)
    client, sent = _gateway(tmp_path, [_reply(), 429, _reply("Second.", stop="max_tokens"), 401, _reply("Third.")])
    assert check_writer(client) == {
        "model": client.model, "served": ["claude-haiku-5-5"], "family": "allowed",
        "transport": "databricks_ai_gateway_anthropic_messages", "effort": "low",
        "sampling": "provider default (temperature, top_p, and seed are not sent)"}
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "write"}]
    first = client.complete(messages, seed=1, temperature=0.8, top_p=0.95, max_tokens=4000)
    url, headers, body = sent[-1]
    assert url == "https://example.invalid/ai-gateway/anthropic/v1/messages"
    assert headers["Authorization"] == "Bearer tok1"
    assert set(body) == {"model", "max_tokens", "messages", "system", "output_config"}
    assert body["system"][0]["text"] == "SYS" and body["messages"] == [{"role": "user", "content": "write"}]
    assert (first.text, first.finish_reason, first.prompt_tokens, first.completion_tokens) == ("Second.", "length", 120, 30)
    # The cache returns the same completion without a request; another seed is a new request.
    again = client.complete(messages, seed=1, temperature=0.1, top_p=0.5, max_tokens=4000)
    assert again.cached and again.text == "Second."
    third = client.complete(messages, seed=2, temperature=0.8, top_p=0.95, max_tokens=4000)
    assert third.text == "Third." and client.tokens.calls[-2:] == [True, False]
    assert sent[-1][1]["Authorization"] == "Bearer tok2"
    assert len(sent) == 5

    other, _ = _gateway(tmp_path / "b", [_reply(), _reply(model="claude-sonnet-5-5")])
    check_writer(other)
    with pytest.raises(transport.GatewayError):
        other.complete(messages, seed=1, temperature=0.8, top_p=0.95, max_tokens=4000)
    bad, _ = _gateway(tmp_path / "c", [400])
    with pytest.raises(transport.GatewayError):
        bad.complete(messages, seed=1, temperature=0.8, top_p=0.95, max_tokens=4000)
    denied, _ = _gateway(tmp_path / "d", [_reply(model="qwen3-235b")])
    with pytest.raises(WriterRefused):
        check_writer(denied)

    config = tmp_path / "databrickscfg"
    config.write_text("[unity-gateway]\nhost = https://adb-1.example.invalid/\n")
    assert transport.databricks_host("unity-gateway", config) == "https://adb-1.example.invalid"
    with pytest.raises(transport.GatewayError):
        transport.databricks_host("missing", config)


# ---------------------------------------------------------------------------
# Mechanisms and projection


@pytest.fixture(scope="module")
def corpus():
    return sample_notes_only(CONTEXTS["dlbcl"], 1000, np.random.default_rng(1))


def _draw(corpus, mechanism, regime, cell="primary", seed=0):
    return build_draw(corpus.table, CONTEXTS["dlbcl"], dgp="d00", mechanism=mechanism, cell=cell,
                      regime=regime, generator="notes_only", rng=np.random.default_rng(seed))


@pytest.mark.parametrize("mechanism", ["V1", "V2", "V3", "V4", "V5", "S1", "S2", "S3"])
def test_null_regime_has_zero_effect_and_real_confounding(corpus, mechanism):
    draw = _draw(corpus, mechanism, "null")
    out = draw.evaluate(corpus.table)
    assert np.all(out["true_ite"] == 0)
    assert abs(draw.achieved["naive_bias"]) >= 0.04
    assert out["true_prop"].min() >= 0.03 and out["true_prop"].max() <= 0.97


@pytest.mark.parametrize("mechanism", ["V1", "V3"])
def test_regime_signs_on_subgroup_modifiers(corpus, mechanism):
    from scipy.special import logit

    for seed in range(3):
        benefit = _draw(corpus, mechanism, "benefit", seed=seed)
        g = modifier_value(corpus.table, CONTEXTS["dlbcl"], benefit.modifier) > 0
        ev = benefit.evaluate(corpus.table)
        ite = ev["true_ite"]
        tau_link = logit(ev["true_y1"]) - logit(ev["true_y0"])
        assert ite.max() < 0 and tau_link[g].mean() < tau_link[~g].mean()
        harm = _draw(corpus, mechanism, "harm", seed=seed)
        assert harm.evaluate(corpus.table)["true_ite"].min() >= 0
        crossover = _draw(corpus, mechanism, "crossover", seed=seed)
        g = modifier_value(corpus.table, CONTEXTS["dlbcl"], crossover.modifier) > 0
        ite = crossover.evaluate(corpus.table)["true_ite"]
        assert ite[~g].max() < 0 < ite[g].min()
        for draw in (benefit, harm, crossover):
            assert abs(draw.achieved["ate"]) <= 0.15 + 1e-9


def test_targets_and_prevalence(corpus):
    for seed in range(4):
        draw = _draw(corpus, "V1", "benefit", seed=seed)
        assert abs(draw.achieved["treat_rate"] - draw.targets["treat_rate"]) < 0.01
        assert abs(draw.achieved["control_risk"] - draw.targets["control_risk"]) < 0.01
        assert abs(draw.achieved["ite_sd"] - draw.targets["ite_sd"]) < 0.005
        assert abs(draw.modifier["prevalence"] - draw.modifier["prevalence_target"]) <= 0.01
    x = np.array([1, 1, 2, 2, 2, 3, 4, 5, 6, 7], dtype=float)
    cut, prevalence = choose_cut(x, "below", 0.25)
    assert (cut, prevalence) == (1.0, 0.2)


def test_draw_json_round_trip_and_positivity(corpus):
    draw = _draw(corpus, "V2", "crossover", cell="secondary_positivity", seed=3)
    copy = Draw.from_json(json.loads(json.dumps(draw.to_json())))
    a, b = draw.evaluate(corpus.table), copy.evaluate(corpus.table)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    mask = draw.positivity_mask(corpus.table)
    assert mask.any() and np.all(a["true_prop"][mask] == draw.positivity["treatment"])
    assert np.array_equal(a["true_in_overlap"], ~mask)
    sampled = draw.sample(corpus.table, np.random.default_rng(0))
    assert set(np.unique(sampled["treatment"])) <= {0, 1}
    assert np.all(sampled["treatment"][mask] == draw.positivity["treatment"])


def test_projection_reproduces_primary_truth_and_shrinks_unidentified(corpus):
    primary = _draw(corpus, "V1", "crossover", seed=1)
    truth = primary.evaluate(corpus.table)["true_ite"]
    assert np.array_equal(identified_ite(primary, corpus.table, np.random.default_rng(0)), truth)
    projected = projected_ite(primary, corpus.table, np.random.default_rng(0), generator="notes_only",
                              n_simulated=30_000)
    assert np.corrcoef(projected, truth)[0, 1] > 0.99
    latent = _draw(corpus, "V", "benefit", cell="secondary_latent", seed=2)
    truth = latent.evaluate(corpus.table)["true_ite"]
    projected = identified_ite(latent, corpus.table, np.random.default_rng(0), generator="notes_only",
                               n_simulated=30_000)
    assert 0.5 < np.corrcoef(projected, truth)[0, 1] < 0.999
    assert projected.std() < truth.std()
    with pytest.raises(ValueError, match="generator"):
        projected_ite(latent, corpus.table, np.random.default_rng(0), n_simulated=1_000)


def test_projection_simulates_longitudinal_worlds_for_longitudinal_corpora(corpus, monkeypatch):
    import heldout_bench.projection as projection

    calls = []

    def spy(context, n, rng, *, documentation_rng):
        calls.append(n)
        world = sample_notes_only(context, n, rng, documentation_rng=documentation_rng)
        assert all(p.documentation is not None for p in world.patients)
        return type("World", (), {"table": world.table})()

    monkeypatch.setattr(projection, "sample_longitudinal", spy)
    monkeypatch.setattr(projection, "LONGITUDINAL_CHUNK", 4_000)
    mnar = _draw(corpus, "V", "benefit", cell="secondary_mnar", seed=3)
    out = identified_ite(mnar, corpus.table, np.random.default_rng(0), generator="longitudinal",
                         n_simulated=10_000)
    assert calls == [4_000, 4_000, 2_000] and out.shape == (len(corpus.table),)


# ---------------------------------------------------------------------------
# QC and prompts


@pytest.mark.parametrize("check,text,expected", [
    ({"type": "negated", "terms": ["falls"], "patterns": []}, "No falls in six months.", True),
    ({"type": "negated", "terms": ["falls"], "patterns": []}, "No chest pain, reports two falls.", False),
    ({"type": "negated", "terms": ["falls"], "patterns": []}, "Falls: none.", True),
    ({"type": "affirmed", "terms": ["diabetes"], "patterns": []}, "PMH: HTN, diabetes, no CHF", True),
    ({"type": "affirmed", "terms": ["diabetes"], "patterns": []}, "No diabetes.", False),
    ({"type": "numeric", "value": 0.95, "decimals": 2, "terms": ["cr"], "factors": [1.0], "strict": True},
     "Cr 0.95 mg/dL", True),
    ({"type": "numeric", "value": 0.95, "decimals": 2, "terms": ["cr"], "factors": [1.0], "strict": True},
     "Cr 0.95 (prior Cr 1.10)", False),
    ({"type": "numeric", "value": 245.0, "decimals": 0, "terms": ["plt"], "factors": [1.0, 1000.0],
      "strict": True}, "Plt 245,000", True),
    ({"type": "numeric", "value": 4.0, "decimals": 1, "terms": ["albumin"], "factors": [1.0], "strict": True},
     "albumin 4", True),
])
def test_fact_checks(check, text, expected):
    assert check_fact(check, text) is expected


def test_unlisted_lab_values_are_flagged():
    from heldout_bench.scaffold import Fact, NoteSpec, numeric_check

    note = NoteSpec(index=0, day=-5, note_type="progress",
                    facts=[Fact("lab:creatinine:0", "causal", "creatinine", "Serum creatinine 0.95 mg/dL",
                                numeric_check(0.95, 2, ("creatinine", "cr"), strict=True))])
    assert check_note(note, "Cr 0.95 mg/dL. Lungs clear.", []).passed
    assert check_note(note, "Cr 0.95 mg/dL, WBC 7.2, albumin 3.1", []).unlisted == ["albumin", "wbc"]
    assert check_note(note, "Cr 0.95 mg/dL. ECOG 1.", []).unlisted == ["ecog"]


def test_denials_of_present_findings_are_flagged():
    from heldout_bench.qc import contradiction_checks
    from heldout_bench.scaffold import NotePlan, NoteSpec, binary_facts, medication_text
    from heldout_bench.world import COMORBIDITIES, DEFICITS

    items = {item.name: item for item in (*COMORBIDITIES, *DEFICITS)}
    first = NoteSpec(index=0, day=-30, note_type="consult",
                     facts=[binary_facts(items["weight_loss"], True, "deficit"),
                            binary_facts(items["limited_support"], True, "deficit"),
                            binary_facts(items["heart_failure"], True, "comorbidity"),
                            binary_facts(items["prior_mi"], False, "comorbidity")])
    second = NoteSpec(index=1, day=-5, note_type="progress")
    plan = NotePlan("p", "cll", "first line", [first, second])
    opposite = contradiction_checks(plan)
    # Present findings must not be denied; an absent comorbidity must not be affirmed.
    assert set(opposite) == {"weight_loss", "limited_support", "heart_failure", "prior_mi"}
    assert check_note(second, "PMH notable for a prior MI.", [], opposite).contradicted == ["prior_mi"]
    assert check_note(second, "Lives with his wife.", [], opposite).contradicted == ["limited_support"]
    assert check_note(second, "Social: adequate family support.", [], opposite).contradicted == ["limited_support"]
    assert check_note(second, "Denies fevers, night sweats, or weight loss.", [], opposite).contradicted == ["weight_loss"]
    assert check_note(second, "No CHF exacerbation history; HF noted.", [], opposite).contradicted == ["heart_failure"]
    for text in ("Report any weight loss or fevers.", "No MI. No chest pain.", "Fall precautions reviewed.",
                 "Lives with a dog at home.", "No family support nearby."):
        assert check_note(second, text, [], opposite).passed, text
    # The note carrying the fact is checked by the fact itself; abbreviations satisfy the facts.
    assert check_note(first, "Unintentional wt loss >5% in 6 months. PMH: HF. Denies prior MI. Lives alone.", [],
                      opposite).passed
    assert medication_text(1) == "takes 1 prescription medication daily"
    assert medication_text(4) == "takes 4 prescription medications daily"


def test_forbidden_content_and_prompts():
    patterns = forbidden_patterns("hnscc")
    assert find_forbidden("eGFR 55; plan to start cisplatin", patterns)
    assert not find_forbidden("left arm swelling; creatinine 0.9", patterns)
    for key, context in CONTEXTS.items():
        world = sample_notes_only(context, 12, np.random.default_rng(2))
        for i in range(12):
            plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
            assert ordering_ok(plan)
            for note in plan.notes:
                for message in note_messages(plan, note):
                    assert not find_forbidden(message["content"], forbidden_patterns(key))
                    assert "true_" not in message["content"]


# ---------------------------------------------------------------------------
# Rendering


def _flaky(drop: str, fix_after: int | None):
    """Echo writer that omits facts containing ``drop`` until ``fix_after`` repairs."""

    def respond(messages, seed):
        attempt = sum(m["role"] == "assistant" for m in messages)
        text = echo_note(messages, seed)
        if fix_after is None or attempt < fix_after:
            text = "\n".join(line for line in text.splitlines() if drop not in line)
        return text

    return respond


def test_render_repairs_drops_and_resumes_from_cache(tmp_path):
    world = sample_notes_only(CONTEXTS["mesothelioma"], 4, np.random.default_rng(3))
    plan = build_plan(world, 0, "p0", np.random.default_rng(0))
    fixed = render_patient(plan, FakeChatClient(_flaky("ECOG", 1)), "mesothelioma", 7)
    assert fixed.kept and fixed.repairs >= 1
    dropped = render_patient(plan, FakeChatClient(_flaky("ECOG", None)), "mesothelioma", 7,
                             RenderSettings(max_repairs=2))
    assert not dropped.kept and any(f.startswith("ecog") for f in dropped.failure["failed"])

    first = FakeChatClient(echo_note, cache_dir=tmp_path / "cache")
    a = render_patient(plan, first, "mesothelioma", 7)
    second = FakeChatClient(lambda m, s: "WRONG", cache_dir=tmp_path / "cache")
    b = render_patient(plan, second, "mesothelioma", 7)
    assert second.calls == 0 and a.texts == b.texts and b.cached == b.requests
    assert NotePlan.from_json(json.loads(json.dumps(plan.to_json()))) == plan


# ---------------------------------------------------------------------------
# Longitudinal modalities


def test_longitudinal_rows_pass_the_events_readers_and_notes_match_modalities():
    from oci.longitudinal import events

    world = sample_longitudinal(CONTEXTS["aml_older"], 40, np.random.default_rng(4))
    for i in range(40):
        columns = modality_columns(world, i)
        for name in ("labs", "encounters", "vitals", "pros"):
            events.event_times(columns[name])
        for event in columns["labs"]:
            events.lab_features(event)
            if event["panel"] != "LDH":
                events.lab_features(event, strict=True)
        for event in columns["pros"]:
            events.pro_features(event, strict=True)
        events.patient_summary_vector({**columns, "notes": []})
        plan = build_plan(world, i, f"p{i}", np.random.default_rng(i))
        assert ordering_ok(plan)
        rec = world.patients[i]
        for note in plan.notes:
            values = rec.labs_on(note.day)
            for fact in note.facts:
                if fact.fact_id.startswith("lab:"):
                    from heldout_bench.world import LABS

                    assert values[LABS[fact.variable].component] == fact.check["value"]
        assert render_patient(plan, FakeChatClient(echo_note), "aml_older", i).kept
    table = world.table
    assert table["ldh"].notna().all()
    assert np.array_equal(table["pro_fatigue"].notna().to_numpy(), table["has_pro_modality"].to_numpy() == 1)
    assert table["ecog"].between(0, 4).all()


# ---------------------------------------------------------------------------
# Drop rule


def test_finalize_and_verify_fail_closed_on_the_drop_rule(tmp_path):
    from heldout_bench.documentation import VERSION
    from heldout_bench.export import ExportError, arm_paths, drop_rule, finalize_arm, verify_arm

    paths = arm_paths("pilot", tmp_path / "inputs")
    corpus = paths.input_dir / "longitudinal" / "cll_01"
    corpus.mkdir(parents=True)

    def write(rendered, dropped):
        (corpus / "corpus.json").write_text(json.dumps({
            "generator": "longitudinal", "corpus": "cll_01", "writer": {"model": "fake-echo"},
            "documentation_version": VERSION,
            "patients_rendered": rendered, "patients_kept": rendered - dropped, "patients_dropped": dropped,
            "drop_rule_met": dropped <= 0.10 * rendered}))

    write(100, 11)
    (paths.input_dir / "manifest.json").write_text("{}")
    with pytest.raises(ExportError, match="no manifest written"):
        finalize_arm(paths)
    assert not (paths.input_dir / "manifest.json").exists()
    write(100, 10)
    manifest = finalize_arm(paths)
    assert manifest["drop_rule"] == {"max_drop_fraction": 0.10, "met": True,
                                     "corpora": {"longitudinal/cll_01": {"drop_fraction": 0.10, "met": True}}}
    # verify refuses a manifest whose drop rule fails or is missing, whatever its flag says.
    qc = {"longitudinal/cll_01": {"patients_rendered": 100, "patients_kept": 80, "patients_dropped": 20,
                                  "drop_rule_met": True}}
    assert not drop_rule(qc)["met"]
    for record in ({"qc": qc, "drop_rule": {"met": True}}, {"qc": manifest["qc"]}):
        (paths.input_dir / "manifest.json").write_text(json.dumps({"files": {}, "corpora": [], **record}))
        with pytest.raises(ExportError, match="drop rule"):
            verify_arm(paths)


# ---------------------------------------------------------------------------
# Corpus sizes


def test_arm_corpora_have_geometric_pools_dealt_across_contexts():
    for arm, count, kept in (("validation", 8, 67_820), ("test_iid", 12, 99_710), ("test_shift", 12, 99_710)):
        cfg = registry.ARMS[arm]
        pools = cfg.pool_sizes()
        assert list(pools) == [corpus for _, _, corpus in cfg.corpora()] and len(pools) == count
        ranked = sorted(pools.values())
        assert ranked == registry.geometric_pool_sizes(count, *registry.POOL_RANGE)
        assert ranked[0] == 2000 and ranked[-1] == 20000 and len(set(ranked)) == count
        assert all(n % 10 == 0 for n in ranked)
        assert sum(cfg.needed(corpus) for corpus in pools) == kept
        # Every context holds one pool from each rank tier, so it spans small to large pools.
        n_ctx = len(cfg.contexts)
        for context in cfg.contexts:
            tiers = sorted(ranked.index(n) // n_ctx for c, n in pools.items() if c.startswith(context + "_"))
            assert tiers == list(range(cfg.corpora_per_context))
        assert pools == cfg.pool_sizes()  # deterministic
        for corpus, pool in pools.items():
            sizes = cfg.cohort_sizes(corpus)
            assert sizes[-1] == pool and list(sizes[:-1]) == [n for n in registry.CONTEXT_SIZES if n < pool]
    assert registry.ARMS["validation"].cohort_sizes(
        next(c for c, n in registry.ARMS["validation"].pool_sizes().items() if n == 20000)
    ) == (100, 200, 400, 800, 2000, 5000, 10000, 20000)
    # A one-size arm keeps one pool per corpus; the pilot is unchanged.
    assert registry.ARMS["pilot"].pool_sizes() == {"cll_01": 40, "cll_02": 40}
    assert registry.ARMS["pilot"].cohort_sizes("cll_01") == (20, 40)
    uniform = registry.ArmConfig("validation", ("hnscc",), 1, 1100, context_sizes=(100, 200, 400, 800, 2000, 5000))
    assert uniform.cohort_sizes("hnscc_01") == (100, 200, 400, 800, 2000, 5000)
    with pytest.raises(KeyError):
        uniform.pool_size_of("dlbcl_01")


def test_context_cohorts_are_disjoint_while_they_fit_then_overlap():
    from heldout_bench.export import ExportError, context_cohorts

    pool = [f"p{i:03d}" for i in range(100)]
    treatment = {p: i % 2 for i, p in enumerate(pool)}
    cohorts = context_cohorts(pool, (80, 10, 20, 40, 100), treatment, np.random.default_rng(3))
    assert [c["n_ctx"] for c in cohorts] == [10, 20, 40, 80, 100]
    small = [set(c["context_ids"]) for c in cohorts[:3]]
    assert not (small[0] & small[1]) and not (small[0] & small[2]) and not (small[1] & small[2])
    order = cohorts[0]["context_ids"] + cohorts[1]["context_ids"] + cohorts[2]["context_ids"]
    assert cohorts[3]["context_ids"][:70] == order  # first 80 of the same permutation
    assert set(cohorts[4]["context_ids"]) == set(pool)
    # Sizes that fit as disjoint blocks below a whole-pool cohort reproduce the earlier rule exactly.
    rng_new, rng_old = np.random.default_rng(11), np.random.default_rng(11)
    new = context_cohorts(pool, (10, 20, 40, 100), treatment, rng_new)
    perm = [pool[i] for i in rng_old.permutation(len(pool))]
    assert [c["context_ids"] for c in new] == [perm[:10], perm[10:30], perm[30:70], perm]
    with pytest.raises(ExportError, match="do not fit"):
        context_cohorts(pool, (10, 101), treatment, np.random.default_rng(0))


def test_block_bound_covers_the_largest_corpus():
    from heldout_bench.export import (
        BLOCK_STRIDE,
        MAX_DROP_FRACTION,
        ExportError,
        max_blocks,
    )

    assert max_blocks(5200, 1100) == 8 and max_blocks(60, 60) == 8
    blocks = max_blocks(20200, 1100)
    assert blocks == 23
    # Every block but the spares dropping the largest allowed fraction still reaches the corpus.
    assert (blocks - 2) * int(1100 * (1 - MAX_DROP_FRACTION)) >= 20200
    assert (blocks - 1) * BLOCK_STRIDE + 1100 < 2**31
    with pytest.raises(ExportError, match="stride"):
        max_blocks(100, BLOCK_STRIDE)


def test_skip_reasoning_checks_server_and_only_caches_visible_answers(tmp_path):
    import json

    from heldout_bench.transport import (
        SKIP_REASONING_FIELDS,
        OpenAIChatClient,
        clean_text,
    )

    assert clean_text("trace</think> note") == "note"
    assert clean_text("before<think>truncated") == "before"
    analysis = "<|channel|>analysis<|message|>trace<|end|>"
    assert clean_text(analysis) == ""
    assert clean_text(analysis + "<|start|>assistant<|channel|>final<|message|>note<|return|>") == "note"
    name = "inkling-2-mini"
    with pytest.raises(ValueError):
        OpenAIChatClient("", name, skip_reasoning=True, extra_body={"continue_final_message": True})
    extra = {"template": {"a": 1}}
    client = OpenAIChatClient("", name, cache_dir=tmp_path, skip_reasoning=True, extra_body=extra)
    extra["template"]["a"] = 2
    assert client.describe()["extra_body"]["template"]["a"] == 1
    calls = []
    separate = _openai_reply(name)
    separate["choices"][0]["message"]["reasoning_content"] = "trace"
    replies = [_openai_reply(name, "OK"), _openai_reply(name, "<think>trace</think>Note text."),
               _openai_reply(name, None), separate, _openai_reply(name)]

    def request(method, path, body=None):
        if method == "GET":
            return {"data": [{"id": name}]}
        calls.append(json.loads(body))
        return replies.pop(0)

    client._request = request
    assert check_writer(client)["skip_reasoning"] and calls[0]["max_tokens"] == 16
    assert all(calls[0][k] == v for k, v in SKIP_REASONING_FIELDS.items())
    assert calls[0]["messages"][-1] == {"role": "assistant", "content": ""}
    kw = {"temperature": 0.1, "seed": 1, "max_tokens": 50, "top_p": 0.95}
    for invalid in ([], [{"role": "assistant"}]):
        with pytest.raises(ValueError):
            client.complete(invalid, **kw)
    msg = [{"role": "user", "content": "Write."}]
    # Tagged content rejects the reply before caching. Empty answers also stay out of the cache.
    for error in (WriterRefused, RuntimeError):
        with pytest.raises(error):
            client.complete(msg, **kw)
        assert not list(tmp_path.rglob("*.json"))
    # A reasoning block returned apart from the answer is dropped and counted, also from the cache.
    first, again = client.complete(msg, **kw), client.complete(msg, **kw)
    assert (first.text, first.cached, first.reasoning_dropped) == ("Note text.", False, True)
    assert (again.text, again.cached, again.reasoning_dropped) == ("Note text.", True, True)
    plain = client.complete(msg, **{**kw, "seed": 2})
    assert not plain.cached and not plain.reasoning_dropped and client.complete(msg, **{**kw, "seed": 2}).cached
    client.skip_reasoning = False
    replies.append(_openai_reply(name, "trace</think>new"))
    assert client.complete(msg, **{**kw, "seed": 3}).text == "new"
    # The writer check's probe stays strict: a separate reasoning block refuses the writer.
    client.skip_reasoning = True
    replies.append(separate)
    with pytest.raises(WriterRefused):
        check_writer(client)


def test_skip_reasoning_rejects_reasoning_only_and_replaces_tagged_cache(tmp_path):
    from heldout_bench.transport import ReasoningRejected

    model = "inkling-2-mini"
    hidden = _openai_reply(model, None)
    hidden["choices"][0]["message"]["reasoning"] = "must never be stored"
    replies = [hidden, _openai_reply(model), _openai_reply(model, "Replacement.")]
    client = _openai_client(tmp_path, [{"id": model}], replies)
    client.skip_reasoning = True
    messages = [{"role": "user", "content": "Write."}]
    settings = dict(temperature=1.0, top_p=1.0, seed=40, max_tokens=120)
    with pytest.raises(ReasoningRejected) as error:
        client.complete(messages, **settings)
    assert not error.value.usage.text and error.value.usage.completion_tokens == 2
    assert not list(tmp_path.rglob("*.json"))

    client.complete(messages, **settings)
    path, = tmp_path.rglob("*.json")
    cached = json.loads(path.read_text())
    cached["text"] = "<think>trace</think>Do not reuse."
    path.write_text(json.dumps(cached))
    fresh = client.complete(messages, **settings)
    assert fresh.text == "Replacement." and not fresh.cached
    assert client.complete(messages, **settings).cached
    assert "trace" not in path.read_text()


def test_writer_probe_and_prompt_opened_channels():
    from heldout_bench.transport import OpenAIChatClient, clean_text
    model = "thinkingmachines/Inkling-2-Mini"
    client = OpenAIChatClient("", model, skip_reasoning=True)
    channel = "trace<|END|><|START|>assistant<|CHANNEL|>final<|MESSAGE|>OK<|END|>"
    assert clean_text(channel) == "OK"
    for text in ("  \nOK", " ", "<think>trace</think>OK", channel):
        def request(method, path, body):
            assert json.loads(body)["max_tokens"] == 16
            return _openai_reply(model, text)
        client._request = request
        if text.strip() == "OK":
            client.probe_skip_reasoning()
        else:
            with pytest.raises(WriterRefused):
                client.probe_skip_reasoning()


def test_empty_gateway_answer_is_not_cached(tmp_path):
    from heldout_bench.transport import GatewayError
    client, calls = _gateway(tmp_path, [_reply(), _reply("  "), _reply("OK")])
    check_writer(client)
    messages = [{"role": "user", "content": "write"}]
    kw = dict(seed=3, temperature=0.8, top_p=0.95, max_tokens=200)
    with pytest.raises(GatewayError, match="no visible"):
        client.complete(messages, **kw)
    assert client.complete(messages, **kw).text == "OK"
    assert len(calls) == 3


def test_render_settings_validate_python_scales():
    for value in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            RenderSettings(narrative_length_scale=value)
        with pytest.raises(ValueError):
            RenderSettings(narrative_length_scale_type=(("consult", value),))
    for keys in (("unknown",), ("consult", "consult")):
        with pytest.raises(ValueError):
            RenderSettings(narrative_length_scale_type=tuple((key, 1.0) for key in keys))


@pytest.mark.parametrize("seed", [0, 2, 8, 18, 42])
def test_strengthening_null_draw_preserves_continuous_control_mean(corpus, seed):
    draw = build_draw(
        corpus.table, CONTEXTS["dlbcl"], dgp="d00", mechanism="V1", cell="primary",
        regime="null", generator="notes_only", rng=np.random.default_rng(seed), outcome_type="continuous",
    )
    assert draw.achieved["control_mean"] == pytest.approx(draw.targets["control_mean"])
    np.testing.assert_array_equal(draw.evaluate(corpus.table)["true_ite"], 0.)


def test_rmst_nulls_align_interactions_and_preserve_overlap(corpus, monkeypatch):
    from heldout_bench import mechanisms as m

    original = m._strengthen_null_confounding
    before = {}

    def record(draw, table, treat_rate_target, min_bias, target_mean):
        out = draw.evaluate(table)
        m0 = out["true_y0"]
        assert min_bias <= .15 * np.std(m0)
        assert min_bias <= .25 * (180 - np.mean(m0))
        before["clip"] = m._propensity_clip_fraction(out["true_prop"], out["true_in_overlap"])
        before["coefs"] = [t.coef for t in draw.treatment_terms]
        # Exercise alignment and the amplification cap even with an unattainable target.
        original(draw, table, treat_rate_target, 1e6, target_mean)

    monkeypatch.setattr(m, "_strengthen_null_confounding", record)
    checked = nonlinear = 0
    for seed in range(15):
        draw = build_draw(
            corpus.table, CONTEXTS["dlbcl"], dgp="d00", mechanism="V1", cell="primary",
            regime="null", generator="notes_only", rng=np.random.default_rng(seed), outcome_type="rmst",
            rmst_design={"horizon": 180, "pattern": "exponential"},
        )
        assert draw.achieved["propensity_clip_fraction"] <= max(.05, before["clip"])
        assert draw.achieved["treat_rate"] == pytest.approx(draw.targets["treat_rate"])
        assert draw.achieved["ite_sd"] == 0.
        assert all(abs(t.coef / c) < 2. for t, c in zip(draw.treatment_terms, before["coefs"], strict=True))
        assert abs(draw.outcome_linear_predictor(corpus.table).mean()) < 1e-8
        by_name = {t.name: t for t in draw.outcome_terms}
        for it in draw.outcome_interactions:
            expected = m.make_interaction(corpus.table, draw.context_spec, by_name[it.a.name], by_name[it.b.name], it.coef)
            assert it == expected
            checked += 1
            nonlinear += it.a.shape != "linear" or it.b.shape != "linear"
    assert checked and nonlinear


def test_rmst_exported_hints_only_use_structural_modifiers(corpus):
    from heldout_bench.export import _draw_roles

    draw = build_draw(
        corpus.table, CONTEXTS["dlbcl"], dgp="d00", mechanism="V1", cell="primary",
        regime="benefit", generator="notes_only", rng=np.random.default_rng(43), outcome_type="rmst",
    )
    draw.delta0, draw.delta1 = -.5, 0.
    assert np.std(draw.evaluate(corpus.table)["true_ite"]) > 0.
    conf, modifiers = _draw_roles(draw)
    assert conf and not modifiers
    draw.delta1 = .2
    assert _draw_roles(draw)[1] == {draw.modifier["source"]}


@pytest.mark.parametrize("variance", ["constant", "prognosis", "arm_and_prognosis"])
def test_continuous_population_scale_includes_both_arms(corpus, variance):
    from causal_programs.continuous import noise_sd

    draw = build_draw(
        corpus.table, CONTEXTS["dlbcl"], dgp="d00", mechanism="V1", cell="primary",
        regime="benefit", generator="notes_only", rng=np.random.default_rng(43), outcome_type="continuous",
        continuous_design={"variance": variance, "noise": "gaussian"},
    )
    out = draw.evaluate(corpus.table)
    params = draw.outcome_params
    x = (out["true_y0"] - params["control_mean"]) / params["unit"]
    p = out["true_prop"]
    second = sum(w * (out[f"true_y{a}"] ** 2 + noise_sd(params, x, a) ** 2)
                 for a, w in enumerate([1 - p, p]))
    mean = (out["true_y0"] + p * out["true_ite"]).mean()
    expected = np.sqrt(second.mean() - mean**2)
    assert params["population_outcome_sd"] == pytest.approx(expected)
    assert draw.achieved["outcome_scale"] == pytest.approx(expected)


def test_rmst_covariate_censoring_uses_recorded_covariate(corpus, monkeypatch):
    from causal_programs import rmst

    table = corpus.table.copy()
    draw = build_draw(
        table, CONTEXTS["dlbcl"], dgp="d00", mechanism="V1", cell="primary", regime="benefit",
        generator="notes_only", rng=np.random.default_rng(43), outcome_type="rmst",
        rmst_design={"censoring": "covariate"},
    )
    scores = []
    original = rmst.sample_followup

    def capture(*args, **kwargs):
        scores.append(kwargs["censor_score"].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(rmst, "sample_followup", capture)
    draw.sample(table, np.random.default_rng(1))
    table["latent_frailty"] = 10.
    draw.sample(table, np.random.default_rng(1))
    np.testing.assert_array_equal(scores[0], scores[1])
    assert np.std(scores[0]) > 0.
