"""Clinical-concept catalog: discovery, definitions, merging, coverage audit, freeze.

Reuses Stage 2's prompts, validators, and mixed-batch merging. Reads notes of
discovery patients only, and never treatments, outcomes, the generating
variables, or causal roles.
"""
from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import EMBEDDING_MODEL, EMBEDDING_REVISION, CatalogConfig
from .extraction import extract
from .llm import LanguageModel


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] catalog: {message}", flush=True)


def make_chunks(frame: pd.DataFrame, tokenizer: Any, limit: int) -> list[dict[str, Any]]:
    """Lossless token-bounded chunks with patient and character-span identifiers."""

    from oci.models.hierarchical_transformer_extractor import split_text_to_token_bounded_chunks

    chunks = []
    for patient, text in zip(frame["patient_id"], frame["text"]):
        start = 0
        for piece in split_text_to_token_bounded_chunks(text, tokenizer, limit):
            chunks.append({"packet_id": f"{patient}:{start}-{start + len(piece)}", "patient_id": patient,
                           "char_start": start, "char_end": start + len(piece), "text": piece})
            start += len(piece)
        if start != len(text):
            raise RuntimeError("chunking changed the note")
    return chunks


def discover(chunks: Sequence[Mapping[str, Any]], model: LanguageModel, *, audit: bool,
             repairs: int) -> tuple[list[dict[str, Any]], int]:
    """Atomic concepts per chunk; ``audit`` uses the unmapped-concept review prompt."""

    from oci.inference.plain_handoff_stage2 import _validate_discovery
    from oci.inference.stage2_clinical_prompts import messages

    def one(chunk: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        request = (messages("02_audit_unmapped", "Clinical excerpts\n\n" + chunk["text"]) if audit else
                   messages("01_discover", "Identify the clinical variables supported by these excerpts using the "
                            "instructions above.\n\n<clinical_excerpts>\n<excerpt>\n" + chunk["text"]
                            + "\n</excerpt>\n</clinical_excerpts>"))
        reply, _ = model.validated(request, lambda value: _validate_discovery(value, packet_id=chunk["packet_id"]),
                                   max_tokens=3000, repairs=repairs)
        return None if reply is None else reply["concepts"]

    replies = model.map(one, chunks)
    found = []
    for chunk, concepts in zip(chunks, replies):
        for concept in concepts or []:
            found.append({"name": concept["name"], "description": concept["description"],
                          "basis": concept["evidence_rationale"], "uncertainty": concept["caveats"],
                          "packet_id": chunk["packet_id"], "patient_id": chunk["patient_id"],
                          "stage": "audit" if audit else "discovery"})
    return found, sum(reply is None for reply in replies)


def define(candidates: Sequence[Mapping[str, Any]], texts: Mapping[str, str], model: LanguageModel,
           config: CatalogConfig, prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Define or decompose each exact-name candidate group; returns (pool entries, dropped groups)."""

    from oci.inference.plain_handoff_stage2 import _define_or_decompose_prompt
    from oci.inference.stage2_variable_ontology import validate_definition_response

    groups: dict[str, list[Mapping[str, Any]]] = {}
    for candidate in candidates:
        groups.setdefault(candidate["name"], []).append(candidate)
    names = sorted(groups)

    def one(name: str) -> tuple[Any, list[str]]:
        rows = groups[name]
        packets = list(dict.fromkeys(row["packet_id"] for row in rows))[:config.evidence_excerpts]
        prompt = _define_or_decompose_prompt(
            feature_name=name, descriptions=[row["description"] for row in rows],
            rationales=[row["basis"] for row in rows], supporting_evidence=[texts[p] for p in packets])
        return model.validated(prompt, validate_definition_response, max_tokens=4000, repairs=config.max_repairs)

    entries, dropped = [], []
    for number, (name, (reply, problems)) in enumerate(zip(names, model.map(one, names)), start=1):
        packets = list(dict.fromkeys(row["packet_id"] for row in groups[name]))
        if reply is None:
            dropped.append({"candidate": name, "supporting_packets": len(packets), "problems": problems})
            continue
        for part, variable in enumerate(reply["variables"], start=1):
            entry_id = f"{prefix}{number:04d}_{part:02d}"
            entries.append({
                "entry_id": entry_id, "definition": dict(variable), "locked": False, "explicit_feature": None,
                "origin_variable_ids": [entry_id], "origin_candidate_ids": [name],
                "supporting_packet_ids": packets, "supporting_architectures": ["atomic_discovery"],
                "label_map": {f"{entry_id}|{label}": label for label in variable["categories"]}})
    return entries, dropped


class _Embedder:
    def __init__(self) -> None:
        self.model = None

    def __call__(self, texts: Sequence[str], name: str, device: str) -> np.ndarray:
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(name, device=device, revision=EMBEDDING_REVISION)
        return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def valid_merge_groups(value: Any, members: Mapping[str, Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Apply Stage 2's merge validator to each proposed group; returns (valid groups, problems).

    Stage 2 rejects a whole reply for one invalid group. Qwen3-8B often adds
    single-member groups to otherwise valid replies, so those are dropped as
    no-ops, and every other group is accepted or rejected on its own.
    """

    from oci.inference.stage2_variable_ontology import validate_merge_response

    groups = value.get("groups") if isinstance(value, Mapping) else None
    if not isinstance(groups, list):
        raise ValueError("groups must be an array")
    valid, problems, used = [], [], set()
    for group in groups:
        ids = group.get("members") if isinstance(group, Mapping) else None
        if isinstance(ids, list) and len(ids) < 2:
            continue
        try:
            checked = validate_merge_response({"groups": [group]}, members=members)["groups"][0]
        except ValueError as error:
            problems.append(str(error))
            continue
        if used & set(checked["members"]):
            problems.append("an identifier belongs to more than one group")
            continue
        used |= set(checked["members"])
        valid.append(checked)
    return valid, problems


def consolidate(entries: list[dict[str, Any]], model: LanguageModel, config: CatalogConfig, *, seed: int,
                prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge variables that measure the same thing, in mixed batches, until merging stops paying."""

    from oci.inference.plain_handoff_stage2 import _harmonized_merge_prompt
    from oci.inference.stage2_candidate_consolidation import (
        CandidateConsolidationPolicy, CandidateEmbeddingCache, diminishing_returns, mixed_batches)
    from oci.inference.stage2_variable_ontology import (
        apply_merge_groups, coalesce_exact_duplicates, embedding_text, merge_listing, pool_view_name)

    policy = CandidateConsolidationPolicy(embedding_model=EMBEDDING_MODEL)
    cache = CandidateEmbeddingCache(None, policy, _Embedder())
    rounds: list[dict[str, Any]] = []
    for number in range(1, config.max_merge_rounds + 1):
        before = len(entries)
        entries, exact = coalesce_exact_duplicates(entries, entry_prefix=f"{prefix}x{number}")
        groups = sorted(({"name": pool_view_name(entry), "entry": entry} for entry in entries),
                        key=lambda group: group["name"])
        if len(groups) < 2:
            break
        embeddings = (cache.matrix([embedding_text(group["entry"]) for group in groups])
                      if len(groups) > config.merge_batch_size else None)
        batches, orderings = mixed_batches(groups, batch_size=config.merge_batch_size, round_number=number,
                                           seed=seed, policy=policy, embeddings=embeddings)

        def one(batch: Sequence[Mapping[str, Any]]) -> tuple[Any, list[str]]:
            members = [group["entry"] for group in batch]
            identifiers = merge_listing(members)[1]
            if len(members) < 2:
                return {"groups": []}, []
            best: dict[str, Any] = {"groups": None}

            def validate(value: Any) -> dict[str, Any]:
                valid, problems = valid_merge_groups(value, dict(zip(identifiers, members)))
                if best["groups"] is None or len(valid) > len(best["groups"]):
                    best["groups"] = valid
                if problems:
                    raise ValueError("; ".join(problems))
                return {"groups": valid}

            reply, problems = model.validated(_harmonized_merge_prompt(entries=members), validate, max_tokens=5000,
                                              repairs=config.merge_repairs)
            return (reply or (best if best["groups"] is not None else None)), problems

        output, merges, failed, rejected = [], list(exact), 0, []
        for index, (batch, (reply, problems)) in enumerate(zip(batches, model.map(one, batches)), start=1):
            members = [group["entry"] for group in batch]
            rejected += problems
            if reply is None:
                failed += 1
                output += members
                continue
            merged, summaries = apply_merge_groups(members, merge_listing(members)[1], reply,
                                                   entry_prefix=f"{prefix}m{number}_{index:03d}")
            output += merged
            merges += summaries
        entries = output
        rounds.append({"round": number, "input_groups": before, "output_groups": len(entries),
                       "validation_fallback_batches": failed, "orderings": orderings, "merges": merges,
                       "rejected_proposals": rejected})
        _log(f"merge round {number}: {before} -> {len(entries)} variables, {failed} of {len(batches)} batches invalid")
        if diminishing_returns(rounds, policy) or (orderings == ["complete_pool"] and not merges):
            break
    return entries, rounds


def build_catalog(discovery: pd.DataFrame, tokenizer: Any, model: LanguageModel, config: CatalogConfig, *,
                  seed: int) -> dict[str, Any]:
    """The complete catalog procedure on the discovery patients' notes."""

    from oci.inference.stage2_variable_ontology import feature_from_entry, unique_feature_names

    if set(discovery.columns) != {"patient_id", "text"}:
        raise ValueError("catalog discovery may read only patient_id and text")
    order = np.random.default_rng(np.random.SeedSequence([int(seed), 7400])).permutation(len(discovery))
    held = int(round(config.audit_fraction * len(discovery)))
    audit_rows, main_rows = np.sort(order[:held]), np.sort(order[held:])
    main = make_chunks(discovery.iloc[main_rows], tokenizer, config.chunk_tokens)
    audit = make_chunks(discovery.iloc[audit_rows], tokenizer, config.chunk_tokens)
    texts = {chunk["packet_id"]: chunk["text"] for chunk in [*main, *audit]}

    candidates, failed = discover(main, model, audit=False, repairs=config.max_repairs)
    discovery_usage = dict(model.usage)
    _log(f"{len(candidates)} candidates, {len({c['name'] for c in candidates})} names, {failed} failed chunks")
    entries, dropped = define(candidates, texts, model, config, "d")
    _log(f"{len(entries)} variables defined, {len(dropped)} names dropped")
    entries, rounds = consolidate(entries, model, config, seed=seed, prefix="a")

    # Coverage audit on notes the catalog has not seen: names behind no
    # current variable (never proposed, or lost at definition) are new; those that merge with a catalog variable
    # were already covered, and the rest are added.
    proposed = {candidate["name"] for candidate in candidates}
    known = {origin for entry in entries for origin in entry["origin_candidate_ids"]}
    audited, audit_failed = discover(audit, model, audit=True, repairs=config.max_repairs)
    unmapped = [candidate for candidate in audited if candidate["name"] not in known]
    extra, audit_dropped = define(unmapped, texts, model, config, "u")
    if extra:
        entries, audit_rounds = consolidate([*entries, *extra], model, config, seed=seed + 1, prefix="b")
    else:
        audit_rounds = []
    audit_names = {candidate["name"] for candidate in unmapped}
    added = [entry["definition"]["name"] for entry in entries if set(entry["origin_candidate_ids"]) <= audit_names]

    names = unique_feature_names(entries)
    entries = sorted(entries, key=lambda entry: names[entry["entry_id"]])
    features = [feature_from_entry(entry, name=names[entry["entry_id"]]) for entry in entries]

    # Eligibility, as Stage 2's informativeness filter but on discovery patients.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7500]))
    pilot_rows = np.sort(rng.choice(len(discovery), min(config.pilot_patients, len(discovery)), replace=False))
    pilot = extract(discovery.iloc[pilot_rows], features, model, per_request=config.variables_per_request)
    report = []
    for entry, feature in zip(entries, features):
        observed = pilot.loc[pilot[f"{feature['name']}__state"] == "observed", feature["name"]]
        fraction, distinct = len(observed) / len(pilot), int(observed.nunique())
        eligible = fraction >= config.min_informative_fraction and distinct >= 2
        report.append({"name": feature["name"], "eligible": eligible, "pilot_observed_fraction": fraction,
                       "pilot_distinct_values": distinct, "origin_candidates": entry["origin_candidate_ids"],
                       "supporting_packets": entry["supporting_packet_ids"]})
    keep = {row["name"] for row in report if row["eligible"]}
    return {
        "features": [feature for feature in features if feature["name"] in keep],
        "all_features": features, "variables": report,
        "candidates": candidates + audited, "dropped_definitions": dropped + audit_dropped,
        "merge_rounds": rounds, "audit_merge_rounds": audit_rounds,
        "audit": {"patients": len(audit_rows), "candidates": len(audited), "new_names": sorted(audit_names),
                  "defined": len(extra), "added_variables": added},
        "counts": {"discovery_patients": len(discovery), "chunks": len(main) + len(audit),
                   "failed_chunks": failed + audit_failed, "distinct_candidate_names": len(proposed | audit_names),
                   "defined_variables": len(features), "eligible_variables": len(keep)},
        "usage": {"discovery": discovery_usage, "total": dict(model.usage)},
        "pilot": pilot.astype(object).where(pilot.notna(), None).to_dict("records"),
    }
