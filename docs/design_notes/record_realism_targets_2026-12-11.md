# Record realism targets (`record_realism_v1`, 2026-12-11)

This is the contract for the synthetic patient records that the causal foundation models are
evaluated on (`heldout_bench`, the held-out arms) and trained on (`synthetic_data`, the rich
training corpus). Both generators implement it independently. They share this document and the
documented column names in "Documented columns", and nothing else: no code, contexts,
prompts, or writer model family. `tests/test_heldout_bench.py` checks that neither generator
imports the other.

The targets are design targets for a cohort of patients in the year before an oncology
treatment decision. Pilot renders measure each generator against them (see "Measurement").
They are not tuning targets for any model.

## Why

Published EHR measurements put clinical notes far above the earlier generators' ~215 words
per note and ~3,700 words per patient:

- Outpatient progress notes at one academic center had a median of 642 words (IQR 399–1,007)
  in 2018, up from 401 in 2009. Over the same decade, the share of each note's text identical to
  the patient's previous note rose from 48% to 59% (Rule et al., *JAMA Netw Open*
  2021;4(7):e2115334, [link](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2782054)).
- Across all note types, Epic's average note is about 5,000 characters, and notes grew longer
  year over year ([Healthcare IT News on Epic Research](https://www.healthcareitnews.com/news/epic-research-shows-note-bloat-increased-8)).
- Most note text is not typed for that note. In inpatient progress notes, 18% of the text was
  typed manually, 46% was copied, and 36% was imported (Wang et al., *JAMA Intern Med*
  2017;177(8):1212–1213).

The models also need note types the earlier generators lacked or kept thin: telephone and
portal encounters, nursing, and social work. Real pipelines often keep these, and they carry
information about symptoms, access, and support.

## Window and per-patient shape

- Window: days −365 to −1 relative to the index (the treatment decision). Notes on day 0 or
  later never exist.
- Per patient: median 30–40 notes; p90 about 80; a tail above 150 for patients with repeated
  admissions. Median 11,000–18,000 words (the note-type medians below at this cadence; about half
  the notes are short telephone and portal notes), ranging from about 3,000 to more than 100,000.
- Cadence rises toward the diagnosis and again toward the index. Burden, frailty, SES
  barriers, and access shape it as in the held-out spec's section 3 (burden- and SES-driven
  cadence, daily inpatient bursts, informative and MCAR dropout), with MCAR noise on top.

## Note types

Words are the whole note, all sections. "LLM share" is the target share of the note's words
that the writer model produces. Code assembles the rest (see "Composition").

| Note type | Rate and timing | Words: median [range] | LLM share |
|---|---|---|---|
| Primary care | 2–6 before the consultation | 550 [300–900] | 0.40 |
| Oncology consultation | 1 | 1,000 [700–1,500] | 0.45 |
| Oncology progress | 3–10 from the consultation to the index | 650 [400–1,000] | 0.35 |
| Nursing: intake, symptom visit, distress screen | 1–5 | 300 [150–500] | 0.60 |
| Social work: psychosocial assessment, barrier follow-up, resource referral | 0–4; more with SES barriers | 450 [250–700] | 0.70 |
| Telephone and portal (types below) | 0.3 per 30 days before the diagnosis, 2–6 per 30 days after; scaled by burden, frailty, SES, and MCAR noise | 90 [30–250] | 0.90 |
| Emergency department | complaint-driven | 900 [600–1,300] | 0.40 |
| Admission history and physical | 1 per stay | 1,200 [900–1,600] | 0.40 |
| Inpatient progress | 1 per hospital day | 800 [500–1,100] | 0.30 |
| Discharge summary | 1 per stay | 900 [600–1,300] | 0.45 |
| Pathology and imaging, interval imaging | diagnostic reports plus 0–3 later ones | 350 [200–500] | 0.60 |

### Telephone and portal encounters

Each has a typed reason:

- **Symptom triage.** A nurse documents a call about fatigue, pain, nausea, fever, or
  dyspnea. The symptom comes from the patient's latent symptom paths. A triage call raises the
  odds of an emergency visit on the next day.
- **Refill request.** Names no oncologic drug.
- **Result notification.** Follows a lab or imaging event; it may restate values already
  planned for that event.
- **Scheduling.** Rescheduling, missed visits, and transport arrangements. More frequent with
  documented transport barriers.
- **Financial or insurance.** Prior authorization, copay assistance, coverage questions.
  More frequent with documented financial distress or insurance tier 2.
- **Patient-written portal message.** In the patient's voice: lay vocabulary, uneven
  punctuation, no clinical abbreviations.

The latent symptom and access state shapes telephone, nursing, and social-work content.
Treatment and outcome mechanisms read it only through documented columns, so primary cells
stay identified.

## Composition

A note is a list of sections. Each section has one source:

- **Narrative** (LLM): history of present illness or interval history, assessment and plan
  narrative without treatment names, triage narrative, nursing and social-work narrative, and
  portal messages. The writer sees the patient header, the timeline, this note's facts, the
  previous same-family note's narrative (for continuity), and the list of sections to write.
  It never sees the code-built sections.
- **Copied forward**: value-free sections (past medical, surgical, family, and social history;
  allergies) taken verbatim from the patient's latest earlier note of the same family.
  Copied sections never contain a lab value, ECOG, weight, or vital sign.
- **Imported**: deterministic text built from the record:
  - lab tables with reference ranges and flags;
  - vital-sign blocks;
  - the problem list and allergies;
  - a home medication list of non-oncologic drugs, chosen by comorbidity, whose length equals
    `medication_count`;
  - review-of-systems and examination templates consistent with the documented findings.

Every imported value is a planned fact, so QC stays deterministic. A configurable share of lab
facts goes to imported tables and the rest to the narrative. Notes before the diagnosis day
never mention the cancer, in any section.

## Writers

- Each generator uses one writer model family and one sampling setting for all of its notes.
  The held-out arms (validation, `test_iid`, `test_shift`) share one writer. The training
  corpus uses a different family, one already used in training. The held-out writer family is
  used nowhere in training (`heldout_bench/writer_guard.py`).
- One request per note. Each patient's requests share a stable prefix, in the patient's note
  order, so a server's prefix cache applies.
- Narrative output is section-delimited. A note whose sections do not parse fails QC.

## QC invariants (both generators)

- Every checked fact appears as planned. No unlisted lab, ECOG, weight, or vital-sign value
  appears in any section.
- Copied sections are value-free and match their source section exactly.
- Imported sections match the planned values exactly.
- Notes before the diagnosis day never mention the cancer, its stage, histology, or
  biomarkers.
- Telephone content stays within its typed reason; refill requests name no oncologic drug.
- Cross-note contradiction checks: a present finding is never denied, an absent one never
  affirmed, and the insurance tier always matches.
- A patient is kept only when every note passes after repairs. The report gives the kept
  fraction by planned-note count, because longer records have more chances to fail.

## Documented columns

These cadence columns join each generator's documented columns. The held-out benchmark
publishes them in `python -m heldout_bench.cli schema`, and the training corpus writes them to
its documented-column table under the same names. Each generator holds its own copy of the
names, and a test checks each copy against this list.

| Column | Type | Definition |
|---|---|---|
| `phone_contact_count_180` | count | Telephone and portal encounters on days −180 to −1 |
| `triage_call_count_90` | count | Symptom-triage calls on days −90 to −1 |
| `portal_message_count_180` | count | Patient-written portal messages on days −180 to −1 |
| `nursing_contact_count_180` | count | Nursing notes on days −180 to −1 |
| `social_work_note_count_180` | count | Social-work notes on days −180 to −1 |
| `days_since_triage_call` | count | Days from the most recent symptom-triage call on days −180 to −1 to the index; 180 when there is none |

`note_count_180` and `note_burst_14d` count every note type, telephone and portal included.

## Measurement

Each generator's report (the held-out `report`, the training corpus manifest) gives, per note
type and over all notes:

- notes per patient and words per note: median, p10, p90, p99;
- words per patient: median, p10, p90, p99;
- the LLM share of words;
- QC pass rates per check, and the kept fraction by planned-note count.

Acceptance on a pilot of at least 200 kept patients per context: each note type's median words
within 15% of its target; its p10 and p90 inside its range; the per-patient medians inside the
ranges above; and each type's LLM share within 0.10 of its target. Simulated record tests check
the rate targets on 2,000 patients per context without rendering.

The models' note features must keep at least 95% of the 64-token chunks of the p90 patient
(the MultimodalTabularPFN feature preset for these records reports retention per patient and
fails closed below that).
