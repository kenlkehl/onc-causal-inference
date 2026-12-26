# Round 9 Supplemental Theory Note: Domain-General Long-Document & Multi-Note Copy-Forward Architecture

- **Author:** `theorist-r9`
- **Status:** Supplemental Rev 2 design note incorporating Option 1 (`#807`, `#809` `HG9-LD1..3`, `#811`) **AND multi-note longitudinal EHR charts (`#821`: `6–9` long messy dated notes/patient, `~7,000–14,000` tok/patient, `3–4×` cascading copy-forward, trailing neutral admin/nursing note)**
- **M1f Freeze Compliance (`HG9-LD3`):** Core `theory_notes_r9.md` and `protocol_r9.md` remain **100% untouched** for M1f Tri-Audit.
- **Honesty & Secrecy Compliance (`HG9-LD1`, `HG9-LD2`):** Zero hardcoded clinical/EHR section headers, note-type allowlists, or oncology terms; zero sealed-split specifics; all new behaviors strictly opt-in for `UnifiedCausalPipelineV35.round9_unified()` while preserving bare `V35` (`V35_BASE`) and legacy short-note behavior bit-for-bit.

---

## 1. Exact Mathematical Diagnosis Across Single-Visit & 6–9-Note Multi-Visit EHR Charts

Realistic longitudinal oncology charts exhibit **both** within-note and across-note copy-forward dilution:
1. **Multi-note cascading copy-forward (`#821`, `6–9` dated notes over `day in [-180, -1]`, `~7,000–14,000` tok/patient):**
   - Visit 1 (`~-150d`): long clinic note with neutral EHR shell + stale baseline clinical state $K_{\text{stale}}$;
   - 3–5 interim messy notes (`-120d..-20d`): neutral routine nursing/infusion/triage notes (~600–1,000 tok) + 2–3 cascading copy-forward clinic notes verbatim-copying $K_{\text{stale}}$ (**repeating $K_{\text{stale}}$ `3–5×` across the chart**);
   - Current clinic visit (`~-7d`, `~1,300–2,100` tok): verbatim-copies $K_{\text{stale}}$ in tokens `0..900`, places **Today's Interval Update ($K_{\text{cur}}$, 50/50 matching vs contradicting $K_{\text{stale}}$)** deep past token `850–1,450`, followed by `150–450` tok neutral trailing boilerplate footer;
   - **Trailing neutral admin/nursing note (`~-2d`)**: balanced across all states, **defeating any `last_note_only` heuristic** just as trailing footers defeat `last_128` and early stale blocks defeat `first_512`!
2. **Single-visit long messy copy-forward notes (`~1,200–2,200` tok):** No earlier visit to diff against; $K_{\text{stale}}$ occupies `0%–48%`, $K_{\text{cur}}$ occupies `55%–88%`, trailing neutral footer occupies `85%–100%`.

Auditing all five text pathways in `oci/swarm_pipeline/` (`neural_text.py`, `featurizer_v2.py`, `neural_numeric.py`, `round3_components.py`, `phrase_adjustment.py`) reveals **seven** exact failure modes:

| Subsystem | Verified Code Location | Structural Failure on Single-Visit & 6–9-Note Copy-Forward Charts |
|---|---|---|
| `neural_text.py` | `:587`, `:1022-1050`, `:1230-1325` | (1) Bare embedder caps `max_chunks_per_note=4` ($\approx 1{,}016$ tok); `V35` lifts to 16 but uses position-blind `chunk_pooling="max"` (identical for `(stale=a, cur=b)` vs `(stale=b, cur=a)`). (2) `3–5×` cascading verbatim copies of $K_{\text{stale}}$ overwhelm raw `mean_embeds`, saturate `max_embeds`, and waste `40–60%` of TinyOncBERT chunk compute unless deduplicated **before** chunking. (3) `per_pat_novel` (`:1252`) alphabetically sorts novel sentences (scrambling discourse order) and uses fixed `tau=60d` (under-attenuating `-120d..-60d` interim neutral notes relative to `-7d`). |
| `featurizer_v2.py` | `:1945`, `:2077-2104` | (1) `novel_late_token_counts` uses midpoint `t_mid = 0.5*(min_nd + max_nd)` instead of sequential day-by-day dedup (failing on 3–9 visits where cascading copies appear after `t_mid`), AND aggregates novel clauses **unweighted** across all late days (diluting `-7d` by interim neutral notes!). (2) Single-visit long notes have zero within-note early-vs-late split. (3) `extract_note_numeric_mentions` re-parses verbatim-copied Visit-1 numbers on interim and `-7d` notes. |
| `neural_numeric.py` | `:864`, `:891-926`, `:2325-2342` | (1) Cascading copy-forward re-parses Visit 1's early numeric readings on interim days AND `-7d`, corrupting `last` and halving/zeroing `delta`. (2) On single-visit copy-forward, identical `note_pos` causes `_aggregate_mentions` to average or mis-pick stale vs current readings. (3) `max_mentions_per_patient=512` silently truncates the newest visits on 6–9-note charts (`450–720+` numbers/patient!). |
| `round3_components.py` | `:114-129`, `:307-325`, `:792-842` | (1) `pat_novel` puts ALL novel sentences from `-120d..-2d` into one **flat unweighted set** (`1/300` weight per `-7d` sentence, zero recency decay!), while `pat_all` dilutes `-7d` to `1/500`. (2) Single-visit long notes yield empty `pat_novel`. (3) Raw string dedup omits markdown/case normalization. |
| `phrase_adjustment.py` | `:96-123`, `:248-262` | (1) `row.latest` looks ONLY at `day == max_d` (`-2d` neutral admin note!), missing `-7d` (`K_cur`) completely! (2) `_numeric_channels` averages verbatim-copied Visit-1 numbers into later visits. |

---

## 2. Deduplicate-Before-Chunking + Multi-Note Recency-Weighted Architecture (`neural_text.py`)

### 2.1 Why Deduplicating Verbatim Copy-Forward BEFORE Chunking Wins on Both Accuracy and Compute
On a `6–9`-note chart (`7,000–14,000` tokens):
- Running **sequential cross-visit sentence/paragraph deduplication** (Tier 1, §3.1) **before** tokenization & TinyOncBERT chunking strips `3–4×` repeated `K_stale` blocks from interim notes AND from tokens `0..900` of the `-7d` Current Visit!
- **Compute savings:** Reduces encoded chunks per patient by `~40–60%` (lifting `note_max_chunks_per_note = 20` covers $254 + 19 \times 230 = 4{,}624$ tok/note in $O(\text{actual\_chunks})$ time; short 1-chunk notes remain 1 chunk).
- **Signal purity:** On `-7d`, the deduplicated novel document retains **100% of $K_{\text{cur}}$** (in `~2–3` chunks!) with **0% $K_{\text{stale}}$**!

### 2.2 Defeating BOTH Trailing Boilerplate Footers (`PG-6`) AND Trailing Neutral `-2d` Notes (`#821`)
1. **NEVER use `last_note_only` (`d == max_d`) and NEVER use `exp(+2 u_k)` within-note tail ramps:**
   - `last_note_only` hits the `-2d` neutral admin/nursing note (`0%` signal).
   - Within-note `exp(+2 u_k)` gives the trailing boilerplate footer at $u = 1.00$ weight $e^2 \approx 7.39$ ($2.2\times$ higher than an interior update at $u = 0.60$, $3.32$) while leaking early stale chunks.
2. **Within-note midpoint positional pooling (zero extra GPU passes):**
   Reuse the already-encoded ordered chunk unit embeddings $\mathbf{c}_0, \dots, \mathbf{c}_{M-1} \in \mathbb{S}^{D-1}$ of each note:
   - **Short note ($M = 1$, $\le 254$ tok):** `is_long_note = False`, $\mathbf{e}_{\text{early}}^{\max} = \mathbf{e}_{\text{late}}^{\max} = \mathbf{c}_0$, $\mathbf{d}_{\text{intra}}^{\max} = \mathbf{0}$.
   - **Long note ($M \ge 2$):** Split strictly at $m = \lfloor M / 2 \rfloor \ge 1$ into early $\mathcal{E} = \{0, \dots, m - 1\}$ and late $\mathcal{L} = \{m, \dots, M - 1\}$:
     $$\mathbf{e}_{\text{early}}^{\max} = \operatorname{norm}\!\left(\max_{k \in \mathcal{E}} \mathbf{c}_k\right), \qquad \mathbf{e}_{\text{late}}^{\max} = \operatorname{norm}\!\left(\max_{k \in \mathcal{L}} \mathbf{c}_k\right), \qquad \mathbf{d}_{\text{intra}}^{\max} = \mathbf{e}_{\text{late}}^{\max} - \mathbf{e}_{\text{early}}^{\max}.$$
     Every deep interior update in $[55\%, 88\%]$ sits strictly inside $\mathcal{L}$ (competing equally with trailing footers inside `max`, while early stale content in $[0\%, 48\%]$ is strictly excluded!).
3. **Across-note index-anchored recency pooling (`tau_nov = 30.0` days — immune to `-2d` neutral note AND exact `0.0` boilerplate shift!):**
   - For **cross-visit novel documents** on distinct days $d_2 < \dots < d_L \le 0$ (where `K_stale` is stripped!), compute day-grouped novel embedding $\mathbf{e}_{\text{nov}}(d_\ell)$ and pool across ALL novel days via index-anchored exponential recency weights with **short recency horizon $\tau_{\text{nov}} = 30.0$ days**:
     $$w_{\text{nov}}(d_\ell) = \frac{\exp\!\left((d_\ell - d_{\max}^{\text{nov}}) / \tau_{\text{nov}}\right)}{\sum_{r \ge 2} \exp\!\left((d_r - d_{\max}^{\text{nov}}) / \tau_{\text{nov}}\right)}, \qquad \mathbf{e}_{\text{pat}}^{\text{nov}} = \operatorname{norm}\!\left(\sum_{\ell \ge 2} w_{\text{nov}}(d_\ell)\,\mathbf{e}_{\text{nov}}(d_\ell)\right).$$
     *Quantitative check on `#821`'s 6–9-note chart:* `-2d` neutral note gets weight `1.00`, **`-7d` (`K_cur`) gets weight `exp(-5/30) = 0.846`** (virtually co-equal with `-2d`!), while `-60d` drops to `0.14` and `-120d` drops to `0.02` — raising `K_cur`'s representation share from `< 5%` (raw `mean_embeds`) to `~40%` with **0% `K_stale`**!
     *Exact boilerplate invariance (`probe_text_note_order_and_boilerplate_invariance`):* Because recency pooling is a linear weighted average over distinct days, adding a constant boilerplate note at `-30d` induces ONLY a constant vector shift + uniform scalar contraction, which fold-local centered SVD + block-RMS standardization cancels **identically**!
   - For **within-note positional summaries** (`late_max`, `intra_drift`), similarly group long notes ($M \ge 2$) by unique day $d \le 0$ (deduplicating exact identical `(day, text)` notes first), average within each day, and pool across distinct long-note days via index-anchored recency weights ($\tau_{\text{nov}} = 30.0$ days) — never restricting to `d == max_d`!
4. **Zero-overhead short-note gating:** Emit `nsem__late_*` (`dim <= 16`) and `ndrift__intra_*` (`dim <= 12`) inside `fit_transform` **ONLY** when training rows satisfy $\sum_{i \in \mathrm{tr}} \mathbf{1}\{\text{has\_long\_note}_i\} \ge \max(2, \lfloor 0.02 \, n_{\mathrm{tr,notes}} \rfloor)$. Short-note cohorts emit **0** extra columns and incur **0** extra compute.

---

## 3. Two-Tier Domain-General Copy-Forward Deduplication (6–9-Note Safe)

### 3.1 Tier 1 — Sequential Order-Preserving Cross-Visit Semantic Dedup (`neural_text.py`, `featurizer_v2.py`, `round3_components.py`, `phrase_adjustment.py`)
Group pre-index notes ($d \le 0$) strictly by sorted distinct days $d_1 < d_2 < \dots < d_L$:
1. On each day $d_\ell$, form the canonically sorted unique cleaned note set $\mathcal{U}(d_\ell) = \operatorname{sorted}(\{\operatorname{clean}(t) : (d_\ell, t) \in \text{notes}\})$.
2. Maintain `seen_prev_days: set[str]`, updated **strictly after** processing all notes on day $d_\ell$.
3. For each note $t \in \mathcal{U}(d_\ell)$ and each sentence/clause $s$ in **natural within-note order**, compute normalized key $\kappa(s) = \operatorname{lower}(\operatorname{ws\_collapse}(\operatorname{clean}(s)))$:
   - Emit $s$ into day $d_\ell$'s novel stream iff $\ell \ge 2$, $\kappa(s) \notin \text{seen\_prev\_days}$, and $\kappa(s)$ has not yet been emitted on day $d_\ell$.
4. **Invariance proof:** Exact `0.0` note-list permutation invariance, exact `0.0` same-day duplicate-burst invariance, exact cascading dedup across $2, 3, \dots, 9+$ visits (fixing `featurizer_v2.py:2079`'s midpoint bug and `round3_components.py:117`'s unnormalized comparison), and preserved natural discourse order (fixing `neural_text.py:1252`'s alphabetical scramble).

### 3.2 Tier 2 — Numeric-Safe Cascading Copy-Forward Block Dedup + Within-Note Position Resolution (`neural_numeric.py`, `featurizer_v2.py`, `phrase_adjustment.py`)
1. **Cross-visit carried-forward block stripping (`strip_copy_forward_blocks_for_numeric` — 6–9-Note Cascading Fix!):**
   - Day $d_1$ is kept **100% intact** (guaranteeing Visit 1's early measurements are never lost!).
   - On any later day $d_\ell > d_1$, a normalized sentence/segment matching $\bigcup_{r < \ell} S(d_r)$ is stripped from numeric extraction **IFF** it belongs to a contiguous carried-forward span ($\ge 2$ consecutive matching normalized sentences OR a single matching span of $\ge 100$ characters from strictly earlier days $d_r < d_\ell$).
   - **Critical `#821` pure-copy-forward rule:** If stripping removes **100%** of an interim day $d_\ell > d_1$'s text (because day $d_\ell$ was a pure verbatim copy-forward note with zero new content!), return empty `""` for day $d_\ell$ rather than restoring the copied block — preventing cascading copy-forward interim notes from injecting phantom copies of Visit 1's early values at intermediate timestamps! (Meanwhile short non-copy-forward `f3_numeric_notes` and isolated genuinely unchanged single-clause lab values `< 100` chars never trigger the multi-sentence/100-char span rule and stay **100% untouched**!)
   - *Result on 6–9-note `S3` charts:* Visit 1 (`-150d`/`-60d`) retains `v_early`; cascading copy-forward interim notes strip Visit 1 cleanly; `-7d` Current Visit strips Visit 1 cleanly and parses **only** fresh `v_recent`; trailing `-2d` neutral note does not overwrite clinical analyte clusters -> **exact recovery of `last = v_recent` and `delta = v_recent - v_early`!**
2. **Within-note relative position resolution for single-visit copy-forward (`neural_numeric.py`):**
   - Deduplicate exact `(day, canonical_text)` notes per day first.
   - Record within-note relative clause position $r_{\text{in}} = j / \max(J - 1, 1) \in [0, 1]$ per mention alongside `(note_day, note_idx_canonical)`.
   - Inside a **single long note** ($J \ge 12$ clauses), when multiple mentions route to the same cluster $c$ with separated positions ($\max r_{\text{in}} - \min r_{\text{in}} \ge 0.20$), select the latest within-note mention ($\max r_{\text{in}}$) for that note before taking the symmetric mean across distinct notes on day $d$. Short notes ($J < 12$ clauses) retain exact legacy behavior.
3. **Mention cap safety (`#821` 6–9-note fix):** Run `strip_copy_forward_blocks_for_numeric` **before** counting mentions AND lift `max_mentions_per_patient` from `512` to `2048` (retaining the **most recent** mentions if ever exceeded, never truncating the newest visits!).

---

## 4. Recency-Weighted Novel & Late-Half Views in `round3_components.py`, `featurizer_v2.py`, & `phrase_adjustment.py`

1. **`round3_components.py` (`SentenceSetSplit` — Recency-Weighted `pat_novel` + Zero-Extra-Pass `pat_late_intra`):**
   - **Recency-weighted cross-visit novel CSR (`tset_nov`):** Track each novel sentence's appearance day $d_i(s)$ (the unique day $d_\ell$ on which $s$ first appears as novel in $\mathcal{U}(d_\ell) \setminus \bigcup_{r < \ell} S(d_r)$) and replace uniform $1 / |N_i|$ weights in `_build_sparse_sentence_membership` for `use_novel=True` with index-anchored exponential recency weights ($\tau_{\text{sent}} = 30.0$ days):
     $$w_i^{\text{nov}}(s) = \frac{\exp\!\left((d_i(s) - d_{\max,i}^{\text{nov}}) / 30.0\right)}{\sum_{s' \in N_i} \exp\!\left((d_i(s') - d_{\max,i}^{\text{nov}}) / 30.0\right)}.$$
     *Key properties:* **0 extra BERT passes**; **exact bit-identity on all 2-visit cohorts** (where all novel sentences share day $d_2$ so $w_i^{\text{nov}}(s) \equiv 1/|N_i|$!); **exact `0.0` note-order & burst invariance**; downweights `-120d..-60d` neutral interim sentences by `5×–50×` while keeping `-7d` (`K_cur`) at `0.85×` alongside `-2d` (`1.00×`)!
   - **Within-note late-half novel CSR (`pat_late_intra`, `max_rank_late = 12`):** For notes with $\ge 12$ sentences, extract $\mathcal{C}_{\text{late}} \setminus \mathcal{C}_{\text{early}}$ (split at $m = \lfloor J/2 \rfloor$), weight across ALL long-note days by $\exp((d - d_{\max}^{\text{long}})/30.0)$ (NEVER restricting to `d == max_d`!), reusing the exact same already-encoded `unique_embeds` (**0 extra BERT passes**, active only when `tr_has_long >= min_long`).
2. **`featurizer_v2.py` (`text_temporal`):**
   - Replace midpoint `novel_late_token_counts` (`:2077-2104`) with **recency-weighted sequential cross-visit novel TF-IDF** ($\tau_{\text{nov}} = 30.0$ days across days $d_2, \dots, d_L$ where day $d_\ell$ contributes only $S(d_\ell) \setminus \bigcup_{r < \ell} S(d_r)$!), PLUS recency-weighted within-note `intra_late_novel` ($\mathcal{C}_{\text{late}} \setminus \mathcal{C}_{\text{early}}$, gated strictly on `>= 12` clauses & `tr_has_long >= min_long`).
3. **`phrase_adjustment.py`:**
   - Pass cross-visit numeric-deduped text into `_numeric_channels`, and add a cross-visit novel view across recent days (instead of relying only on `row.latest` at `day == max_d`, which misses `-7d` when `-2d` is a neutral admin note!).

---

## 5. Cache Isolation, Legacy Compatibility & Required Verification Unit Tests

1. **Global Cache Isolation (`HG9-LD2`):**
   - Never mutate legacy 2-tuple `_GLOBAL_NOTE_CACHE`. Store positional outputs `(note_emb, late_max, early_max, norm_f64, n_chunks)` in dedicated `_GLOBAL_NOTE_POS_CACHE` keyed by extended `encoder_fingerprint` (`|pos=v1|cf=v1`), and tag deduped text keys (`"\x01novel_v1\x00"`) so raw vs deduped entries never collide.
2. **Legacy & Paired-Baseline Bit-Identity:**
   - Bare `FrozenClinicalNoteEmbedder()` and bare `UnifiedCausalPipelineV35()` retain exact historical constructor defaults (`use_long_note_pos_pooling=False`, `use_copy_forward_dedup=False`, `note_max_chunks_per_note=16` on `V35`, `4` on bare embedder) so `V35_BASE` (Probe 6 paired baseline) and all legacy unit tests stay **100% bit-identical**.
   - `UnifiedCausalPipelineV35.round9_unified()` opts into `use_long_note_pos_pooling=True`, `use_copy_forward_dedup=True`, `note_max_chunks_per_note=20`.
3. **Mandatory Synthetic Verification Suite (before `adv_r9_dev` unlock):**
   - **T1 (Single-visit `1,800`-tok contradiction + `250`-tok trailing footer):** Verify `late_max` + `intra_drift` cleanly separate `(stale=A, cur=B)` vs `(stale=B, cur=A)` while legacy position-blind `max` collapses.
   - **T2 (`6–9`-note longitudinal cascading copy-forward + trailing neutral `-2d` admin note + `S3` numeric):** Verify `3–4×` repeated `K_stale` is stripped BEFORE chunking, `-7d` `K_cur` is NOT drowned by `-120d..-20d` interim neutral notes or masked by the `-2d` neutral admin note, pure copy-forward interim notes return `""` for numeric extraction, and `neural_numeric` + `featurizer_v2` recover exact `last` and `delta` on both changed and unchanged trajectories!
   - **T3 (Strict Invariances):** Exact `0.0` query-batch independence, `0.0` note-list permutation invariance, `0.0` duplicate-visit burst invariance, `0.0` treatment-swap equivariance, `0.0` short-note (`<= 1` chunk) bit-identical non-regression, and `probe_text_note_order_and_boilerplate_invariance` pass!
