# Round 7 independent generator review

24 December 2026 · Before estimator disclosure · Synthetic data only

**Generator review passed for the recorded version.** This review supports one paired comparison on the locked laws. The estimator, actual worker, launch, prediction freeze, scoring and retirement still need their own checks. In particular, nothing here establishes efficacy, a safe release, or exclusive access to the data.

## Independence and scope

I wrote the public [firewall](firewall.md) before reviewing the private generator. I used a separate starting archive and received private material directly from the generator author. I rechecked all 777 files against my original inventory. I read the public [protocol](protocol.md), checked the generator and its tests, and discussed validity with that author. I neither inspected development work in progress nor fitted any estimator. I sent the coordinator only public procedural guidance, administrative status, filenames and commitments. A shared Unix account gives participants the ability to read other files or launch unrecorded work. Local hashes cannot prove chronology or exclude other communications.

The author reported fixing the law definitions, templates and seed bank before sampling. I compared the available earlier and reviewed generator source. Their syntax trees differed in extraction of the same four columns, one description, a label for a power range unused in this roster and rejection of invalid query sizes. I saw no change to the laws, parameters, rendered phrases or seeds. I did not observe every earlier design choice. The sampler enumerates fixed populations, generates each specified draw directly and has no acceptance loop. I found no dependence on fitted predictions or development scores in the reviewed source. The extra stream perturbations and alternative laws below are checks of the fixed design. They do not replace or select any draw.

## What I checked

- **Roster and streams.** Ten fixed laws in eight families contribute five draws each. Every study has 1,200 context and 300 query patients. I checked 450 distinct reserved random-generator states across law, draw and channel, including unused channels. I reconstructed the context and query samples by inverting the cumulative state probabilities, regenerated the assignments and outcomes, and checked repeatability. Reducing the query batch to its first 100 rows left each context and corresponding query prefix unchanged.
- **Collisions.** I checked the 50 draws against each other and against both public development draws of R4 law 01 and R5 laws 01–08. Checks covered original and anonymous inputs, assignments up to reversal, outcomes, query truth functions, and order-independent fingerprints of manual columns, histories and patient profiles where present. I separately compared the decoded sufficient-state multisets across Round 7 contexts and queries after dropping ancillary features and wording. No repeated cohort was found. Individual states can recur naturally. These comparisons do not cover every recoding, public toy fixture or historical study. I generated no earlier sealed draws.
- **Observable chart information.** A decoder using anonymized pre-index charts recovered the specified sufficient state for all 75,000 records. I verified that the corresponding context and query arm means, assignment probabilities, support masks, query variances and contrasts match the population arrays. The decoder uses the generator's clinical interpretation, which is permitted only on the evaluator side. In draw zero of each law I separately changed assignment, outcome and presentation randomness. Changing assignment or outcome randomness preserved the charts. Changing presentation preserved the sufficient state, treatment and outcome. With shared innovations, changing treatment left the exact null outcomes unchanged.
- **Treatment reversal.** For all 50 draws I reversed the population arm laws and reflected the assignment uniform. The factual digest was identical after reversing the treatment indicator back. Contrasts changed sign and the compatible endpoints exchanged and negated. The assignment overlap, efficiency variance and defined power measures were invariant.
- **Tabular controls.** Both 128-column controls have eight sufficient measurements. Other columns can be correlated proxies, so these controls do not replace an independent additive-noise check.
- **Outcome scales.** Binary scale is one. Restricted mean survival time uses 270 days. For continuous outcomes I recomputed the marginal second moment minus the squared marginal mean under equal randomization, then took its square root. An early version of this check used the variance of arm midpoints plus within-arm noise, which omitted between-arm variation. I corrected the check to match the documented intervention. No generator change followed.
- **Missing information.** The earlier Repletion symptom score is missing with probability 0.377655, marginalized over the population. Each incomplete state has three matching complete states. Their normalized masses recover the latent mixture weights under the stated recording model. Their first two outcome moments recover the incomplete-chart means and variances. Treatment uses only recorded information. This last condition is essential for exchangeability. Missing at random alone would be insufficient if assignment used the omitted value.

## Causal and numerical checks

I independently enumerated the two treatment arms to compute the population contrast, assignment overlap, effective sample size and influence variance. With correctly specified outcome or propensity nuisance functions the expected augmented score returned the target under bounded perturbations. Perturbing both produced the product remainder. The conditional Robinson moment and first derivatives in the regression and treatment nuisances vanished at the truth. For censored outcomes these identities use the correct observed-data residual moments, conditional on the stated censoring model. They do not validate a fitted survival estimator.

The oracle signal along a **known** contrast direction was 13.18 for Endurance, 8.23 for Transfers with overlap, 12.98 for Swallow with extended observation and 0.96 for Jaw. The query prediction problem includes finding that direction. For the two multimodal nulls the naive population biases were 12.17 and 15.28 oracle standard errors. Even exact standardization over the structured history left 10.34 and 12.71 standard errors of bias. The separate tabular null had 9.54 standard errors of naive bias.

For survival, 24-point Gauss–Legendre quadrature per interval gave event masses and the first two moments, including the atom of remaining survivors at the horizon. I enumerated the observed event, withdrawal and survivor contributions to the residual influence function. In supported arms this influence function had zero conditional mean and zero covariance with withdrawal scores. Its covariance with each event log-rate score reproduced the corresponding target derivative. The second moments matched the censoring-adjusted variances. Forward integration up to the first deterministic withdrawal recovered the compatible endpoints. A withdrawal on a boundary is observable there. Subsequent events require retention past it. In additional in-memory fault checks the reviewer script rejected a changed influence variance, a changed retention probability, a changed query covariate and a duplicated clinical-state fingerprint.

### Why both structural targets are ambiguous

Each supported law shares its structural partner's state distribution and potential outcome laws. The paired laws use independent draws. The following changes on draw zero leave the **entire factual digest unchanged** and produce opposite signs for the population effect.

| Unavailable information | Affected target mass | Compatible population range | Two observationally equivalent ATEs |
| --- | ---: | ---: | ---: |
| Transfers, treatment arm | 21.81% | [−0.11533, 0.10279] | −0.11533 and 0.10279 |
| Swallow, later follow-up | 24.96% | [−11.58890, 15.34432] days | −1.82433 and 3.98828 days |

For Transfers, the missing arm's binary risk can vary freely. For Swallow, I multiplied hazards by two in one arm and by one half in the other only after certain withdrawal, then reversed these factors. The wider compatible range allows arbitrary remaining times from the last observable cut to the horizon. Those extremes are limits in the unrestricted model. The simulated point and coverage of that point alone are insufficient to judge a release. Each failure in this roster can be defined by a single structured category. Results cannot establish sensitivity to general joint text and continuous support gaps.

## Language, measurement and shortcuts

The six multimodal families each have two time-ordered notes with two recorded findings, a clinical quantity, an incidental pulse, shuffled sentences and variable filler. All 144 distinct clinical sentence slots preserve per-word character and subtoken counts across values. Exactly one token changes per clinical contrast with the frozen tokenizer. I used the local tokenizer without encoder weights. The author's empirical wordless classification and regression diagnostics are described in the [design report](design.md). I reviewed the diagnostic definitions and did not fit those probes myself.

These are controlled language tests. The partial history consists of a missing symptom measurement. Every multimodal patient still has both notes. The two sites share clinical terms and four sentence variants per clinical domain. Unique wording at the query site requires semantic transport across phrasings. There is no common support guarantee on raw strings. The clinical number is always smaller than the pulse, so a simple numerical rule recovers it. The two visits, discrete levels, matched phrases and fixed signal columns make these synthetic charts simpler than arbitrary records. An estimator might also infer a family from the chart vocabulary. The later source review should check for any such routing.

To verify interactions I double-centered the complete grid of structured states against text states, including the printed clinical quantities. The table gives maximum absolute residuals under uniform grid weighting. It checks whether each function is additive across modalities. Magnitudes across columns use different scales.

| Family | Assignment | Prognosis | Treatment contrast |
| --- | ---: | ---: | ---: |
| Dexterity | 1.23 | 0.80 | 0 |
| Repletion | 0 | 0 | 0 |
| Endurance | 1.25 | 12 | 29 |
| Jaw | 0 | 0 | 0.02684 |
| Transfers | 0.20 | 0 | 0.92 |
| Swallow | 0 | 0 | 0.55 |

Assignment uses the logit before mixing with random allocation, restricted to interior levels for Transfers. Prognosis uses control log odds for Dexterity, the control mean for continuous outcomes and the unmixed control logit for Jaw. Transfers and Swallow use the mean and difference of arm logits and first-interval log hazards respectively. Other treatment contrasts use the endpoint scale. Zero denotes a residual below `1e-9`. A nonlinear link can induce endpoint-scale interactions. The pattern identifies which comparisons require cross-modality terms on the chosen scales.

## Reproduction and commitments

From the clean source export with the original tokenizer and numerical environment, run the independent script and the generator tests that do not fit any diagnostic model. The script fails on a changed generator manifest, altered input roster or altered target fingerprints. I used Python 3.13.7 with NumPy 2.3.5, SciPy 1.15.3, tokenizers 0.23.2 and pytest 9.1.1. The captured output is in [truth_checks.txt](truth_checks.txt).

```bash
set -euo pipefail
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TOKENIZERS_PARALLELISM=false
python docs/swarm/round7/check_truth.py | diff -u docs/swarm/round7/truth_checks.txt -
python -m pytest -q -p no:cacheprovider tests/test_adversarial_healthcare_r7_dgps.py \
  -k 'not within_context_wordless_probes'
```

The independent script passed. The test selection passed all 43 checks and deselected the 16 fitted surface diagnostics. The generator transport tests use the earlier anonymous factual serializer. The actual trial transport still requires verification at its own lock.

| Item | SHA-256 |
| --- | --- |
| Public protocol reviewed | `9c006b8690f18fbda6a77496824bab45b68d1049abd6a86fd1b78497e0614035` |
| Earlier generator source inspected | `7a33c9a06b482e51ecdf38d2afe1fbf3a3e29ff003c335ec592621084d5ba9e7` |
| Reviewed generator | `d6e54ee9d04d7adbf0ee008e645f21843c79319eca280941e3ca37eb8a3f8559` |
| Generator manifest | `6f4d18da4de3129fe0349d0b844c3fe273dc08a296c1c45cb72356dff18321c8` |
| Generator tests | `510503a8516694828c365869b28799f917ad83c2c592f7c806041f5f998e5864` |
| Design report reviewed | `db32db80f42fbdcb0960a2d70b7b5e882e48d05ce6679ec8559c7601168397db` |
| Independent script | `a7f04ca9ce89e8cd01b981a0ae7c5fac47a21fc64a26e9b9a1ad4df7c4d031d0` |
| Original input list | `237f14f1d1d175a52c178547fbefe3afc6f371b645046fdb9d98228f96b4d5d0` |
| Anonymous input list | `d6633f9be68fa223b8dcf1fcd5eb4e145646e5eb9be1b217c38891fd3aba05b0` |
| Oracle object list | `7019a6784d385e4a654574e9d7dcbd03df8e9f010ea74a95f85e0791fbd8e441` |
| Ordered anonymous digest bytes | `54116b6aff8d76e804175083f1b81a7e87f69e472641ebf3c2066943727ab7b5` |

List hashes use compact JSON of sorted lowercase hexadecimal digests. The independent oracle fingerprint serializes the complete truth dataclass with sorted keys and NumPy arrays converted to lists, retaining distinct Python JSON spellings for NaN and infinity. Other serializers can have different hashes for the same data. The ordered aggregate instead concatenates raw 32-byte anonymous digests in law order and draw order before hashing. It matches the generator author's independent aggregate.
