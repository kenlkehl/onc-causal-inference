# Round 8 independent review

25 December 2026 UTC

**Decision.** The generator passes the [public contract](challenge.md) checks below. I found no unresolved error in the causal targets, reference calculations, support labels or factual construction. This review covers the private synthetic design and its implementation. It makes no claim about any estimator's accuracy.

I worked in the private export, using the supplied schemas, [design](design.md), [generator](../../../benchmarks/swarm_bench_v1/adversarial_healthcare_r8_dgps.py) and [author tests](../../../tests/test_adversarial_healthcare_r8_dgps.py). I did not inspect prior laws, estimators, model outputs, external data or research. I therefore cannot independently assess novelty relative to prior rounds. I discussed findings directly with the author. I requested an explicit 450-day boundary for the pulmonary decoder, which already held on generated records. The author also expanded the manifest's rendering settings and documented clinical setting cues. The author reports that the revisions preserved all 96 factual and truth fingerprints. My independent replay covers the final version.

## Targets given the whole chart

The key argument is the order of generation. Conditional on the recorded summary $s$, the chart has law $K_b(x\mid s)$ in split $b$. The renderer and an independent reading of the completed chart recover $s$ exactly on the specified support. Assignment, potential response innovations and ascertainment use separate streams. Their conditional distributions depend on the chart through $s$, with ascertainment also depending on assigned arm. Thus residual chart detail cannot change the propensity or arm distributions at fixed $s$. Conditioning on the whole chart gives exchangeability, even if deleting information from it does not.

I checked this construction in the source and independently decoded every context and query record. I also rendered two baseline fixtures for each of the 4,350 census entries, including rare patterns. The checks cover absent and empty feeds, absent code systems, report negation, missing reports, laboratory and symptom thresholds, time windows, delayed delivery, tied days and reversal of records and codes. A missing register contributes zero recorded qualifying services. Its absence remains observable. The design concerns recorded services. Absent records cannot establish absence of care. The population effect uses the exact census, while the separate query average uses the 256 reconstructed query effects in each study.

* In sugar_chart I enumerated both latent states forward, including the branches for missing HbA1c and thirst reports. The remaining chart kernel at a fixed evidence pattern is common to both states, so it cancels in Bayes' rule. Averaging the two risks gives the marginal Bernoulli mean. The within-state variance plus the variance of those risks equals the marginal binary variance in every cell. Assignment uses the observed mixture.
* In clinic_link the delivery lag and encounter count remain observable even if both code systems are unavailable. I checked the change in recording probabilities on both sides of the four-visit threshold. Both networks allow each ancillary capture pattern, the census masses are unchanged and the arm laws given the census entry agree. This suffices for transport. Invariance after replacing the register with code counts would require a separate argument.
* In the knee and gait examples the two nonzero signs have identical mass and the same reduced chart distribution under the reductions in the design. The knee renderer changes service dates while preserving content. Gait exchanges procedures between encounters. I independently grouped the census by the retained variables and recovered the stated losses from hiding sign. The daily function register is incidental given the other evidence.

## Independent calculations

[check_truth.py](check_truth.py) uses scalar probability trees and rational arithmetic for cell masses, conditional probabilities, arm moments and population averages. It checks every census entry against the implementation. Continuous responses use $\operatorname{Var}(T_7)=7/5$. Two equally weighted residuals at $\pm s_a$ integrate the required first and second moments exactly. The generated scores themselves were checked using the actual Student draws.

For survival I crossed each event time, including survival beyond day 364, with each possible observation limit. The observed atom is $(\min(T,C),1[T\le C])$. No failure coincides with a loss date. Completion on day 364 has indicator zero and does not count as early loss. I computed the restricted mean and variance directly from the full event distribution.

As a separate precision check I recovered hazards from the observed masses and differentiated the stepwise survival integral along a unit point contamination at each observable atom. For a date $t$ and atom $z=(o,d)$ the derivative of its hazard is

$$
\frac{1[o=t,d=1]-h_t 1[o\ge t]}{P(O\ge t)}.
$$

The product rule gives the response influence at $z$. Averaging over censoring at each fixed event time recovers the centered full response. Averaging over failures at each fixed censor time gives zero. These identities hold exactly for every supported arm. I integrated this influence and the centered Robinson score over both assignments and all residual atoms, using floating-point summation for the final score moments. This checks the variance under the alternative, including assignment variation. The precision calculation permits unrestricted conditional arm responses and uses the context sample alone.

All four exact nulls have equal arm response laws and nonzero allocation bias. The four powered signals range from 8.465 to 13.161. The weak signal is 1.472. These are oracle design quantities. They do not measure empirical power. The [numerical report](truth_checks.txt) includes both population arm means, effect dispersion, allocation overlap, scale, bias, precision and structural intervals.

## Identification limits

| Study | Population lacking support | Compatible population effect |
|---|---:|---:|
| winter_policy | 18.56% | −0.20283 to −0.01723 |
| home_transfer | 33.92% | −27.20953 to 33.75982 days |

In winter_policy the two extremal treated probabilities on the gap have zero observational weight. In home_transfer I checked equality of the entire observed time and event distribution after moving all treated survivors on the gap either to failure on day 126 or beyond the horizon. Day 126 is the first possible detection after loss at day 84 under the stipulated assessment schedule. The interval depends on that schedule. Mixtures attain intermediate values. Positive infinity marks the absence of a finite point-estimation efficiency bound. The simulated completion remains one admissible truth.

A study warning alone does not locate individual unsupported queries. Even given the law, hiding encounter timing and order in winter_policy leaves optimal classification error 0.14830. Hiding the entire register in home_transfer leaves error 0.21079. Those errors apply to the reduced observations only. With the entire chart and a known rule the masks are deterministic. The supported companions have minimum propensity 0.022 in winter_window and minimum conditional probability of remaining in follow-up 0.0481 in home_register. Either can produce empty sample cells despite population support.

## Reproducibility and limits of the review

I found no arm-size resampling, realized-difficulty screening, query labels, post-decision information or oracle fields in the factual records. The factual study ID comes from its own random stream. Manual names are empty and the factual arrays share no storage with oracle arrays. Clinical vocabulary and the endpoint can suggest the setting in this small suite. Manual measurement ranges, missingness and utilization also provide clues. These are synthetic observations with constrained vocabulary and support. They do not establish clinical realism or resistance to someone with prior knowledge of the laws.

I checked stream keys and starts, inverted the census sampling distribution, replayed assignment, response and follow-up, checked identifiers and changed the label and identifier streams on fixtures while holding all baseline channels fixed. All 96 studies passed, and reverse-order generation reproduced every factual digest and truth field. No realized draw was discarded. The checks establish reproducibility in the review environment. They cannot prove statistical independence of pseudorandom sequences, reconstruct decisions made before this review or guarantee isolation between users of a shared account. Isolation is procedural. The manifest commits to rounded census values and declared settings. The source hashes additionally bind the exact implementation.

From the source root, with the project environment active and assertions enabled, run

```sh
PYTHONPATH=. python -m pytest -p no:cacheprovider -q tests/test_adversarial_healthcare_r8_dgps.py
PYTHONPATH=. python docs/swarm/round8/check_truth.py
sha256sum -c docs/swarm/round8/honesty.sha256
```

All 39 author tests passed in the review. The independent script has no estimator dependency. Its standard output is recorded in [truth_checks.txt](truth_checks.txt).
