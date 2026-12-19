# Does more data reveal who benefits when the average effect is small?

An average near zero can arise for two different reasons. One treatment may have no effect, or a large benefit for some people may offset harm for others. This development test probes whether a model can distinguish those possibilities. It is a study of the treatment estimator with tabular measurements. No text reader is involved.

## Is a calibration fix enough?

In the repository's [clinical challenge](../oci/tabular_pfn/unified_challenge.py), 24 populations each have an observational and a randomized treatment policy. Each study has 1,280 context patients, 128 new patients and 32 or 500 shuffled columns with missing measurements. The simple binary characteristic whose sign determines treatment response can act alone or in combination with a second measurement. The response can follow a risk difference, risk ratio or odds ratio model. These choices are hidden from the estimator. At the extremes of the randomized design only about 6% of patients receive the less common treatment.

A failure on the sign-reversing binary cases motivated the analysis below. The intermediate model used a pool of 8,192 broad and 2,048 limited-support studies with the overlap adjustment for binary outcomes. The true within-study spread was **6.50 percentage points**, the predicted spread was **0.65**, and the correlation was **0.036**. Multiplying the predictions by ten would exaggerate errors on the wrong people.

Let $d$ be the true benefit and $p$ the prediction, each centered separately within its study. Use $E$ to average first over patients, then equally over studies. The reduction in squared error over a common benefit for any scalar $b$ is

$$
G(b)=\frac{2bE[pd]-b^2E[p^2]}{E[d^2]}.
$$

At its maximum this equals the squared correlation, provided the two variances are positive. Even choosing a multiplier after seeing all of the answers could explain only **0.13%** of variation in this example. The original gain was −0.29%. The same diagnostic on continuous outcomes gave a maximum of 22.08% versus an achieved 21.92%. For restricted survival it gave 23.15% versus 22.38%.

There is a second diagnostic on the frozen component predictions. Let $U$ contain orthonormal columns spanning the distinct directions in the centered patient effect vectors of the 14 component estimators. In a particular study the fraction of centered target variation that lies in this span is $\lVert U^T d\rVert^2/\lVert d\rVert^2$. This is an optimistic upper bound for any linear combination before bounding arm means. The code calculates the projection energy for evaluation only. It produces no adjusted predictor. Even if the truth were randomly shuffled within a study, the expected fraction would be $\operatorname{rank}(U)/(n_{query}-1)$, since the permutation covariance is isotropic on the mean-zero subspace. This matters with only 128 query patients.

The binary sign-reversal studies had **28.4%** of target energy in the component span versus **6.5%** expected by permutation, weighted by true variation. Some additional information may therefore exist in the collection of fitted effects. This figure assumes arbitrary positive and negative weights for every study chosen with perfect hindsight, and includes accidental alignment. It gives no lower bound on what could be learned with factual observations.

## Separate study size from dimensionality and treatment allocation

Reuse the 24 sets of population parameters. Draw a new group of 20,000 context and 512 prediction patients per population. Within each population use nested contexts of the first 1,280, 5,000 or 20,000 people. All are scored on the same 512 new patients. Draw 8, 32 or 500 measured variables with the original missingness. Eight is the narrowest available study, including a distractor. No variable roles or order information enter the fit. The original eight columns and their missingness are common to all widths. The identity and positions of the additional distractors can change with width.

Compare three policies on these people. The observational policy is the original covariate-dependent assignment. The randomized policy uses its population's prespecified intercept, corresponding to about 5.7%, 50% or 94.3% treated. The balanced policy uses 50% for everyone. The latter two use the same random uniforms. Where they coincide we fit once and carry the same result into both policy summaries. Each response uses the same patient-level uniform variate throughout. Assignment and the binary arm probability determine whether the event occurs. No training or context patient supplies two responses.

Evaluate an exact zero effect alongside the sign-reversing law. Report the variation in predicted benefit under the null. For sign reversals report the centered gain above, accuracy of individual and average effects, and arm errors. Separate questions apply to a categorical state expressed through text, where missing or ambiguous documentation can further reduce the recoverable signal.


## Reproduction

Use the [training instructions](pfn_estimator_rebuild_2026-12-19.md) for the final model. For the intermediate diagnostic, fit the same specification using the first 8,192 and 2,048 studies respectively. Apply the same binary overlap adjustment.

~~~bash
python -m scripts.estimator_lab.banks 0 --parts 1 --panel clinical --blocks 24 --broad
python -m scripts.estimator_lab.span_check clinical 24 lab/robust_8192_2048_or100_0_0.npz lab/span_clinical_dev
model=robust_16384_6144_or100_0_0
python -m scripts.estimator_lab.banks 0 --parts 1 --panel dose --blocks 24 --broad
python -m scripts.estimator_lab.banks --panel dose --blocks 24 --broad \
    --weights "lab/$model.npz" lab/robust_16384_6144.npz --out lab/dose_bfull
python -m scripts.estimator_lab.dose "$model" robust_16384_6144 common
python -m scripts.estimator_lab.span_check dose 24 "lab/$model.npz" lab/span_dose_final
~~~
