# How the causal foundation model works

[Watch the captioned video](foundation-model.mp4?raw=true) · [Return to the overview](../../README.md#how-the-causal-foundation-model-works)

This transcript includes descriptions of key visuals. All patients, probabilities
and effects in the examples are fictional. The narration uses a synthetic voice
generated locally with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M).

## 0:00 · One patient, two treatments

Imagine a patient with cancer who could receive either of two treatments. How
likely is a response by six months under each option? The chart shows what happened
under just one of them.

> **On screen**  The example patient is 62, has high disease severity and a positive
> biomarker, and responded to treatment A. Their outcome under B is unknown.

## 0:11 · Why the groups can differ

In our example, disease severity affects both treatment choice and the chance of
response. That can distort a comparison of the two groups. A biomarker might also
change how much one treatment helps relative to the other.

## 0:26 · Simulating studies

To train the foundation model, we simulate many studies. Each study follows a
program that sets rules for treatment choice and outcomes. The mix of rules, called
the prior, shapes what the model learns to expect.

> **On screen**  The studies vary in how patients receive treatment and whether the
> benefit depends on one marker or a combination of markers.

## 0:40 · What the model sees

Within each study, the model sees a group of patients called the context. It sees
their starting characteristics, treatments, and observed outcomes. For another
patient, it gets only the record from before treatment.

> **On screen**  The context table shows severity, marker status, treatment and
> response. The last row contains only severity and marker status.

## 0:53 · How the model compares patients

The model estimates how patient characteristics predict treatment choice and
outcome. It looks for patterns in what remains after accounting for those
predictions. A neural network weighs information across patients and features to
refine both response estimates.

> **On screen**  The regressions produce residuals, the differences between observed
> and predicted values. The model looks for relationships between these residuals
> that vary with patient characteristics.

## 1:10 · Learning from the answers

The simulator knows the response probability under each treatment. We compare the
predictions with those probabilities and check the difference between them. Errors
guide updates to the model as it practices on more studies.

> **On screen**  The model predicts 32% under A and 37% under B. The simulator gives
> 30% under A and 40% under B. The predicted difference of 5 percentage points falls
> 5 points short of the simulated difference.

## 1:24 · Learning from health records

First we train the model on tables. Then we teach it to use patient histories. A
language model encodes clinical notes. A second network learns patterns over time
across notes, lab results, and visits. Training mixes these histories with more
studies in table form.

> **On screen**  The timeline leads from a clinical note to a lab result, a visit
> and another note. The model adds 32 learned features to the patient table.

## 1:42 · A new cohort

In a new study, the trained model uses that cohort as context, with its network
weights fixed. Suppose it estimates a 40% response probability under treatment A,
and 52% under B. That’s a difference of 12 percentage points for patients with this
profile.

> **On screen**  Two grids of 100 dots illustrate the estimated response
> probabilities. The first has 40 colored dots and the second has 52.

## 2:00 · Testing across studies

Independently designed simulations test whether the model ranks patients correctly
and estimates the size of the effect. Each round’s findings guide the next training
mix. A separate set of results stays sealed for a final assessment.

> **On screen**  For three profiles, the simulator gives effects of +4, +9 and +14
> percentage points. Estimates of +3, +6 and +9 rank the profiles correctly while
> understating each effect.

## 2:16 · Interpreting the estimate

With real records, a causal interpretation depends on the study design. Both
options need to be represented among similar patients. We also need to account for
factors that influence both treatment and response. The estimate is an average for
patients with this profile. An individual outcome remains uncertain.
