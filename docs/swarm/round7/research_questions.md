# What would be worth testing after Round 7?

These are research priorities suggested by the [results](report.md). These suggestions predate the request for Round 8. The Round 8 protocol will define its own choices. Treat all Round 7 mechanisms and numbers as exposed. A future generator team should work from broad requirements and independently choose mechanisms and difficulty.

## 1. Reduce population bias first

In the [signed error breakdown](interpretation.md), prediction error and weight error had a large product on three nulls and on Endurance. In six of the seven missed candidate null intervals, the estimated effect was already flat. Changing only the heterogeneity gate would leave the population estimate untouched.

Start with frozen text and numeric encoders. Compare the corrected reference, phrase adjustment alone, and a change to the **actual weights used in targeting**. Cross these two switches on development data. The earlier [curved phrase model](balance.md) changed the nuisance candidates. It left the weight library in place.

One proposal is an arm-specific calibration candidate with a small set of joint structured and phrase features in addition to the current [linear and kernel bases](../../../oci/swarm_pipeline/round3_components.py). Choose the feature families before fitting. Include plausible prognostic features even when their marginal association with treatment is weak. Learn the actual representation and regularization separately within each applicable training partition. Preserve the direct balancing basis's restriction to baseline data and assignment. No held-out labels, oracle probabilities, effect directions or study identifiers enter the fit.

On held-out rows, compare imbalance under the actual targeting weights on features omitted from the calibration loss. Also report effective sample size, mass errors, maximum weights and changes in the estimated arm means. During evaluation only, check the signed product against simulation truth. Better empirical balance can still miss unmeasured confounding. Reject a proposed improvement if it depends on extreme weights or systematic false suppression.

## 2. Test interval behavior independently

Use many cheaper, independently drawn synthetic studies for null calibration and fewer expensive end-to-end text studies. Report signed bias, empirical SD of estimates, mean reported SE, width and both tails of noncoverage separately. Five draws per law are too few. For illustration, at a 95% hit probability the Monte Carlo SE of a hit rate from 200 independent draws of one law is about 1.54 percentage points. Shared samples or laws change that calculation.

Include sizeable positive and negative effects as well as exact nulls, weak and strong overlap, and both continuous and scheduled follow-up. Distinguish sign errors of point estimates from intervals that exclude the truth or imply the wrong sign. A wider interval does not repair systematic bias. Reserve any rule for making an interval wider for independent testing.

## 3. Isolate the heterogeneity problem

Compare the sparse prior on its own with an effect library that keeps terms supported across multiple subsamples of the training rows. Retain a dense candidate to detect losses when many weak effects are real. The [paired width experiment](width.md) gives a clear control design. Fix patients and outcomes within a pair, then add irrelevant measurements. Include correlated distractors. Measure error relative to each method's own constant effect, centered error, spread, null openings and stability under added columns.

Keep the encoder fixed until the adjustment comparisons can be interpreted. Test phrase transfer separately with genuine unfamiliar wording, then verify how often it actually changes the representation. Require separate evidence on hard supported controls and subtle support gaps. Choose any next candidate using development data, lock one comparison and evaluate it once on fresh cases.

## 4. Measure the value of actual timelines

The [input walkthrough](pipeline.md) identifies an evidence gap. The study can already use repeated labs, vitals and patient reports. The Round 7 multimodal panel used only a short PRO stream alongside baseline fields and text. It cannot settle whether richer sequences improve adjustment. There is no native encounter stream in V3.5.

Start by auditing data availability at the decision time. Encounters have service dates and codes can be recorded later. Include code information only when its availability at baseline can be defended. Keep the encounter setting, diagnosis category and procedure system distinct. Compare no encounter history with prespecified counts and recency. Then compare those summaries with event embeddings on the same patients. Keep the text encoder, causal models and support rules fixed during the comparison. An upstream encoder trained using study labels belongs inside the relevant training partitions. For an external frozen encoder document its training populations and check overlap.

Ask the generators to distinguish clinical trajectory, measurement frequency and documentation practices. Include controls where order has no value and settings where adjusting for utilization can induce bias. Compare identical last values with different trajectories and examine substantial shifts in care setting and coding. A useful history representation should improve an appropriate causal target on genuinely new populations. Better prediction of service use by itself is weak evidence.
