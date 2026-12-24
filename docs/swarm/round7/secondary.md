# Supplementary reporting plan

24 December 2026 · Before the estimator lock and generator disclosure

The [decision](protocol.md) is fixed. After the independent results are committed, use the [offline display](explore.py) to show the two main outcomes, every paired draw, point withholding, interval misses and support counts. Calculate each scenario mean from both methods' unrounded losses on exactly the same eligible draws. For each represented scenario, also show the change after leaving just that scenario out of the equally weighted mean. Omit missing pairs and show the resulting denominators. When removing a scenario leaves none, show an unavailable result. This is a sensitivity analysis for dependence on one scenario. It cannot turn an incomplete endpoint into a win, and has no role in the gate.

The display uses local HTML, expandable rows and CSS, without external resources. The change axis is scaled to the largest absolute paired change within each endpoint. The signs, numeric values and equal-scenario weighting apply to both endpoints. Dots can coincide with a mean. The detailed tables display the individual components in their original units. The [independent recount](recount/README.md) checks the underlying decision separately.

The [manual column inventory](manual_columns.py) will count how often the direct assignment screen could have omitted eligible columns or merged separate levels. Compare the original zero substitution and six-decimal normalization with exact membership including a separate missing level. Count columns with missing context data, differing cell counts, more than 32 eligible columns per study and more than eight columns entering consideration for the joint search. Also report missing query entries. The inventory looks at the supplied manual matrix. Early exits may prevent a scan. Some studies have a separate follow-up matrix derived from their histories. No estimate of the effect of a change to the screen is possible from these frequencies. Do not refit on the new studies.

Use the archived generator revision and previously verified prediction and score commits. Write both outputs outside the original results folder.

```bash
d=docs/swarm/round7
~/thisenv/bin/python -I -B "$source/$d/explore.py" "$repo/$d/results" > "$out/compare.html"
~/thisenv/bin/python -I -B "$source/$d/manual_columns.py" "$repo" > "$out/manual_columns.csv"
```
