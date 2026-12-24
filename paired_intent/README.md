# When does access to an auxiliary forecast change the decision?

Read the three protocols and the results in chronological order. All new results below come from a simulated three-agent junction. The manuscript's original 2,400 matched roots are a separate cohort.

## Result

Direct won the original matched comparison. Its regret was 0.3180, against 3.3769 for the best action reachable with two edits even with hindsight. The gap between them is 3.0589. Optimizing the selector with that interface cannot close this gap on those roots.

We next tested a deployment in which a forecast can convey new information about another driver's yielding behavior. In two independent confirmation studies an allocator trained to choose edit sets jointly beat a learned, unqueried Direct policy. A fixed pair of reads followed by direct action selection gave the lowest regret among the learned rules tested. The results support a reason to purchase forecasts in this simulation. They offer weaker support for adaptive placement when the system can choose its own action after reading.

| Mean regret, lower is better | C | D |
|---|---:|---:|
| Direct with Base and planner features | 0.7933 | 0.7608 |
| Original singleton-gain H, two edits and a frozen planner | 0.7389 | 0.6819 |
| Joint-gain selector, up to two edits and a frozen planner | 0.6602 | 0.6225 |
| Best fixed edit set on training data and a frozen planner | 1.6502 | 1.5852 |
| Fixed two reads, learned direct action head | 0.4953 | 0.4890 |
| Optimistic lower bound, any policy acting before a read | 0.6559 | 0.6221 |
| Oracle pre-read choice of edit set for a frozen planner | 0.5624 | 0.5361 |
| Oracle action given the external cue | 0.4078 | 0.3985 |
| Learned clearance model selecting up to two edits | 1.0252 | 0.9268 |
| Direct reading the clearance model's chosen cells | 0.6814 | 0.6452 |

For joint selection minus the regular Direct policy the prespecified contrasts in the confirmation stage were −0.1331 [−0.1895, −0.0778] and −0.1384 [−0.1916, −0.0863]. For fixed-read Direct minus the optimistic no-query lower bound the differences were −0.1606 [−0.2036, −0.1184] and −0.1331 [−0.1745, −0.0936]. Each replication used eight independent training sets of 1,800 paired geometries and a shared test set of 12,000 fresh paired geometries. Intervals use a crossed bootstrap of training cohorts and held-out geometries, adjusted for the six specified contrasts within each replication (99.167%). The protocols were recorded locally before their respective runs. The confirmation experiment followed inspection of exploration results.

## Simulator and interpretation

Given exactly the same initial positions, velocities and Base forecasts, the lead vehicle has one of two equally probable yielding modes. They change the reference simulator's yielding coefficient to 1.2 or 5.8. The auxiliary forecast uses a cue which reports the mode correctly 90% of the time in the primary comparison. The cue drives the auxiliary simulator's two coefficients, 1.5 and 6.1. These values specify a controlled simulation. Their real-world accuracy has not been measured. All branches retain the three schedule options, nine forecast cells, 24-step horizon and the native planner's threshold cost. Reference costs are evaluated on the mean trajectory of 32 response draws. Methods average analytically over true modes and cue outcomes. The latent label is unavailable for purchasing and action selection. The training set contains paired counterfactual supervision for both modes.

The no-query bound gives each test geometry the best single action averaged over both possible reference modes. It even uses the realized offline reference estimates to choose that common action. A policy deprived of the cue can never do better on those paired contexts. A mask oracle may choose the best mask for the geometry in hindsight but must use the same mask for either cue; the planner then acts on the edited forecasts.

In all 16 confirmation fits the fixed-read rule chose the first time block for the slowest and fastest candidate schedules. The two possible, noiseless auxiliary outputs were distinguishable in those cells on every confirmation geometry. The fixed-pair read therefore had the same information bound as access to the whole binary cue. The learned action reader remained above that bound. Adaptive placement matters much more when the consuming planner must use the edited cells in place. The experiment does not establish that comparable sensor information exists in the submitted matched benchmark.

## Failed hypotheses and earlier runs

* The original simulator's low-label hypothesis failed. At 64 training scenes H versus Direct was 1.705 versus 0.242 in A and 1.561 versus 0.228 in B. Each replication used 12 training cohorts and 4,500 fresh test scenes. Training budgets 16, 256 and 1,800 were also evaluated. See curve.json.
* In the hidden-intent exploration, H failed the specified test of beating the no-query lower bound. Its regrets were 0.698 and 0.755 versus bounds of 0.646 and 0.685. Direct reading exactly H's cells scored 0.507 and 0.523. Joint selection beat ordinary Direct in both exploratory datasets, motivating the separate confirmation. With a chance-level cue, the signal bound equalled the no-query bound and H scored 1.176 and 1.219, worse than ordinary Direct. The trained policies were held fixed across cue reliabilities.
* The new clearance model failed the primary confirmation endpoint in both replications. It used only 0.086 and 0.083 cells per geometry on average. Its deficit to the no-query bound was 0.369 and 0.305. Joint selection was a prespecified confirmation contrast for the earlier exploratory finding.
* Original H's confirmation point estimates favor H, while one adjusted interval is extremely close to zero. The nominal 10,000-draw endpoints are in confirm_C.json and confirm_D.json. See precision.json for a 100,000-draw numerical sensitivity check of the same contrast on the same data. The more precise adjusted intervals are [−0.10798, −0.000012] and [−0.13258, −0.02640]. This numerical check provides no additional independent replication.


## Reproduction

Run with Python 3.12.3, NumPy 1.26.4 and scikit-learn 1.5.1. The optional plot uses matplotlib and the precision check uses threadpoolctl. From the extracted directory run the following scripts in order.

```text
python -s curve.py
python -s paired_intent.py
python -s confirmation.py
python -s precision.py
python -s figure.py
```

The JSON summaries are accompanied by compressed arrays containing paired scene losses. Each confirmation array has shape (8 training fits, 12000 fixed test contexts). The six contrasts retain their original sign, method minus comparator. Reduced regret favors the first method. The figure uses the original 10,000-draw intervals for all contrasts. A separate audit on 48 fresh geometries verified that the clearance-based evaluator exactly matches the full trajectory planner's action for all 46 allowed masks and both cues. Altering unread cells by 10,000 left the confirmation reader's inputs exactly unchanged.
