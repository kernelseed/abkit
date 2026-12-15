# A/B testing toolkit

Tools for designing and analysing A/B tests, written from first principles and checked by simulation: power analysis, CUPED variance reduction, sequential testing and sample ratio mismatch (SRM) detection.

The main deliverable is the notebook, **[notebooks/ab_testing_toolkit.ipynb](notebooks/ab_testing_toolkit.ipynb)**. It explains each method, tests it on simulated experiments, and ends with a one-page experiment checklist. The statistics live in a small tested package, `abkit`.

All data is synthetic, generated with fixed seeds.

![False positive rate rises from 5% to 28% over 30 daily peeks](docs/peeking.png)

## Key results

| Question | Result |
|---|---|
| How many users to detect a 10% → 11% conversion lift (80% power)? | **14,751 per arm**. Over 2,000 simulated experiments, empirical power was 78.8% (simulation noise ±1.8 points) |
| Do the sample sizes agree with statsmodels? | Exactly for means; within **0.2%** for proportions, where statsmodels uses a different approximation |
| What does CUPED save? | **49%** of users at a pre/post correlation of 0.7, and 25% at 0.5, with no detectable bias. At 0.7, power rises from 71% to 94% with the same users |
| What does daily peeking cost? | Over 30 days the false positive rate rises from 5% to **28%** |
| Can you peek safely? | Yes. An O'Brien-Fleming-type boundary brings it back to 5% for about 2 points of power, and finishes tests with a real lift in **22.5 days** on average instead of 30 |
| Does a broken split matter? | Losing 4% of treatment users (all non-converters) made a treatment with **no effect** look significant in **66.5%** of tests. The SRM check caught every one |

Peeking policies compared, over 30 daily looks and 2,000 simulated tests each:

| Policy | False positive rate (simulated) | False positive rate (exact) | Power | Average days to finish with a real lift |
|---|---|---|---|---|
| Single look at day 30 | 5.2% | 5.0% | 79.5% | 30.0 |
| Alpha spending (O'Brien-Fleming type) | 5.5% | 5.0% | 77.2% | 22.5 |
| Always valid (mSPRT) | 0.8% | 1.2% | 50.9% | 24.1 |
| Bonferroni over 30 looks | 1.1% | 1.5% | 47.1% | 24.2 |
| Naive peeking | 27.7% | 28.0% | not comparable | not comparable |

## How to run

Needs Python 3.12 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest --cov=abkit                                  # unit tests
jupyter notebook notebooks/ab_testing_toolkit.ipynb # about a minute to run on a laptop CPU
```

Using the package directly, from the repo root:

```python
import abkit

abkit.sample_size_proportions(baseline=0.10, mde=0.01)  # 14751
abkit.srm_test([50_000, 48_000]).is_mismatch            # True
abkit.obf_bounds([0.2, 0.4, 0.6, 0.8, 1.0])             # [4.88, 3.36, 2.68, 2.29, 2.03]
```

## Layout

```
abkit/
  power.py       sample size and power for proportions and means
  cuped.py       CUPED adjustment, Welch intervals, variance reduction
  sequential.py  alpha spending, mSPRT, exact error rates under peeking
  srm.py         chi-square check on arm counts
notebooks/       the main notebook, with outputs
tests/           checks against statsmodels, SciPy, published tables and simulation
```

## What I learned

- **The MDE matters more than anything else in the design.** Sample size grows with its inverse square, so halving it costs four times the users.
- **CUPED's gain depends on the covariate, not the maths.** Savings equal the squared correlation: 0.7 halves the sample, 0.3 saves only 9%.
- **"Valid at any time" has a price.** With a fixed 30-day horizon, mSPRT had 51% power against 77% for alpha spending. It suits tests with no planned end; otherwise alpha spending is the better choice.
- **Data quality comes before statistics.** A split of 48.8% instead of 50% is easy to dismiss, and it was enough to make a useless change look like a win.
- **Check your reference as well as your code.** My power formula disagreed with statsmodels for unequal splits. A simulation of a million experiments showed both were right: the two number the arms differently.

## Limitations

The simulations are cleaner than real experiments: users are independent, effects are constant over time, and revenue is normally distributed. Real revenue is skewed, so check the variance estimate and consider capping outliers. Ratio metrics, clustered randomisation and multiple-comparison corrections are out of scope.

## References

- Deng, Xu, Kohavi & Walker (2013), *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*
- Armitage, McPherson & Rowe (1969), *Repeated Significance Tests on Accumulating Data*
- Lan & DeMets (1983), *Discrete Sequential Boundaries for Clinical Trials*
- Johari, Koomen, Pekelis & Walsh (2017), *Peeking at A/B Tests*

## License

[MIT](LICENSE)
