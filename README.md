# A/B Test: Does Moving a Game Gate Hurt Player Retention?

**Bayesian A/B test on 90,189 mobile game players**

## Business question
In the mobile game *Cookie Cats*, players hit a "gate" that forces a wait or an in-app purchase. The developer tested moving the first gate from **level 30 to level 40**. Did that change how many players came back after 1 day and 7 days?

## Data
- [Mobile Games A/B Testing dataset (Kaggle)](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing): 90,189 players randomly assigned to two groups
- `gate_30` (control): 44,700 players · `gate_40` (treatment): 45,489 players
- Outcomes: `retention_1` (returned after 1 day), `retention_7` (returned after 7 days)

## Method
1. Checked the data for missing values and converted the retention flags to 0/1.
2. Calculated retention rates for each group.
3. Built a **Bayesian A/B test with PyMC**: Beta priors on each group's retention rate and Binomial likelihoods for the observed returns.
4. Sampled the posterior (2,000 draws after 1,000 tuning steps) and calculated the **probability that gate_40 beats gate_30**.
5. Plotted the posterior of the difference with a 95% credible interval and a region of practical equivalence (±0.5 percentage points).

## Results

| Metric | gate_30 (control) | gate_40 (treatment) | P(gate_40 is better) |
|---|---|---|---|
| 1-day retention | 44.8% | 44.2% | **4.2%** |
| 7-day retention | 19.0% | 18.2% | **0.1%** |

### Posterior of the difference (gate_40 − gate_30)
![1-day retention](ret_rate1.png)
![7-day retention](ret_rate7.png)

## Recommendation
**Keep the gate at level 30.** Moving it to level 40 lowered retention, and the effect is strongest for 7-day retention: there is only a 0.1% chance the new version is better. Since long-term retention drives revenue, the change should not be rolled out.

## Tools
Python · pandas · PyMC · ArviZ · Matplotlib

## How to run
```bash
pip install pandas pymc arviz matplotlib
python ab_test.py
# or open assignment_notebook.ipynb
```

---
*Built for ECON 8310 Business Forecasting, University of Nebraska Omaha.*
