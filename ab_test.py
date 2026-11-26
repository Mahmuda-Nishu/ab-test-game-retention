"""Bayesian A/B test: does moving the first gate in Cookie Cats from
level 30 to level 40 change 1-day and 7-day player retention?

Run:  pip install pandas pymc arviz matplotlib
      python ab_test.py
"""

import pandas as pd

url = "https://raw.githubusercontent.com/dustywhite7/Econ8310/master/AssignmentData/cookie_cats.csv"
df = pd.read_csv(url)

print(df.head())
df.info()
print(df.isnull().sum())

df['retention_1'] = df['retention_1'].astype(int)
df['retention_7'] = df['retention_7'].astype(int)

grouped = df.groupby('version')[['retention_1', 'retention_7']].agg(['sum', 'count'])
print(grouped)

# Import libraries
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt

# Summary stats for each group, calculated from the data
n1_30 = n7_30 = int(grouped.loc['gate_30', ('retention_1', 'count')])
n1_40 = n7_40 = int(grouped.loc['gate_40', ('retention_1', 'count')])
ret1_30 = int(grouped.loc['gate_30', ('retention_1', 'sum')])
ret1_40 = int(grouped.loc['gate_40', ('retention_1', 'sum')])
ret7_30 = int(grouped.loc['gate_30', ('retention_7', 'sum')])
ret7_40 = int(grouped.loc['gate_40', ('retention_7', 'sum')])

for label, a, na, b, nb in [("1-day", ret1_30, n1_30, ret1_40, n1_40),
                            ("7-day", ret7_30, n7_30, ret7_40, n7_40)]:
    print(f"{label} retention: gate_30 = {a/na:.1%}, gate_40 = {b/nb:.1%}")

# Define reusable Bayesian A/B test function
def bayesian_ab_test(success_a, total_a, success_b, total_b, title="Retention"):
    with pm.Model() as model:
        # Priors
        p_a = pm.Beta("p_a", alpha=1, beta=1)
        p_b = pm.Beta("p_b", alpha=1, beta=1)

        # Likelihoods
        pm.Binomial("obs_a", n=total_a, p=p_a, observed=success_a)
        pm.Binomial("obs_b", n=total_b, p=p_b, observed=success_b)

        # Posterior difference
        delta = pm.Deterministic("delta", p_b - p_a)

        # Sampling
        trace = pm.sample(2000, tune=1000, return_inferencedata=True, progressbar=True)

    # Plot posterior of delta
    az.plot_posterior(
        trace,
        var_names=["delta"],
        hdi_prob=0.95,
        point_estimate="mean",
        ref_val=0,
        rope=[-0.005, 0.005],
        figsize=(8, 4)
    )
    plt.title(f"{title} — Posterior of Difference (gate_40 - gate_30)", fontsize=14)
    plt.xlabel("Difference in retention rate", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Print probability
    prob = (trace.posterior["delta"] > 0).mean().item()
    print(f"→ Probability that gate_40 > gate_30: {prob:.3f}")

# Run analysis
bayesian_ab_test(ret1_30, n1_30, ret1_40, n1_40, title="1-Day Retention")
bayesian_ab_test(ret7_30, n7_30, ret7_40, n7_40, title="7-Day Retention")
