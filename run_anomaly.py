"""Runs the Module 2 detector on logs.csv, scores it against truth.csv and draws Figure 4.4.
Scoring unit: one user on one day (user-day), after the 7-day baseline.
"""
import pandas as pd
import matplotlib.pyplot as plt
from anomaly_detector import detect, score, BASELINE_DAYS

logs = pd.read_csv("logs.csv")
truth = pd.read_csv("truth.csv")
d = pd.to_datetime(logs.timestamp).dt.floor("D")
after = d >= d.min() + pd.Timedelta(days=BASELINE_DAYS)
n = len(set(zip(logs.user[after], d[after])))      # user-days with at least one event
alerts = detect(logs)
print(alerts.to_string(index=False))
print("events:", len(logs), "users:", logs.user.nunique(), "scored user-days:", n)
print("alerts:", len(alerts), score(alerts, truth, n))

# false positives explained: rules fired, and alerts on the day after an attack
hits = set(zip(truth.user, truth.day.astype(str)))
alerts["day"] = alerts.day.astype(str)
days = alerts.groupby(["user", "day"]).rule.nunique().reset_index(name="rules")
days["hit"] = [(u, x) in hits for u, x in zip(days.user, days.day)]
prev = lambda u, x: (u, str((pd.Timestamp(x) - pd.Timedelta(days=1)).date())) in hits
fp = days[~days.hit]
print("FP on the day after an attack:", sum(prev(u, x) for u, x in zip(fp.user, fp.day)))
print("user-days with 2+ rules: TP", (days.hit & (days.rules > 1)).sum(),
      "FP", (~days.hit & (days.rules > 1)).sum())

users = sorted(logs.user.unique())
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for hit, c, m, name in [(True, "green", "o", "True positive"), (False, "red", "x", "False positive")]:
    s = days[days.hit == hit]
    ax.scatter(pd.to_datetime(s.day), s.user.map(users.index), c=c, marker=m, label=f"{name} (n = {len(s)})")
ax.set_yticks(range(len(users)), users)
ax.invert_yaxis()
ax.set_xlabel("Date (one marker = one flagged user-day)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig("fig4_4.png", dpi=200)
