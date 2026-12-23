"""Module 2 - rule-based anomaly detector over simulated network/login metadata.
logs.csv columns: timestamp, user, event (login|outbound|message), value, contact
Rules (per user, baseline = first BASELINE_DAYS days):
  R1 daily logins        > mean + K*std
  R2 daily outbound MB   > mean + K*std
  R3 daily messages to one contact > mean + K*std
"""
import sys
import pandas as pd

K = 2.0
BASELINE_DAYS = 7

def detect(logs: pd.DataFrame) -> pd.DataFrame:
    logs = logs.copy()
    logs["timestamp"] = pd.to_datetime(logs["timestamp"])
    logs["day"] = logs["timestamp"].dt.floor("D")
    start = logs["day"].min()
    daily = {
        "R1_logins": logs[logs.event == "login"].groupby(["user", "day"]).size(),
        "R2_outbound_mb": logs[logs.event == "outbound"].groupby(["user", "day"])["value"].sum(),
        "R3_msgs_to_contact": logs[logs.event == "message"].groupby(["user", "contact", "day"]).size()
                                  .groupby(["user", "day"]).max(),
    }
    alerts = []
    for rule, series in daily.items():
        s = series.reset_index(name="v")
        base = s[s.day < start + pd.Timedelta(days=BASELINE_DAYS)]
        stats = base.groupby("user")["v"].agg(["mean", "std"]).fillna(0)
        test = s[s.day >= start + pd.Timedelta(days=BASELINE_DAYS)].join(stats, on="user")
        hit = test[test.v > test["mean"] + K * test["std"]]
        for _, r in hit.iterrows():
            alerts.append({"user": r.user, "day": r.day.date(), "rule": rule,
                           "value": r.v, "threshold": round(r["mean"] + K * r["std"], 2)})
    return pd.DataFrame(alerts)

def score(alerts: pd.DataFrame, truth: pd.DataFrame, total_user_days: int) -> dict:
    """truth: rows (user, day) of injected attack events."""
    a = set(zip(alerts.user, alerts.day.astype(str))) if len(alerts) else set()
    t = set(zip(truth.user, truth.day.astype(str)))
    tp, fp, fn = len(a & t), len(a - t), len(t - a)
    tn = total_user_days - tp - fp - fn
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "FPR": fp / (fp + tn) if fp + tn else 0}

if __name__ == "__main__":
    out = detect(pd.read_csv(sys.argv[1]))
    print(out.to_string(index=False))
