"""
Week 5 - Satisfaction Driver Analysis (Deliverable 5)

Reads the Week 4 rule file that predicts SatisfactionLevel_Low, removes rules that use
LeftCompany_Yes as a condition (they describe people who already left), and reports the
two workload profiles. If the Week 3 binned dataset is available it also counts how many
employees fit each profile.

Run: python week5_driver_analysis.py
     python week5_driver_analysis.py --rules outputs/week4/rules_predicting_satisfaction.csv
"""
import argparse
import os
import pandas as pd

RULES = os.path.join("outputs", "week4", "rules_predicting_satisfaction.csv")
BINNED = os.path.join("outputs", "week3", "cleaned_binned_dataset.csv")
OUT = os.path.join("outputs", "week5")


def load_rules(path):
    r = pd.read_csv(path)
    n_all = len(r)
    r = r[~r["antecedent"].str.contains("LeftCompany_Yes")].copy()
    print(f"Rules predicting low satisfaction: {n_all}; kept after removing LeftCompany_Yes: {len(r)}")
    return r


def tag_profile(ante):
    if "NumberProject_Underloaded" in ante:
        return "Underloaded (2 projects)"
    if "NumberProject_Overloaded" in ante:
        return "Overloaded (6-7 projects)"
    return "Other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=RULES)
    ap.add_argument("--binned", default=BINNED)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    r = load_rules(a.rules)
    r["profile"] = r["antecedent"].apply(tag_profile)
    r = r.sort_values(["lift", "confidence", "support"], ascending=False)
    cols = ["profile", "antecedent", "support", "confidence", "lift"]
    r[cols].to_csv(os.path.join(OUT, "satisfaction_driver_rules.csv"), index=False)

    summary = r.groupby("profile").agg(rules=("lift", "size"), max_lift=("lift", "max"),
                                       max_confidence=("confidence", "max"),
                                       max_support=("support", "max")).round(4)
    print("\nProfile summary:\n", summary.to_string())
    summary.to_csv(os.path.join(OUT, "profile_summary.csv"))
    print("\nTop 5 rules:\n", r[cols].head(5).to_string(index=False))

    # Optional: size of each profile in the data (needs the Week 3 binned file)
    if os.path.exists(a.binned):
        d = pd.read_csv(a.binned)
        sat = d["SatisfactionLevel"].astype(str).str.contains("Low")
        for name, mask in {"Underloaded (2 projects)": d["NumberProject"].astype(str).str.contains("Underloaded"),
                           "Overloaded (6-7 projects)": d["NumberProject"].astype(str).str.contains("Overloaded")}.items():
            print(f"{name}: {int(mask.sum())} employees, {sat[mask].mean():.1%} low satisfaction "
                  f"(company: {sat.mean():.1%})")
    else:
        print(f"\n[info] {a.binned} not found - skipping profile head-counts.")


if __name__ == "__main__":
    main()
