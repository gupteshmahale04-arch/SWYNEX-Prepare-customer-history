# Task 02 - Customer Churn Analysis (simulated practice dataset)
# Run: python churn_analysis.py
# Dependencies: pandas, numpy, matplotlib, seaborn

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
EVIDENCE_DIR = BASE_DIR / "evidence"
OUTPUT_DIR.mkdir(exist_ok=True)
EVIDENCE_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")

REQUIRED = ["customer_id", "tenure_months", "monthly_charge", "tickets", "contract", "churn"]
NUMERIC = ["tenure_months", "monthly_charge", "tickets"]


def validate_dataset(data):
    """Return a list of validation errors; empty list means valid under documented rules."""
    errors = []
    missing_cols = [c for c in REQUIRED if c not in data.columns]
    if missing_cols:
        return [f"Missing required columns: {missing_cols}"]
    if data.empty:
        errors.append("Dataset is empty.")
    if data[REQUIRED].isna().any().any():
        errors.append("Missing values found in required fields.")
    for col in NUMERIC:
        if not pd.api.types.is_numeric_dtype(data[col]):
            errors.append(f"{col} must be numeric.")
        elif not np.isfinite(data[col].to_numpy(dtype=float)).all():
            errors.append(f"{col} contains non-finite values.")
        elif (data[col] < 0).any():
            errors.append(f"{col} contains negative values.")
    if not data["churn"].isin([0, 1]).all():
        errors.append("churn must contain only 0 and 1.")
    if data["customer_id"].astype(str).str.strip().eq("").any():
        errors.append("Blank customer_id found.")
    if data["contract"].astype(str).str.strip().eq("").any():
        errors.append("Blank contract category found.")
    return errors


def add_rate(grouped):
    result = grouped.copy()
    result["churn_rate_pct"] = (result["churn_rate"] * 100).round(2)
    return result.drop(columns=["churn_rate"])


def main():
    input_path = DATA_DIR / "practice-data.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Place practice-data.csv in {DATA_DIR}")
    df = pd.read_csv(input_path)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nData dictionary:")
    dictionary_path = DATA_DIR / "data-dictionary.csv"
    if dictionary_path.exists():
        print(pd.read_csv(dictionary_path).to_string(index=False))

    # 1. Data quality profile
    profile = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(df[c].isna().sum()) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    profile.to_csv(OUTPUT_DIR / "data_quality_profile.csv", index=False)
    df.describe(include="all").transpose().to_csv(OUTPUT_DIR / "descriptive_statistics.csv")

    # 2. Validation of the supplied dataset
    errors = validate_dataset(df)
    validation_cases = [
        ("T01", "Normal input", df.copy(), True),
        ("T02", "Empty input", df.iloc[0:0].copy(), False),
    ]
    negative = df.copy()
    if len(negative):
        negative.loc[negative.index[0], "tenure_months"] = -1
    validation_cases.append(("T03", "Constraint violation: negative tenure", negative, False))
    invalid_churn = df.copy()
    if len(invalid_churn):
        invalid_churn.loc[invalid_churn.index[0], "churn"] = 9
    validation_cases.append(("T04", "Constraint violation: churn outside 0/1", invalid_churn, False))
    missing_input = df.copy()
    if len(missing_input):
        missing_input.loc[missing_input.index[0], "tickets"] = np.nan
    validation_cases.append(("T05", "Missing required value", missing_input, False))

    validation_rows = []
    for test_id, case, sample, expected_valid in validation_cases:
        observed_errors = validate_dataset(sample)
        observed_valid = len(observed_errors) == 0
        passed = observed_valid == expected_valid
        validation_rows.append({
            "test_id": test_id,
            "test_case": case,
            "expected": "Accept" if expected_valid else "Reject",
            "observed": "Accepted" if observed_valid else "Rejected: " + "; ".join(observed_errors),
            "pass_fail": "PASS" if passed else "FAIL",
            "evidence": "validate_dataset() result"
        })
    validation_report = pd.DataFrame(validation_rows)
    validation_report.to_csv(OUTPUT_DIR / "validation-results.csv", index=False)
    if errors:
        print("\nInput validation issues:", errors)
    else:
        print("\nInput validation: PASS")

    if errors:
        raise ValueError("Supplied dataset failed validation. Review errors before analysis: " + "; ".join(errors))

    # Preserve original; create a separate analysis copy. Do not silently impute or delete.
    work = df.copy()
    work["customer_id"] = work["customer_id"].astype(str).str.strip()
    work["contract"] = work["contract"].astype(str).str.strip()

    # 3. Overall churn summary
    total = len(work)
    churned = int((work["churn"] == 1).sum())
    overall = pd.DataFrame([{
        "total_records": total,
        "churned_records": churned,
        "not_churned_records": int((work["churn"] == 0).sum()),
        "overall_churn_rate_pct": round(work["churn"].mean() * 100, 2)
    }])
    overall.to_csv(OUTPUT_DIR / "overall_churn_summary.csv", index=False)

    # 4. Tenure analysis: quartiles based on the observed distribution.
    work["tenure_group"] = pd.qcut(work["tenure_months"], q=4, duplicates="drop")
    tenure = (work.groupby("tenure_group", observed=True)
        .agg(total_records=("churn", "count"), churned_records=("churn", "sum"), churn_rate=("churn", "mean"))
        .reset_index())
    tenure = add_rate(tenure)
    tenure.to_csv(OUTPUT_DIR / "churn_by_tenure.csv", index=False)

    # 5. Support tickets: exact ticket-count groups preserve the discrete supplied values.
    tickets = (work.groupby("tickets")
        .agg(total_records=("churn", "count"), churned_records=("churn", "sum"), churn_rate=("churn", "mean"))
        .reset_index().sort_values("tickets"))
    tickets = add_rate(tickets)
    tickets.to_csv(OUTPUT_DIR / "churn_by_ticket_count.csv", index=False)

    # Optional ticket quartiles for a compact segment comparison.
    work["ticket_group"] = pd.qcut(work["tickets"], q=4, duplicates="drop")
    ticket_segments = (work.groupby("ticket_group", observed=True)
        .agg(total_records=("churn", "count"), churned_records=("churn", "sum"), churn_rate=("churn", "mean"))
        .reset_index())
    ticket_segments = add_rate(ticket_segments)
    ticket_segments.to_csv(OUTPUT_DIR / "churn_by_ticket_segment.csv", index=False)

    # 6. Compare average and median values by churn label.
    comparison = (work.groupby("churn")
        .agg(total_records=("customer_id", "size"), avg_tenure_months=("tenure_months", "mean"),
             median_tenure_months=("tenure_months", "median"), avg_tickets=("tickets", "mean"),
             median_tickets=("tickets", "median"), avg_monthly_charge=("monthly_charge", "mean"),
             median_monthly_charge=("monthly_charge", "median"))
        .reset_index())
    comparison["customer_status"] = comparison["churn"].map({0: "Not churned", 1: "Churned"})
    comparison.to_csv(OUTPUT_DIR / "churned_vs_not_churned.csv", index=False)

    # 7. Contract analysis (supplementary EDA)
    contract = (work.groupby("contract")
        .agg(total_records=("churn", "count"), churned_records=("churn", "sum"), churn_rate=("churn", "mean"))
        .reset_index())
    contract = add_rate(contract)
    contract.to_csv(OUTPUT_DIR / "churn_by_contract.csv", index=False)

    # 8. Combined tenure x tickets analysis
    combined = (work.groupby(["tenure_group", "ticket_group"], observed=True)
        .agg(total_records=("churn", "count"), churned_records=("churn", "sum"), churn_rate=("churn", "mean"))
        .reset_index())
    combined = add_rate(combined)
    combined.to_csv(OUTPUT_DIR / "churn_by_tenure_and_tickets.csv", index=False)

    # 9. Customer ID repetition and label consistency diagnostics
    customer_check = (work.groupby("customer_id")
        .agg(record_count=("churn", "size"), distinct_churn_labels=("churn", "nunique"), churned_records=("churn", "sum"))
        .reset_index())
    customer_check["churn_label_consistent"] = customer_check["distinct_churn_labels"] == 1
    customer_check.to_csv(OUTPUT_DIR / "customer_id_diagnostics.csv", index=False)

    # 10. Correlations are descriptive only; repeated records may be dependent.
    corr = work[["tenure_months", "monthly_charge", "tickets", "churn"]].corr(numeric_only=True)
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    # 11. Charts
    plt.figure(figsize=(9, 5))
    sns.histplot(data=work, x="tenure_months", bins=15, kde=True, fill=False, color="steelblue")
    plt.title("Distribution of Customer Tenure")
    plt.xlabel("Tenure (months)"); plt.ylabel("Record count")
    plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "01_tenure_distribution.png", dpi=180); plt.close()

    plt.figure(figsize=(9, 5))
    sns.barplot(data=tenure, x="tenure_group", y="churn_rate_pct", color="steelblue")
    plt.title("Churn Rate by Tenure Group"); plt.xlabel("Tenure group"); plt.ylabel("Churn rate (%)")
    plt.xticks(rotation=15); plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "02_churn_by_tenure.png", dpi=180); plt.close()

    plt.figure(figsize=(9, 5))
    sns.barplot(data=tickets, x="tickets", y="churn_rate_pct", color="steelblue")
    plt.title("Churn Rate by Support Ticket Count"); plt.xlabel("Number of support tickets"); plt.ylabel("Churn rate (%)")
    plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "03_churn_by_tickets.png", dpi=180); plt.close()

    plt.figure(figsize=(9, 5))
    sns.barplot(data=contract, x="contract", y="churn_rate_pct", color="steelblue")
    plt.title("Churn Rate by Contract Type"); plt.xlabel("Contract type"); plt.ylabel("Churn rate (%)")
    plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "04_churn_by_contract.png", dpi=180); plt.close()

    heat = combined.pivot(index="tenure_group", columns="ticket_group", values="churn_rate_pct")
    plt.figure(figsize=(10, 6))
    sns.heatmap(heat, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=.5)
    plt.title("Churn Rate by Tenure and Ticket Segments"); plt.xlabel("Ticket segment"); plt.ylabel("Tenure segment")
    plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "05_tenure_ticket_heatmap.png", dpi=180); plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=work, x="churn", y="monthly_charge", color="steelblue")
    plt.title("Monthly Charges by Churn Status"); plt.xlabel("Churn (0 = no, 1 = yes)"); plt.ylabel("Monthly charge (unit unspecified)")
    plt.tight_layout(); plt.savefig(EVIDENCE_DIR / "06_monthly_charge_by_churn.png", dpi=180); plt.close()

    # 12. Independent arithmetic checks; assertions stop execution if an invariant fails.
    assert len(work) == total
    assert int(tenure["total_records"].sum()) == total
    assert int(tickets["total_records"].sum()) == total
    assert int(contract["total_records"].sum()) == total
    assert int(combined["total_records"].sum()) == total
    assert int(tenure["churned_records"].sum()) == churned
    assert int(tickets["churned_records"].sum()) == churned
    assert int(contract["churned_records"].sum()) == churned
    assert int(combined["churned_records"].sum()) == churned

    # 13. Fill the supplied validation-template column structure, extending with calculation tests.
    template = pd.DataFrame([
        {"test_id":"T01", "test_case":"Normal input", "expected":"Accept", "observed":"Accepted" if not errors else "Rejected", "pass_fail":"PASS" if not errors else "FAIL", "evidence":"Input validation output"},
        {"test_id":"T02", "test_case":"Missing or empty input", "expected":"Reject", "observed":"Rejected" if len(validate_dataset(work.iloc[0:0])) else "Accepted", "pass_fail":"PASS" if len(validate_dataset(work.iloc[0:0])) else "FAIL", "evidence":"Empty input test"},
        {"test_id":"T03", "test_case":"Constraint violation: negative tenure", "expected":"Reject", "observed":"Rejected" if validate_dataset(negative) else "Accepted", "pass_fail":"PASS" if validate_dataset(negative) else "FAIL", "evidence":"Negative tenure test"},
        {"test_id":"T04", "test_case":"Invalid churn label", "expected":"Reject", "observed":"Rejected" if validate_dataset(invalid_churn) else "Accepted", "pass_fail":"PASS" if validate_dataset(invalid_churn) else "FAIL", "evidence":"Invalid churn test"},
        {"test_id":"V01", "test_case":"Tenure group totals reconcile to input", "expected":str(total), "observed":str(int(tenure.total_records.sum())), "pass_fail":"PASS" if int(tenure.total_records.sum())==total else "FAIL", "evidence":"churn_by_tenure.csv"},
        {"test_id":"V02", "test_case":"Ticket group totals reconcile to input", "expected":str(total), "observed":str(int(tickets.total_records.sum())), "pass_fail":"PASS" if int(tickets.total_records.sum())==total else "FAIL", "evidence":"churn_by_ticket_count.csv"},
        {"test_id":"V03", "test_case":"Combined group totals reconcile to input", "expected":str(total), "observed":str(int(combined.total_records.sum())), "pass_fail":"PASS" if int(combined.total_records.sum())==total else "FAIL", "evidence":"churn_by_tenure_and_tickets.csv"},
    ])
    template.to_csv(OUTPUT_DIR / "validation-template-completed.csv", index=False)

    # 14. Machine-generated facts for review; no causal claims.
    highest_tenure = tenure.loc[tenure["churn_rate_pct"].idxmax()]
    highest_ticket = tickets.loc[tickets["churn_rate_pct"].idxmax()]
    insight = f"""# Automated descriptive summary\n\n- Records analyzed: {total}\n- Unique customer IDs: {work['customer_id'].nunique()}\n- Overall record-level churn rate: {work['churn'].mean()*100:.2f}%\n- Tenure group with highest observed churn rate: {highest_tenure['tenure_group']} ({highest_tenure['churn_rate_pct']:.2f}%, n={int(highest_tenure['total_records'])})\n- Exact ticket count with highest observed churn rate: {highest_ticket['tickets']} ({highest_ticket['churn_rate_pct']:.2f}%, n={int(highest_ticket['total_records'])})\n\nThese are record-level descriptive associations in a simulated dataset. They do not establish causation or unique-customer churn probabilities. Review denominators and customer ID diagnostics before interpreting.\n"""
    (OUTPUT_DIR / "automated_descriptive_summary.md").write_text(insight, encoding="utf-8")

    print("\nAnalysis completed.")
    print("Overall churn summary:")
    print(overall.to_string(index=False))
    print("\nChurn by tenure:")
    print(tenure.to_string(index=False))
    print("\nChurn by exact ticket count:")
    print(tickets.to_string(index=False))
    print("\nValidation cases:")
    print(template.to_string(index=False))
    print(f"\nOutputs: {OUTPUT_DIR}")
    print(f"Charts: {EVIDENCE_DIR}")

if __name__ == "__main__":
    main()
