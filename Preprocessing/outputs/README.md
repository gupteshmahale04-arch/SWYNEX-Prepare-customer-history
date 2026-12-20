
# Customer History Preparation

## Task 01

### Project Overview

This project prepares a synthetic customer dataset
for a simulated customer churn project.

The main objective is to inspect missing values,
clean customer history data, encode contract types
without data leakage, and prepare a train-test split.

### Tools and Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### Dataset Information

- Total records: 160
- Total columns: 6
- Unique customer IDs: 8
- Missing values: 0
- Exact duplicate rows: 0

### Dataset Columns

1. customer_id
2. tenure_months
3. monthly_charge
4. tickets
5. contract
6. churn

### Project Workflow

1. Dataset understanding and EDA
2. Data quality assessment
3. Missing value inspection
4. Duplicate record inspection
5. Contract category inspection
6. One-Hot Encoding
7. Group-based train-test splitting
8. Leakage-safe preprocessing
9. Validation testing
10. Final documentation

### Data Leakage Prevention

OneHotEncoder is fitted only on training data.
The fitted encoder is then used to transform
testing data without fitting on test records.

GroupShuffleSplit is used to prevent the same
customer ID from appearing in both splits.

### Validation Test Cases

- T01: Normal input
- T02: Missing or empty input
- T03: Constraint violation

### Limitations

Only eight unique customer IDs are available.
Repeated IDs cannot be conclusively classified
without timestamps or transaction identifiers.

The monthly_charge currency is not specified
in the supplied data dictionary.

### ipynb
 - Task_01_Prepare_Customer_History.ipynb

### Outputs

- cleaned_customer_history.csv
- customer_train_encoded.csv
- customer_test_encoded.csv
- encoded_feature_names.csv
- validation-results.csv

### Conclusion

The project demonstrates customer data
preparation, categorical encoding, leakage-aware
splitting, validation and documentation.

