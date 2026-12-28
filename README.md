# Intelligent Customer Churn Prediction System

## Objective
Predict which telecom customers are likely to leave, show the reasons, and suggest retention actions.

## Dataset
IBM Telco Customer Churn (sample data): 7,043 customers, 21 columns, target `Churn` (about 26.5% Yes).
Source: github.com/IBM/telco-customer-churn-on-icp4d

## Run
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python train.py                (trains and saves model, charts, report)
    streamlit run app.py
Notebook: `jupyter notebook Churn_Prediction.ipynb`

## Workflow
1. Cleaning: blank TotalCharges (new customers) set to 0, customerID dropped.
2. EDA: churn by contract, tenure, charges, services.
3. Stratified 80/20 train-test split.
4. Feature selection: mutual information on training data only (cut-off 0.005).
5. Preprocessing in a Pipeline: scaling and one-hot encoding (prevents data leakage).
6. Models: Logistic Regression, Random Forest, XGBoost (gradient boosting).
7. Model selected by 5-fold cross-validation ROC-AUC. Decision threshold tuned for F1 on training folds.
8. Evaluation on the test set: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix.
9. Explanation: permutation importance (overall); change from a typical customer (per prediction).

## Results
See `reports/evaluation_report.md`.

## Limitations
- One static sample dataset, so results may not carry over to another company.
- Factors show association, not proof of cause.
- Per-customer effects are approximate and do not add up to the total probability.
- Retention actions are rule-based and have not been tested on real customers.

## Files
train.py, app.py, make_notebook.py, Churn_Prediction.ipynb, data/, model/, reports/
