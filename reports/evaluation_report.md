# Model Evaluation Report

Train: 5634 | Test: 1409

```
              Model  CV ROC-AUC  Threshold  Accuracy  Precision  Recall    F1  Test ROC-AUC
Logistic Regression       0.845       0.30     0.758      0.530   0.767 0.627         0.841
            XGBoost       0.849       0.29     0.757      0.528   0.783 0.631         0.847
      Random Forest       0.846       0.31     0.767      0.544   0.759 0.634         0.843
```

**Selected model:** XGBoost (highest CV ROC-AUC), threshold 0.29

```
              precision    recall  f1-score   support

        Stay       0.91      0.75      0.82      1035
       Churn       0.53      0.78      0.63       374

    accuracy                           0.76      1409
   macro avg       0.72      0.77      0.72      1409
weighted avg       0.81      0.76      0.77      1409
```

## Top factors
```
Contract           0.0744
tenure             0.0379
OnlineSecurity     0.0085
TotalCharges       0.0083
InternetService    0.0078
MonthlyCharges     0.0062
TechSupport        0.0044
PaymentMethod      0.0032
```
