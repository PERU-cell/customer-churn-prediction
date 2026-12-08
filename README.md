# Customer Churn Prediction

Predict which telecom customers are likely to leave.

**Data:** IBM Telco Customer Churn sample data (downloaded when the script runs).

## Run
```
pip install -r requirements.txt
python train.py
```

## Results
```
Cross-validation ROC-AUC: {'Logistic Regression': 0.845, 'Random Forest': 0.847}
Best model: Random Forest
Test ROC-AUC: 0.84
              precision    recall  f1-score   support

           0       0.90      0.76      0.82      1035
           1       0.54      0.77      0.63       374

    accuracy                           0.76      1409
   macro avg       0.72      0.77      0.73      1409
weighted avg       0.80      0.76      0.77      1409

```

## What I changed
_Add your own experiment here and how it affected the results._
