# Credit Card Fraud Detection Using Machine Learning

## 1. Introduction
Credit card fraud is a major challenge in financial transactions. This project uses machine learning to identify potentially fraudulent transactions and distinguish them from legitimate transactions.

## 2. Project Objective
The objective is to develop a machine learning model that detects fraudulent credit card transactions and provides predictions through an interactive web dashboard.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## 4. Machine Learning Model
A Random Forest Classifier was trained to classify transactions into two categories:

- **0 – Legitimate transaction**
- **1 – Fraudulent transaction**

The model was evaluated using a separate test dataset. Since fraudulent transactions are rare, precision, recall, F1-score and Precision-Recall AUC were considered alongside accuracy.

## 5. Model Evaluation Results

Test dataset: 56,962 transactions, including 98 fraudulent transactions.

| Metric | Fraud class |
|---|---:|
| Precision | 0.91 |
| Recall | 0.83 |
| F1-score | 0.87 |
| PR-AUC | 0.8431 |

### Confusion Matrix
**Note:** The evaluation metrics and confusion matrix above are calculated on the held-out test dataset. The Streamlit dashboard can also display predictions for an uploaded CSV file. Dashboard results depend on the uploaded data and should not be interpreted as independent test-set performance.

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,856 | 8 |
| Actual Fraud | 17 | 81 |

The model correctly identified 81 of the 98 fraudulent transactions in the test set.

## 6. Project Features
- Credit card transaction data processing
- Random Forest model training
- Fraud probability prediction
- Confusion matrix visualization
- Precision-Recall curve
- Interactive Streamlit dashboard
- CSV upload and prediction results
- Downloadable prediction results

## 7. How to Run the Project

Install the required libraries:

```bash
pip install -r requirements.txt
```
**Dataset Setup**

Download the Credit Card Fraud Detection dataset and place the file `creditcard.csv` in the project folder. The dataset is not included in this repository. Ensure the CSV contains the required columns: `Time`, `V1`–`V28`, and `Amount`.
Run the machine learning script:

```bash
python fraud_detection.py
```

Start the dashboard:

```bash
streamlit run app.py
```

Upload a CSV file containing the required model features: Time, V1–V28 and Amount.

## 8. Project Files

- `fraud_detection.py` – Model training and evaluation
- `app.py` – Streamlit dashboard
- `fraud_model.pkl` – Saved Random Forest model
- `confusion_matrix.png` – Confusion matrix visualization
- `precision_recall_curve.png` – Precision-Recall curve
-  `requirements.txt` – Required Python libraries.
- `Credit_Card_Fraud_Detection_Report.pdf` – Final internship project report.

## 9. Conclusion
This project demonstrates how machine learning can help identify fraudulent credit card transactions. The Random Forest model achieved a test PR-AUC of 0.8431 and a fraud-class F1-score of 0.87. The Streamlit dashboard provides an interactive interface for uploading transaction data and viewing predictions.

**Note:** This is an educational machine learning project and is not intended for production financial fraud decisions.
# Credit-Card-Fraud-Detection
Credit Card Fraud Detection using Machine Learning and Random Forest.
