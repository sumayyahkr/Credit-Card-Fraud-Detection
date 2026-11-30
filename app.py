
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("fraud_model.pkl")

# Dashboard settings
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write(
    "Upload transaction data to identify potentially "
    "fraudulent credit card transactions."
)

st.info(
    "Upload a CSV containing the 30 model features: "
    "Time, V1–V28 and Amount."
)

# Expected input columns
expected_columns = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    transactions = pd.read_csv(uploaded_file)

    missing_columns = [
        col for col in expected_columns
        if col not in transactions.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )

    elif transactions[expected_columns].isnull().any().any():
        st.error("The uploaded data contains missing values.")

    else:
        # Keep the exact training feature order
        X = transactions[expected_columns]

        # Predict fraud probabilities
        probabilities = model.predict_proba(X)[:, 1]

        # Use the selected threshold
        predictions = (probabilities >= 0.5).astype(int)

        # Compare predictions with actual labels if available
        if "Class" in transactions.columns:

            actual = transactions["Class"].astype(int)

            from sklearn.metrics import confusion_matrix

            st.subheader("Actual vs Predicted Evaluation")

            cm = confusion_matrix(actual, predictions)

            st.write("Confusion Matrix:")
            st.write(pd.DataFrame(
                cm,
                index=["Actual Legitimate", "Actual Fraud"],
                columns=["Predicted Legitimate", "Predicted Fraud"]
            ))

            correct = (actual == predictions).sum()

            st.metric(
                "Correctly Classified Transactions",
                f"{correct:,} / {len(actual):,}"
            )


            # Display results
            results = transactions.copy()

            results["Fraud Probability (%)"] = (
                    probabilities * 100
                ).round(2)

            results["Prediction"] = [
                    "Fraud" if value == 1 else "Legitimate"
                    for value in predictions
                ]

            st.subheader("Prediction Summary")

            fraud_count = int(predictions.sum())
            legitimate_count = len(predictions) - fraud_count

            col1, col2, col3 = st.columns(3)

            col1.metric(
                    "Total Transactions",
                    len(predictions)
                )

            col2.metric(
                    "Potential Fraud",
                    fraud_count
                )

            col3.metric(
                    "Legitimate",
                    legitimate_count
                )

            st.subheader("Transaction Results")
            st.dataframe(results, use_container_width=True)

                # Download results
            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                    "Download Prediction Results",
                    data=csv,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
