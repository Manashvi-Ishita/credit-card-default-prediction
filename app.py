# importing libraries
import streamlit as st
import pandas as pd
import joblib

# configure the application page
st.set_page_config(page_title="Credit Card Default Risk Checker", page_icon= "💳", layout="wide")

# display the application title and description
st.markdown("# 💳 :blue[Credit Card Default Risk Checker]")
st.write("#### Predict customer default risk and analyze repayment behaviour")

# load the saved model and classification threshold
model_artifact = joblib.load("credit_default_model.joblib")
model = model_artifact["model"]
threshold = model_artifact["threshold"]

# load the cleaned dataset for portfolio analysis
df = pd.read_csv("credit_data_cleaned.csv")

# generate the same features used during model training
def create_features(data):
    data = data.copy()

    status_columns = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

    bill_columns = ["bill_amt1", "bill_amt2", "bill_amt3",
                    "bill_amt4", "bill_amt5", "bill_amt6"]

    payment_columns = ["pay_amt1", "pay_amt2", "pay_amt3",
                       "pay_amt4", "pay_amt5", "pay_amt6"]

    # calculate repayment behaviour features
    data["delayed_months"] = (data[status_columns] > 0).sum(axis=1)
    data["max_delay"] = data[status_columns].max(axis=1).clip(lower=0)

    # calculate billing and payment features
    data["bill_to_limit_ratio"] = (data["bill_amt1"] / data["limit_bal"]) * 100
    data["avg_bill_amount"] = data[bill_columns].mean(axis=1)
    data["avg_payment_amount"] = data[payment_columns].mean(axis=1)

    return data

# overview page
def overview():
    st.markdown("## Project Overview")

    # explain the business problem
    st.markdown("### :gray[Business Problem]")
    st.markdown(
        "Credit card issuers need to identify customers who may "
        "default on their next month's payment to plan timely "
        "reminders and manage credit risk effectively."
    )

    # describe the project objectives
    st.markdown("### :gray[Project Objectives]")
    st.markdown("""
    - Predict customer default risk using machine learning.
    - Identify patterns in historical repayment behaviour.
    - Segment customers based on payment behaviour.
    - Provide an interactive risk checker and portfolio dashboard.
    """)

    # display dataset statistics
    st.markdown("### :gray[Dataset Overview]")

    col1, col2, col3, col4 = st.columns(4)

    # display dataset statistics in bordered KPI cards
    col1.metric("Total Customers", f"{len(df):,}", border=True)
    col2.metric("Input Features", 23, border=True)
    col3.metric("Actual Defaulters", f"{df['default_payment_next_month'].sum():,}", border=True)
    col4.metric("Default Rate", f"{df['default_payment_next_month'].mean() * 100:.2f}%", border=True)
    
    # Provide dataset information
    st.write("**Dataset:** Default of Credit Card Clients")
    st.write("**Source:** UCI Machine Learning Repository")
    st.write("**Country:** Taiwan")
    st.write("**Study Period:** April–September 2005")
    st.write("**Currency:** New Taiwan Dollar (NTD)")

    st.caption("This application is an educational prototype")

# risk_checker page
def risk_checker():
    st.header("Customer Default Risk Checker")
    st.write("Enter customer details to estimate next month's default risk.")

    # collect customer profile information
    st.markdown("### :gray[Customer Profile]")

    col1, col2, col3 = st.columns(3)

    age = col1.number_input("Age", min_value=21, max_value=79, value=30)

    sex = col2.selectbox("Gender", ["Male", "Female"])

    education = col3.selectbox(
        "Education",
        ["Graduate School", "University", "High School", "Others", "Unknown"]
    )

    col4, col5 = st.columns(2)

    marriage = col4.selectbox(
        "Marital Status",
        ["Married", "Single", "Others", "Unknown"]
    )

    limit_bal = col5.number_input(
        "Credit Limit (NTD)",
        min_value=10000,
        max_value=1000000,
        value=100000,
        step=10000
    )

    # collect repayment status for the last six months
    st.markdown("### :gray[Historical Repayment Status]")

    status_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    pay_0 = col1.selectbox("September", status_options, index=2)
    pay_2 = col2.selectbox("August", status_options, index=2)
    pay_3 = col3.selectbox("July", status_options, index=2)
    pay_4 = col4.selectbox("June", status_options, index=2)
    pay_5 = col5.selectbox("May", status_options, index=2)
    pay_6 = col6.selectbox("April", status_options, index=2)

    # explain repayment status codes
    st.caption(
        "-2: Likely inactive or settled balance | "
        "-1: Paid duly | "
        "0: Likely revolving credit | "
        "1–8: Months of payment delay"
    )

    st.caption(
        "Note: Interpretations of -2 and 0 are based on exploratory "
        "data analysis and are not officially confirmed."
    )

    # collect monthly bill amounts in NTD
    st.markdown("### :gray[Historical Bill Amounts (NTD)]")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    bill_amt1 = col1.number_input("September", value=0, step=1000, key="bill1")
    bill_amt2 = col2.number_input("August", value=0, step=1000, key="bill2")
    bill_amt3 = col3.number_input("July", value=0, step=1000, key="bill3")
    bill_amt4 = col4.number_input("June", value=0, step=1000, key="bill4")
    bill_amt5 = col5.number_input("May", value=0, step=1000, key="bill5")
    bill_amt6 = col6.number_input("April", value=0, step=1000, key="bill6")

    st.caption("Negative bill amounts may represent refunds, overpayments or credit adjustments.")

    # collect monthly payment amounts in NTD
    st.markdown("### :gray[Historical Payment Amounts (NTD)]")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    pay_amt1 = col1.number_input("September", min_value=0, value=0, step=1000, key="payment1")
    pay_amt2 = col2.number_input("August", min_value=0, value=0, step=1000, key="payment2")
    pay_amt3 = col3.number_input("July", min_value=0, value=0, step=1000, key="payment3")
    pay_amt4 = col4.number_input("June", min_value=0, value=0, step=1000, key="payment4")
    pay_amt5 = col5.number_input("May", min_value=0, value=0, step=1000, key="payment5")
    pay_amt6 = col6.number_input("April", min_value=0, value=0, step=1000, key="payment6")

    st.caption("Enter the actual amount paid by the customer in each month.")

    # map categorical labels to dataset codes
    sex_mapping = {"Male": 1, "Female": 2}

    education_mapping = {
        "Graduate School": 1,
        "University": 2,
        "High School": 3,
        "Others": 4,
        "Unknown": 0
    }

    marriage_mapping = {
        "Married": 1,
        "Single": 2,
        "Others": 3,
        "Unknown": 0
    }

    #  convert selected labels into numerical codes
    sex_code = sex_mapping[sex]
    education_code = education_mapping[education]
    marriage_code = marriage_mapping[marriage]

    # Combine all 23 customer inputs into a DataFrame
    customer_data = pd.DataFrame([{
        "limit_bal": limit_bal,
        "sex": sex_code,
        "education": education_code,
        "marriage": marriage_code,
        "age": age,
        "pay_0": pay_0,
        "pay_2": pay_2,
        "pay_3": pay_3,
        "pay_4": pay_4,
        "pay_5": pay_5,
        "pay_6": pay_6,
        "bill_amt1": bill_amt1,
        "bill_amt2": bill_amt2,
        "bill_amt3": bill_amt3,
        "bill_amt4": bill_amt4,
        "bill_amt5": bill_amt5,
        "bill_amt6": bill_amt6,
        "pay_amt1": pay_amt1,
        "pay_amt2": pay_amt2,
        "pay_amt3": pay_amt3,
        "pay_amt4": pay_amt4,
        "pay_amt5": pay_amt5,
        "pay_amt6": pay_amt6
    }])

    # generate the five additional features
    customer_data = create_features(customer_data)

    # predict default risk when the user clicks the button
    if st.button("Check Default Risk", type="primary"):

        probability = model.predict_proba(customer_data)[0, 1]

        # apply the selected classification threshold
        prediction = int(probability >= threshold)

        st.markdown("### :gray[Prediction Results]")

        col1, col2 = st.columns(2)

        col1.metric("Default Risk Score", f"{probability * 100:.2f}%", border=True)
        col2.metric("Decision Threshold", f"{threshold * 100:.0f}%", border=True)

        # Display prediction and suggested action
        if prediction == 1:
            st.error("Elevated Default Risk")
            st.warning("Suggested action: Prioritize payment reminders and follow-up.")
        else:
            st.success("Lower Default Risk")
            st.info("Suggested action: Continue routine monitoring.")

    # display discalaimer
    st.caption(
        "This application is an educational prototype."
    )

# protfolio page
def portfolio_dashboard():
    st.header("Portfolio Dashboard")

# model performance page
def model_performance():
    st.header("Model Performance")


# create clickable sidebar navigation
pages = [
    st.Page(overview, title="Overview", icon="🏠"),
    st.Page(risk_checker, title="Risk Checker", icon="🔍"),
    st.Page(portfolio_dashboard, title="Portfolio Dashboard", icon="📊"),
    st.Page(model_performance, title="Model Performance", icon="📈")
]
 
# run the selected page
navigation = st.navigation(pages)
navigation.run()