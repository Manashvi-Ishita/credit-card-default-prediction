# importing libraries
import streamlit as st
import pandas as pd
import joblib

# configure the application page
st.set_page_config(page_title="Credit Card Default Risk Checker", layout="wide")

# display the application title and description
st.markdown("# Credit Card Default Risk Checker")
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

# risk_checker page
def risk_checker():
    st.header("Customer Default Risk Checker")
    st.write("Enter customer details to estimate next month's default risk.")

    # collect customer profile information
    st.markdown("### :gray[Customer Profile]")

    col1, col2, col3 = st.columns(3)

    age = col1.number_input("Age", min_value=21, max_value=79, value=30, key="age")

    sex = col2.selectbox("Gender", ["Male", "Female"], key="sex")

    education = col3.selectbox("Education", ["Graduate School", "University", "High School", "Others", "Unknown"] , key="education")

    col4, col5 = st.columns(2)

    marriage = col4.selectbox( "Marital Status", ["Married", "Single", "Others", "Unknown"], key="marriage")

    limit_bal = col5.number_input(
        "Credit Limit (NTD)",
        min_value=10000,
        max_value=1000000,
        value=100000,
        step=10000,
        key="limit_bal"
    )

    # collect repayment status for the last six months
    st.markdown("### :gray[Historical Repayment Status]")

    status_options = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    pay_0 = col1.selectbox("September", status_options, index=2, key="pay_0")
    pay_2 = col2.selectbox("August", status_options, index=2, key="pay_2")
    pay_3 = col3.selectbox("July", status_options, index=2, key="pay_3")
    pay_4 = col4.selectbox("June", status_options, index=2, key="pay_4")
    pay_5 = col5.selectbox("May", status_options, index=2, key="pay_5")
    pay_6 = col6.selectbox("April", status_options, index=2, key="pay_6")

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

    # create prediction and reset buttons
    col1, col2 = st.columns(2)

    check_risk = col1.button("Check Default Risk", type="secondary")
    col2.button("Reset Inputs", on_click=reset_inputs, type="secondary")

    if check_risk:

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
            st.warning("Suggested action: Prioritize payment reminders.")
        else:
            st.success("Lower Default Risk")
            st.info("Suggested action: Continue routine monitoring.")

# restore all customers inputs to their deafult values
def reset_inputs():
    st.session_state["age"] = 30
    st.session_state["sex"] = "Male"
    st.session_state["education"] = "Graduate"
    st.session_state["marriage"] = "Married"
    st.session_state["limit_bal"] = 100000

     # reset repayment status
    status_keys = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]

    for key in status_keys:
        st.session_state[key] = 0

    # reset monthly bill and payment amounts
    for i in range(1, 7):
        st.session_state[f"bill{i}"] = 0
        st.session_state[f"payment{i}"] = 0


# protfolio page
def portfolio_dashboard():
    st.header("Portfolio Dashboard")
    st.write("Analyze historical customer repayment behaviour and default patterns.")

    st.markdown("### :gray[Portfolio Summary]")

    # calculate portfolio-level metrics
    total_customers = len(df)
    defaulters = df["default_payment_next_month"].sum()
    non_defaulters = total_customers - defaulters
    default_rate = (defaulters / total_customers) * 100

    # display portfolio KPIs
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}", border=True)
    col2.metric("Non-Defaulters", f"{non_defaulters:,}", border=True)
    col3.metric("Defaulters", f"{defaulters:,}", border=True)
    col4.metric("Default Rate", f"{default_rate:.2f}%", border=True)

    st.markdown("### :gray[Customer Segmentation]")

    st.caption(
    "Customers are segmented by repayment delay frequency "
    "across six observed months: No Delay (0), Occasional (1–2), "
    "Frequent (3–4), and Persistent (5–6). "
    "Delay severity is not considered in this segmentation."
)

    # generate repayment behaviour features
    portfolio = create_features(df)

    # segment customers based on the number of delayed months
    portfolio["segment"] = pd.cut(
        portfolio["delayed_months"],
        bins=[-1, 0, 2, 4, 6],
        labels=["No Delay", "Occasional Delay",
                "Frequent Delay", "Persistent Delay"]
    )

    # calculate the number of customers in each segment
    segment_summary = portfolio.groupby("segment", observed=True).agg(
        Customers=("default_payment_next_month", "count"),
        Defaulters=("default_payment_next_month", "sum")
    )

    # calculate the historical default rate
    segment_summary["Default Rate (%)"] = (
        segment_summary["Defaulters"] / segment_summary["Customers"] * 100
    ).round(2)

    st.dataframe(segment_summary)

     # visualize the both charts side by side
    col1, col2 = st.columns(2)

    # first graph 
    with col1:
        st.markdown("### :gray[Default Rate by Customer Segment]")

        st.bar_chart(
            segment_summary,
            y="Default Rate (%)",
            x_label="Customer Segment",
            y_label="Default Rate (%)",
            color="blue"
        )
    # second graph
    with col2:
        st.markdown("### :gray[Customer Distribution by Segment]")

        st.bar_chart(
            segment_summary,
            y="Customers",
            x_label="Customer Segment",
            y_label="Number of Customers",
            color="blue"
        )

        # Historical payment trends
        st.markdown("### :gray[Historical Payment Trends]")

        # Map payment columns in chronological order
        payment_mapping = {
        "pay_amt6": "April",
        "pay_amt5": "May",
        "pay_amt4": "June",
        "pay_amt3": "July",
        "pay_amt2": "August",
        "pay_amt1": "September"
    }

    # calculate median payments for both customer groups
    payment_trends = {}

    for column, month in payment_mapping.items():
        payment_trends[month] = (
            df.groupby("default_payment_next_month")[column].median()
        )

    # convert months into rows and rename customer groups
    payment_trends_df = pd.DataFrame(payment_trends).T

    payment_trends_df.columns = ["Non-Defaulters", "Defaulters"]

    # display historical median payment trends
    st.line_chart(
        payment_trends_df,
        x_label="Month",
        y_label="Median Payment Amount (NTD)",
        color=["blue", "red"]
    )

    st.caption(
        "Non-defaulters consistently recorded higher median "
        "payment amounts than defaulters across all six months."
    )

# model performance page
def model_performance():
    st.header("Model Performance")

    st.write(
        "Evaluate the selected machine learning model "
        "on unseen test data."
    )

    st.markdown("### :gray[Selected Model]")

    # display final model configuration
    col1, col2, col3 = st.columns(3)

    col1.metric("Model", "Gradient Boosting", border=True)

    col2.metric(
        "Decision Threshold",
        f"{threshold * 100:.0f}%",
        border=True
    )

    col3.metric("Test Samples", "6,000", border=True)

    st.caption(
        "The model and decision threshold were selected "
        "using training-data cross-validation before final test evaluation."
    )

    st.markdown("### :gray[Final Test Performance]")

    # display evaluation metrics from the final test set
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", "70.92%", border=True)
    col2.metric("Precision", "40.78%", border=True)
    col3.metric("Recall", "69.63%", border=True)
    col4.metric("F1-Score", "51.43%", border=True)
    col5.metric("ROC-AUC", "0.7827", border=True)

    st.caption(
        "Evaluation performed on 6,000 unseen customer records "
        "using the selected decision threshold of 0.18."
    )

    st.markdown("### :gray[Confusion Matrix]")

    # display confusion matrix from the final test evaluation
    confusion_data = pd.DataFrame(
        [[3331, 1342],
         [403, 924]],
        index=["Actual Non-Defaulter", "Actual Defaulter"],
        columns=["Predicted Non-Defaulter", "Predicted Defaulter"]
    )

    st.dataframe(confusion_data)

    st.caption(
        "The model successfully identified 924 out of "
        "1,327 actual defaulters."
    )

    st.markdown("### :gray[Model Selection Justification]")

    st.markdown("""
    - Five machine learning algorithms were trained and compared.
    - Gradient Boosting achieved the highest cross-validation ROC-AUC.
    - A decision threshold of 0.18 was selected to prioritize recall
      while maintaining a minimum precision of 40% during selection.
    - Higher recall helps identify more potential defaulters
      for timely payment reminders.
    """)

    st.markdown("### :gray[Model Limitations]")

    st.markdown("""
    - The model is trained on historical Taiwanese customer data from 2005.
    - Higher recall comes at the cost of increased false positives.
    - Predicted risk scores are not calibrated probabilities.
    - Model fairness across demographic groups has not been evaluated.
    """)

# create clickable sidebar navigation
pages = [
    st.Page(overview, title="Overview"),
    st.Page(risk_checker, title="Risk Checker"),
    st.Page(portfolio_dashboard, title="Portfolio Dashboard"),
    st.Page(model_performance, title="Model Performance")
]
 
# run the selected page
navigation = st.navigation(pages)
navigation.run()