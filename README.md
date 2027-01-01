# Credit Card Default Risk Prediction

## Project Overview

This project aims to predict whether a credit card customer will default on their next month's payment using historical repayment behaviour, billing information and customer demographics.

This project includes exploratory data analysis, machine learning model development, customer segmentation and an interactive Streamlit application.

## Business Problem

Credit card issuers need to identify customers who may miss their upcoming payments. Early identification can support timely payment reminders, customer monitoring and credit risk management.

## Dataset

- Source : **UCI Machine Learning Repository**
- Dataset : **Default Credit Card Clients**
- Country : **Taiwan**
- Observation Period - **April-September 2005**
- Total Customers - **30000**
- Original Input Featues - **23**
- Target Variable - **Default payment next month**
- Historical Default Rate - **22.12%**

## Project Workflow

-  Data exploration and quality assessment
-  Data cleaning and validation
-  Exploratoory Data Analysis
-  Feature Engineering
-  Data Preprocessing
-  Machine learning model training
-  Hyperparameter tuning
-  Decision threshold optimization
-  Final model evaluation
-  Streamlit application development

## Feature Engineering

Five additional features were created to capture customer repayment and financial behaviour:

- Number of months with recorded repayment delays
- Maximum recorded repayment delay
- Bill-to-credit-limit ratio
- Average historical bill amount
- Average historical payment amount

## Machine Learning Models

The following algorithms were implemented and compared using stratified five-fold cross-validation:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Gradient Boosting

## Final Model Performance

Selected Model: **Gradient Boosting**

Decision Threshold: **0.18**

The model and threshold were selected to prioritize recall while maintaining a minimum precision of 40% during cross-validation-based threshold selection.

Final evaluation was performed on 6000 unseen customer records

| Metric    | Test Performance |
|-----------|-----------------:|
| Accuracy  | 70.92%           |
| Precision | 40.78%           |
| Recall    | 69.63%           |
| F1-Score  | 51.43%           |
| ROC-AUC   | 0.7827           |

## Key Insights

- Customers with more frequent repayment delays exhibit higher historical default rates.
- Recent repayment behaviour is strongly associated with next-month default.
- Non-defaulters generally have higher credit limits.
- Non-defaulters consistently recorded higher median monthly payments.
- Decision threshold optimization improves recall at the expense of precision and accuracy.

## Streamlit Application

The application contains four interactive pages:

**Overview:** Business problem, project objectives and dataset summary.

**Risk Checker:** Individual customer default risk estimation.

**Portfolio Dashboard:** Historical portfolio analysis and customer segmentation.

**Model Performance:** Final evaluation metrics, confusion matrix and model limitations.

## Techmologies Used

- Python 3.14
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Git and GitHub

## How to run the application

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit application:
```

## Limitations

- The dataset represents historical Taiwanese customer data from 2005.
- Increased recall results in additional false positives.
- Model risk scores are not calibrated probabilities.
- Fairness across demographic groups has not been evaluated.
- Customer segmentation considers repayment delay frequency rather than severity.

This project is an educational prototype and is not intended for actual lending or credit decisions.

