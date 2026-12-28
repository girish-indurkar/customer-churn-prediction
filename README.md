📡 Churn Radar — Intelligent Customer Churn Prediction

<h1 align="center">📡 Churn Radar</h1>

<h3 align="center">
Predict Customer Churn. Understand Customer Behavior. Improve Retention.
</h3>

<p align="center">
An end-to-end Machine Learning project that identifies customers at risk of leaving a telecom service, explains churn patterns, and recommends data-driven retention strategies.
</p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
<img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" />
</p>

<p align="center">
<a href="https://github.com/girish-indurkar/customer-churn-prediction">Repository</a> •
<a href="#-features">Features</a> •
<a href="#-installation--setup">Installation</a> •
<a href="#-project-workflow">Workflow</a>
</p>

📌 Overview

Customer churn is one of the most important challenges faced by subscription-based businesses, particularly in the telecommunications industry.

Churn Radar is an intelligent customer churn prediction system built using Machine Learning. It analyzes customer information, identifies patterns associated with customer attrition, predicts the likelihood of churn, and provides actionable retention recommendations.

The project combines data analysis, predictive modeling, model interpretability, and an interactive Streamlit dashboard into one complete solution.

🎯 Project Objectives
Predict whether a customer is likely to leave a telecom service.
Identify the major factors influencing customer churn.
Compare multiple Machine Learning classification algorithms.
Understand individual customer churn predictions.
Recommend potential customer retention strategies.
Present insights through an interactive dashboard.
✨ Features
Feature	Description
📊 Interactive Dashboard	Explore customer statistics, churn rates, and trends.
🔮 Customer Prediction	Predict individual customer churn probability.
📁 Bulk Prediction	Upload customer CSV files and generate predictions in bulk.
🧠 Model Comparison	Compare Logistic Regression, Random Forest, and XGBoost.
🔍 Feature Importance	Understand the variables influencing churn predictions.
💡 Retention Recommendations	Generate rule-based suggestions for customers at risk.
📈 Performance Analytics	Visualize accuracy, precision, recall, F1-score, and ROC-AUC.
🎚️ Threshold Analysis	Explore how different prediction thresholds affect model performance.
🛠️ Tech Stack
Programming Language
Python
Machine Learning & Data Science
Scikit-learn
XGBoost
NumPy
Pandas
Data Visualization
Matplotlib
Seaborn
Plotly
Application Development
Streamlit
Model Persistence
Joblib
Development Environment
Jupyter Notebook
Google Colab
VS Code
📂 Dataset

This project uses the IBM Telco Customer Churn Dataset.

The dataset contains customer information, subscription details, service usage, billing information, and churn status.

Dataset characteristics:

Attribute	Details
Total Customers	7,043
Total Features	21
Target Variable	Churn
Problem Type	Binary Classification
Churn Classes	Yes / No
Important Features
gender
SeniorCitizen
Partner
Dependents
tenure
PhoneService
InternetService
OnlineSecurity
TechSupport
Contract
PaymentMethod
MonthlyCharges
TotalCharges

Dataset Source: IBM Telco Customer Churn Dataset

🔄 Project Workflow

The complete Machine Learning pipeline follows these steps:

mermaid
flowchart TD
    A["📂 Dataset Collection"] --> B["🧹 Data Cleaning"]
    B --> C["📊 Exploratory Data Analysis"]
    C --> D["🎯 Feature Selection"]
    D --> E["✂️ Train-Test Split"]
    E --> F["⚙️ Data Preprocessing"]
    F --> G["🤖 Model Training"]
    G --> H["📈 Model Evaluation"]
    H --> I["🏆 Best Model Selection"]
    I --> J["🔍 Model Interpretability"]
    J --> K["💾 Save Trained Model"]
    K --> L["📡 Streamlit Dashboard"]
    L --> M["🔮 Customer Predictions"]
    M --> N["💡 Retention Recommendations"]

1. Data Cleaning
Handle missing values in TotalCharges.
Convert numerical columns into appropriate data types.
Remove irrelevant customer identifiers.
Prepare categorical and numerical features.
2. Exploratory Data Analysis (EDA)

Analyze customer behavior using visualizations:

Churn distribution.
Customer tenure analysis.
Monthly and total charges.
Churn rates across contract types.
Internet service and payment methods.
Correlation analysis.
3. Feature Selection

Use Mutual Information to identify relevant features associated with customer churn.

Feature selection is performed using training data to avoid information leakage.

4. Data Preprocessing
Standard Scaling for numerical features.
One-Hot Encoding for categorical features.
Median imputation for numerical values.
Scikit-learn Pipeline for consistent preprocessing and modeling.
5. Model Training

Three classification algorithms are trained and compared:

Algorithm	Purpose
Logistic Regression	Baseline classification model
Random Forest	Ensemble learning and nonlinear relationships
XGBoost	Gradient boosting-based classification
6. Model Evaluation

Models are evaluated using:

Accuracy
Precision
Recall
F1-Score
ROC-AUC
Confusion Matrix

Five-fold Stratified Cross-Validation is used for model comparison.

The classification threshold is tuned using training-fold predictions to improve F1-score.

7. Model Interpretability

Permutation Importance identifies the most influential features across the model.

For individual predictions, the application compares the customer's prediction against a typical customer profile to illustrate changes in predicted churn probability.

8. Retention Recommendations

The system provides rule-based suggestions such as:

Encouraging long-term subscription plans.
Improving onboarding for new customers.
Offering technical support.
Reviewing expensive subscription plans.
Encouraging automatic payment methods.
📊 Model Evaluation

The project evaluates all three Machine Learning models using a consistent evaluation pipeline.

The best-performing model is selected using 5-fold Cross-Validation ROC-AUC.

Detailed evaluation results are automatically generated after training.

📁 Evaluation files:

reports/evaluation_report.md
reports/model_comparison.csv
reports/model_evaluation.png
reports/feature_importance.csv
reports/feature_importance.png
Model performance metrics are generated from the actual test dataset when train.py is executed. Refer to the evaluation report for measured results.
🖥️ Application — Churn Radar

The project includes an interactive Streamlit application with four major modules.

1. 📊 Dashboard

Explore:

Total customers.
Overall churn rate.
Average monthly charges.
Monthly revenue associated with churned customers.
Customer churn distribution.
Churn trends across different customer categories.
Important churn factors.
2. 🔮 Predict a Customer

Enter customer information to:

Calculate churn probability.
Identify high-, medium-, or low-risk customers.
Compare predictions from all three trained models.
Understand factors influencing the prediction.
Receive potential retention recommendations.
3. 📁 Bulk Prediction
Upload a CSV containing customer information.
Generate churn probabilities for multiple customers.
Identify customers exceeding the selected model's churn threshold.
Download the prediction results.
4. 📈 Model Comparison
Compare all three classification models.
Explore evaluation metrics.
Visualize ROC curves.
Analyze confusion matrices.
Experiment with different classification thresholds.
🚀 Installation & Setup

Follow these steps to run the project locally.

1. Clone the Repository
bash
git clone https://github.com/girish-indurkar/customer-churn-prediction.git

2. Navigate to the Project Directory
bash
cd customer-churn-prediction

3. Create a Virtual Environment
bash
python -m venv venv


Activate the environment:

Windows

bash
venv\Scripts\activate


Mac / Linux

bash
source venv/bin/activate

4. Install Dependencies
bash
pip install -r requirements.txt

5. Train the Machine Learning Models
bash
python train.py


This step automatically:

Downloads the dataset if required.
Cleans and preprocesses the data.
Performs exploratory data analysis.
Selects relevant features.
Trains and evaluates the three models.
Selects the best-performing model.
Generates evaluation reports and visualizations.
Saves the trained model.
6. Launch the Streamlit Application
bash
streamlit run app.py


Open the local URL displayed in your terminal to access Churn Radar.

📁 Project Structure
text
customer-churn-prediction/
│
├── data/
│   ├── telco_churn_raw.csv
│   └── telco_churn_processed.csv
│
├── model/
│   └── churn_model.joblib
│
├── reports/
│   ├── evaluation_report.md
│   ├── model_comparison.csv
│   ├── model_evaluation.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── eda_numeric.png
│   ├── eda_categories.png
│   └── correlation.png
│
├── Telco-Customer-Churn.csv
├── churn_prediction.ipynb
├── train.py
├── app.py
├── requirements.txt
└── README.md


Note: Some files inside data/, model/, and reports/ are generated when the training script runs.

⚠️ Limitations
The project uses a static telecom sample dataset.
Model performance may differ when applied to other businesses.
Identified churn factors represent statistical associations, not proven causes.
Individual feature effects are approximate comparisons against a typical customer profile.
Retention recommendations are rule-based and have not been validated through real-world experiments.
🔮 Future Improvements
Deploy the application on Streamlit Community Cloud.
Integrate real-time customer data.
Add advanced explainability using SHAP.
Implement automated model retraining.
Introduce customer segmentation.
Add personalized retention campaign optimization.
Monitor model performance and data drift.
Build an API for integrating churn predictions into external applications.
🎓 Learning Outcomes

Through this project, I explored and implemented:

End-to-end Machine Learning workflows.
Data preprocessing and feature engineering.
Exploratory Data Analysis.
Feature selection using Mutual Information.
Classification algorithms and ensemble learning.
Cross-validation and model optimization.
Model evaluation and interpretability.
Streamlit application development.
Deployment-oriented Machine Learning project structure.
<p align="center">
<b>Turning Customer Data into Actionable Retention Insights.</b>
<br/>
Built with ❤️ and Machine Learning.
</p>
