AI-Based Financial Decision & Risk Prediction Engine
This project implements a complete machine-learning driven financial decision system capable of predicting loan approval outcomes, estimating financial risk, and generating objective insights for applicant evaluation. It integrates classification, regression, and explainable AI techniques inside an interactive Streamlit application.

1. Project Overview
The application evaluates a loan applicant based on demographic, financial, and credit-related attributes.
The system provides:
- Loan approval prediction
- Financial score estimation
- Risk category assignment
- SHAP explainability

Analytics & insights dashboard
This project demonstrates an end-to-end ML workflow from data processing to deployment.

2. Core Features
• Loan Approval Prediction
Binary classification model predicts approval outcome and probability.

• Financial Score Estimation
Regression model generates a continuous financial score.

• Risk Categorization
Rule-based risk logic combining model outputs + credit history.

• Explainable AI (SHAP)
Shows how each feature influenced the decision.

• Built-in Analytics Dashboard
Includes approval rate, area distribution, and income–loan visualizations.

3. Project Structure
AI-Financial-Decision-Risk-Engine/
│
├── app.py                     # Main Streamlit application
├── loan_data.csv              # Dataset
│
└── models/
      ├── final_classifier.pkl # Classification model
      └── final_regressor.pkl  # Regression model

4. Technology Stack
   
- Python, NumPy, Pandas  
- Scikit-learn  
- SHAP (model interpretability)  
- Streamlit (UI & deployment)  
- Plotly (risk gauge + charts)



5. Key Learning Outcomes

This project reflects practical skills in:
Feature engineering for tabular financial data
Designing hybrid ML systems (classification + regression)
Combining statistical models with rule-based risk logic
Integrating SHAP for model explainability
Building analytical interfaces using Streamlit
Structuring and packaging ML applications for deployment

6. Author

Om Mishra
Machine Learning & Data Science
✉️ ommishra63175@gmail.com

🔗 GitHub: https://github.com/ommishra657
