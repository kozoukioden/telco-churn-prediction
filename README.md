# Telco Customer Churn Prediction 📉

This repository contains a comprehensive Machine Learning project aimed at predicting customer churn in the telecommunications sector. The analysis is based on the **CRISP-DM** (Cross-Industry Standard Process for Data Mining) methodology.

## 🎯 Project Overview
Customer churn is a critical issue for telecommunication companies. Retaining existing customers is often more cost-effective than acquiring new ones. This project uses the **Telco Customer Churn** dataset to identify customers likely to leave the service, allowing companies to take proactive measures to retain them.

## 📊 Dataset
- **Source:** Kaggle (Telco Customer Churn dataset)
- **Size:** 7043 rows, 21 varying features including:
  - Demographic info (Gender, dependants, etc.)
  - Customer account information (Tenure, contract type, payment method, monthly charges)
  - Services signed up for (Phone, multiple lines, internet, tech support, etc.)

## 🛠️ Methodology (CRISP-DM)
1. **Business Understanding:** Predicting churn to reduce customer acquisition costs.
2. **Data Understanding (EDA):** Analyzed data distributions, identified class imbalances, and explored correlations. Visualizations can be found in the `outputs/` directory.
3. **Data Preparation:** 
   - Cleaned missing values in `TotalCharges`.
   - Applied One-Hot Encoding for categorical features.
   - Standardized numerical features using `StandardScaler`.
4. **Modeling:**
   - Evaluated **Logistic Regression** as the baseline model.
   - Evaluated **Random Forest Classifier** to capture complex, non-linear relationships.
5. **Evaluation:**

| Model | Accuracy | F1 Score | ROC AUC |
| :--- | :--- | :--- | :--- |
| **Logistic Regression** | **80.45%** | **0.61** | **0.84** |
| Random Forest | 78.82% | 0.56 | 0.82 |

*(Based on evaluating a 20% hold-out test set)*

## 📂 Project Structure
- `churn_analysis.ipynb`: The main analytical Jupyter Notebook containing EDA, preprocessing, and model training.
- `churn_analysis.py`: Python script equivalent of the notebook.
- `Telco-Customer-Churn.csv`: The core dataset.
- `outputs/`: Folder containing generated evaluation metrics (`model_metrics.csv`) and plots (Confusion Matrices, Feature Importances, ROC curves, etc.).

## 🚀 Key Findings
- **Tenure** and **Monthly Charges** are the most significant absolute predictors of churn.
- The **Logistic Regression** model outperformed the Random Forest model on this dataset, achieving an Accuracy of ~80.5% and an AUC of 0.84.
- Customers on month-to-month contracts or who use Electronic checks have noticeably higher churn rates.

## 💻 Tech Stack
- `Python 3`
- `pandas`, `numpy` for data manipulation
- `scikit-learn` for machine learning
- `matplotlib`, `seaborn` for visualization
