import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve

# Setup output directory
OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def save_plot(fig, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches='tight')
    print(f"Saved plot: {path}")
    plt.close(fig)

print("Loading data...")
df = pd.read_csv("Telco-Customer-Churn.csv")

# 1. Data Understanding & Cleanup
print("Data Shape:", df.shape)

# 'TotalCharges' is object but should be numeric. Coerce errors to NaN.
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"Missing values in TotalCharges: {df['TotalCharges'].isnull().sum()}")

# Drop missing values (small amount usually)
df.dropna(inplace=True)

# Drop CustomerID as it's not a feature
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# 2. EDA
sns.set_style("whitegrid")

# Churn Distribution
fig = plt.figure(figsize=(6, 4))
sns.countplot(x='Churn', data=df, palette='viridis')
plt.title('Churn Distribution')
save_plot(fig, "churn_distribution.png")

# Numeric Distributions
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, col in enumerate(numeric_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color='blue')
    axes[i].set_title(f'Distribution of {col}')
save_plot(fig, "numeric_distributions.png")

# Correlation (Numerical)
fig = plt.figure(figsize=(8, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix (Numeric)')
save_plot(fig, "correlation_matrix.png")

# 3. Preprocessing
print("Preprocessing...")
# Encode Target
le = LabelEncoder()
df['Churn'] = le.fit_transform(df['Churn'])

# One-Hot Encoding for categorical variables
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale numeric features
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# 4. Modeling
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "ROC AUC": roc
    })
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    fig = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    save_plot(fig, f"confusion_matrix_{name.replace(' ', '_')}.png")

    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig = plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {name}')
    plt.legend()
    save_plot(fig, f"roc_curve_{name.replace(' ', '_')}.png")

    # Feature Importance (Random Forest only)
    if name == "Random Forest":
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:20] # Top 20
        features = X.columns
        
        fig = plt.figure(figsize=(10, 8))
        plt.title('Feature Importances (Top 20)')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.gca().invert_yaxis()
        save_plot(fig, "feature_importance.png")

# Save Metrics
results_df = pd.DataFrame(results)
print("\nResults:")
print(results_df)
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_metrics.csv"), index=False)
print("Analysis Complete.")
