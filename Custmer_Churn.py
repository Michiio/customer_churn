#========================
#CUSTOMER CHURN PREDICTION
#========================

import pandas as pd
import numpy as np


import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import(
    accuracy_score,
    classification_report,
    confusion_matrix
)


#Load dataset

df = pd.read_csv(r"C:\Users\HP\Desktop\projects\customer_churn\Telco-Customer-Churn.csv")
print(df.head())

#Data cleaning

print("\nMissing Values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)

#Churn Distribution

plt.figure(figsize=(9,6))
sns.countplot(
    x='Churn',
    data=df
)
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.show()

#Churn By Contract Type

plt.figure(figsize=(9,7))
sns.countplot(
    x='Contract',
    hue='Churn',
    data=df
)
plt.title("Churn By Contract Type")
plt.show()

#Churn by internet service

plt.figure(figsize=(8,6))
sns.barplot(
    x='InternetService',
    hue='Churn',
    data=df
)
plt.title("Churn by Internet Service")
plt.show()

#Monthly charges  vs churn
plt.figure(figsize=(7,5))
sns.barplot(
    x='Churn',
    y='MonthlyCharges',
    data=df
)
plt.title("Monthly Charges vs Churn")
plt.show()

#Tenure vs churn

plt.figure(figsize=(9,7))
sns.barplot(
    x='Churn',
    y='Tenure',
    data=df
)

plt.title("Tenure vs Churn")
plt.show()

#correlation heatmap

df_encoded=df.copy()
le=LabelEncoder()
for col in df_encoded.columns:
    if df_encoded[col].dtype=='object':
        df_encoded[col]=le.fit_transform(
            df_encoded[col]
        )

plt.figure(figsize=(10,8))
sns.heatmap(
    df_encoded.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")
plt.show()

features=[
    'contract',
    'Tenure',
    'MonthlyCharges',
    'OnlineSecurity',
    'TechSupport',
    'InternetService',
    'PaymentMethod',
    'PaperlessBilling'
]

x=df[features]
y=df['Churn']
#convert categorical values

x=pd.get_dummies(
    x,
    drop_first=True
)

#Convert target
y=y.map({
    'No':0,
    'Yes':1
})

#Train test split

X_train,X_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.4,
    random_state=46
)


model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(
    X_train,
    y_train
)

predictions=model.predict(
    X_test
)
accuracy=accuracy_score(
    y_test,
    predictions
)
print("\nAccuracy:")
print(round(accuracy*100,2),"%")
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(7,4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

importance=pd.DataFrame({
    'Feature':x.columns,
    'Importance' : model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10,6))
sns.barplot(
    x='impotance',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")
plt.show()

print("\nTop Features Influencing Churn")
print(importance.head(10))