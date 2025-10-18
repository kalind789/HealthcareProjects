# 🩺 Medical Data Visualizer & Cardiovascular Risk Predictor

## 📘 Overview
This project visualizes and models medical examination data to explore the relationship between body metrics, lifestyle choices, and cardiovascular disease.  
It includes the **FreeCodeCamp Medical Data Visualizer** tasks plus an added **machine learning model** that predicts cardiovascular disease.

---

## 📊 Data Cleaning & Preparation
- Removed incorrect blood pressure records (`ap_lo > ap_hi`)
- Filtered out height and weight outliers (outside 2.5th–97.5th percentile)
- Converted categorical health indicators (`cholesterol`, `gluc`, `overweight`) into binary format for analysis
- Final dataset stored in `medical_df`

---

## 📈 Categorical Plot
This plot compares binary health indicators across individuals with and without cardiovascular disease.

**Generated Plot:**  
![Categorical Plot](catplot.png)

---

## 🔥 Correlation Heat Map
A correlation matrix showing relationships among all numerical medical variables, masked for clarity.

**Generated Plot:**  
![Heatmap](heatmap.png)

---

## 🤖 Machine Learning Model
After cleaning and visualization, a predictive model was trained using `scikit-learn`.

### Steps:
1. Split data into training and testing sets  
2. Standardized numerical features  
3. Trained Logistic Regression and Random Forest models  
4. Evaluated accuracy and classification metrics  

### Example Code:
```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X = medical_df.drop(['cardio'], axis=1)
y = medical_df['cardio']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
```

Able to achieve the following result:
![Results](image.png)
