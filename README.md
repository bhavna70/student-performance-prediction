# Student Performance Prediction using Machine Learning

## 📌 Project Overview

This project uses machine learning to predict students' final academic performance based on information related to their academic background, demographic characteristics, study habits, family and social factors, and previous grades.

The project uses the **UCI Student Performance Dataset** and predicts the student's final grade (**G3**).

Two regression models are implemented and compared:

* Linear Regression
* Random Forest Regressor

The models are evaluated using MAE, MSE, RMSE, R² Score, and an additional accuracy-style metric based on predictions within ±2 marks of the actual grade.

---

## 📊 Dataset

**Dataset:** UCI Student Performance Dataset

**Source:** UCI Machine Learning Repository

The project uses the **`student-mat.csv`** dataset.

The dataset contains:

* **395 student records**
* **33 columns**
* **32 input features**
* **1 target variable (`G3`)**

The target variable `G3` represents the student's final grade.

Dataset source:

https://archive.ics.uci.edu/dataset/320/student+performance

---

## 🎯 Objective

The main objective is to develop a machine learning model that can predict a student's final academic grade (`G3`) using the available student-related features.

The project also compares different regression algorithms to identify the better-performing model.

---

## 🔄 Project Workflow

```text
UCI Student Performance Dataset
            ↓
       Data Loading
            ↓
Exploratory Data Analysis
            ↓
   Missing Value Handling
            ↓
Categorical Encoding
            ↓
     Feature Scaling
            ↓
     Train/Test Split
            ↓
   ┌──────────────────────┐
   │                      │
Linear Regression    Random Forest
   │                      │
   └──────────┬───────────┘
              ↓
       Model Evaluation
              ↓
       Model Comparison
              ↓
       Data Visualization
              ↓
     Feature Importance
              ↓
      Best Model Selection
              ↓
       Model Saving (.pkl)
```

---

## 🧹 Data Preprocessing

The following preprocessing steps are implemented:

### 1. Missing Value Handling

Numeric columns are checked for missing values. If missing values are present, they are filled using the median value of the corresponding column.

### 2. Categorical Encoding

Categorical features are converted into numerical values using `LabelEncoder`.

Examples include:

* School
* Gender
* Address
* Family size
* Parent status
* Mother's job
* Father's job
* Reason
* Guardian
* School support
* Family support
* Paid classes
* Activities
* Nursery
* Higher education
* Internet access
* Romantic relationship

### 3. Feature and Target Selection

The target variable is:

```text
G3
```

All other dataset columns are used as input features.

### 4. Feature Scaling

`StandardScaler` is used to standardize the input features.

---

## 🤖 Machine Learning Models

### Linear Regression

Linear Regression is used as a baseline regression model for predicting the final student grade.

### Random Forest Regressor

Random Forest is used to capture more complex relationships between the student features and final academic performance.

The Random Forest configuration used in the project is:

```text
n_estimators = 300
max_depth = 8
random_state = 42
```

---

## 📈 Train/Test Split

The dataset is divided into:

```text
Training samples: 316
Testing samples: 79
```

The test size is **20%** and `random_state=42` is used for reproducibility.

---

## 📏 Evaluation Metrics

The following metrics are used to evaluate the regression models:

### MAE — Mean Absolute Error

Measures the average absolute difference between the actual and predicted grades.

### MSE — Mean Squared Error

Measures the average squared difference between actual and predicted grades.

### RMSE — Root Mean Squared Error

Represents the square root of MSE and measures prediction error in the same scale as the target.

### R² Score

Measures how well the model explains the variation in the target variable.

### Accuracy within ±2 Marks

An additional regression metric is calculated as the percentage of predictions that are within ±2 marks of the actual final grade.

---

## 🏆 Model Results

The models produced the following results on the test dataset:

| Model             |   MAE |   MSE |  RMSE | R² Score | Accuracy (±2 Marks) |
| ----------------- | ----: | ----: | ----: | -------: | ------------------: |
| Linear Regression | 1.495 | 5.032 | 2.243 |    0.755 |              81.01% |
| Random Forest     | 1.126 | 3.627 | 1.905 |    0.823 |              89.87% |

### Best Model

**Random Forest Regressor**

The Random Forest model achieved:

* **MAE:** 1.126
* **MSE:** 3.627
* **RMSE:** 1.905
* **R² Score:** 0.823
* **Accuracy within ±2 marks:** 89.87%

Therefore, Random Forest was selected as the best-performing model based on the highest R² score.

---

## 📊 Visualizations

The project generates the following visualizations:

### 1. Feature Correlation with Target

Shows the correlation between each feature and the final grade (`G3`).

### 2. Correlation Heatmap

Displays the correlation between the top features and the target variable.

### 3. Actual vs Predicted

Compares actual student grades with grades predicted by:

* Linear Regression
* Random Forest

### 4. Model Comparison

Compares the models using:

* RMSE
* R² Score

### 5. Random Forest Feature Importance

Shows the relative importance of the input features used by the Random Forest model.

### 6. Prediction Error Distribution

Shows the distribution of prediction errors for both models.

---

## 💾 Saved Outputs

The project saves the generated results and trained models inside the `outputs/` directory.

```text
outputs/
│
├── 1a_correlation_with_target.png
├── 1b_correlation_heatmap_top_features.png
├── 2_actual_vs_predicted.png
├── 3_model_comparison.png
├── 4_feature_importance.png
├── 5_error_distribution.png
├── model_comparison.csv
├── best_model.pkl
└── scaler.pkl
```

The best-performing model is saved as:

```text
best_model.pkl
```

The feature scaler is saved as:

```text
scaler.pkl
```

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Google Colab
* Jupyter Notebook

---

## 📚 Libraries Used

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib
```

---

## ▶️ How to Run the Project

### Step 1 — Download the Dataset

Download the UCI Student Performance Dataset:

https://archive.ics.uci.edu/dataset/320/student+performance

Use:

```text
student-mat.csv
```

### Step 2 — Open the Notebook

Open:

```text
student-performance-prediction.ipynb
```

using Google Colab or Jupyter Notebook.

### Step 3 — Upload the Dataset

Upload `student-mat.csv` to the notebook environment.

### Step 4 — Run the Notebook

Run the cells sequentially.

The notebook will:

1. Load the dataset
2. Explore the data
3. Check missing values
4. Encode categorical features
5. Scale the features
6. Split the dataset
7. Train Linear Regression
8. Train Random Forest
9. Evaluate both models
10. Generate visualizations
11. Compare the models
12. Save the best model

---

## 📁 Project Structure

```text
student-performance-prediction/
│
├── student-performance-prediction.ipynb
├── README.md
├── requirements.txt
└── outputs/
    ├── 1a_correlation_with_target.png
    ├── 1b_correlation_heatmap_top_features.png
    ├── 2_actual_vs_predicted.png
    ├── 3_model_comparison.png
    ├── 4_feature_importance.png
    ├── 5_error_distribution.png
    ├── model_comparison.csv
    ├── best_model.pkl
    └── scaler.pkl
```

---

## 🔮 Future Improvements

The project can be further improved by:

* Testing additional machine learning algorithms
* Performing hyperparameter tuning
* Using cross-validation
* Improving categorical feature encoding
* Building an interactive prediction interface
* Deploying the trained model as a web application

---

## 👩‍💻 Author

**Bhavana BR**

MCA Graduate | Machine Learning & AI Enthusiast

---

## ⭐ Project Highlights

* Used a real-world UCI student performance dataset
* Performed exploratory data analysis
* Applied data preprocessing and feature scaling
* Compared Linear Regression and Random Forest
* Achieved **R² Score of 0.823** with Random Forest
* Achieved **89.87% accuracy within ±2 marks**
* Generated multiple data visualizations
* Saved the best trained model for future use

