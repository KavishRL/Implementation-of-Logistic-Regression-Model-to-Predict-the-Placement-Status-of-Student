# Implementation-of-Logistic-Regression-Model-to-Predict-the-Placement-Status-of-Student

## AIM:
To write a program to implement the the Logistic Regression Model to Predict the Placement Status of Student.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Import the required libraries (pandas, scikit-learn) and load the placement dataset.
Copy the data and drop the irrelevant columns (sl_no, salary). Check for null and duplicate values.
Encode the categorical columns (gender, boards, stream, work experience, specialization, status) with LabelEncoder.
Split the data into features (X) and target (y = status), then into training and test sets.
Create a LogisticRegression model and fit it on the training data.
Predict on the test set and evaluate with accuracy, confusion matrix and classification report.
Predict the placement status for a new student and display the result.

## Program:
```
/*
Program to implement the the Logistic Regression Model to Predict the Placement Status of Student.
Developed by: 
RegisterNumber: 212224060120

'''
Program to implement the the Logistic Regression Model to Predict the Placement Status of Student.
Developed by: <your name>
RegisterNumber: <your register number>
'''
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("Placement_Data.csv")
print(data.head())

# Preprocessing
data1 = data.copy()
data1 = data1.drop(["sl_no", "salary"], axis=1)
print(data1.isnull().sum())
print(data1.duplicated().sum())

# Encode categorical columns
le = LabelEncoder()
for col in ["gender", "ssc_b", "hsc_b", "hsc_s", "degree_t",
            "workex", "specialization", "status"]:
    data1[col] = le.fit_transform(data1[col])
print(data1.head())

# Features and target
x = data1.iloc[:, :-1]
y = data1["status"]

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0)

# Model
lr = LogisticRegression(solver="liblinear", max_iter=1000)
lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Predict for a new student
# [gender, ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t, workex, etest_p, specialization, mba_p]
new_student = [[1, 80, 1, 90, 1, 1, 90, 1, 0, 85, 1, 85]]
print("Predicted status:", lr.predict(new_student))   # 1 = Placed, 0 = Not placed 
*/
```

## Output:
<img width="975" height="837" alt="image" src="https://github.com/user-attachments/assets/8be5d008-65ba-4c05-a021-cffcc3929969" />



## Result:
Thus the program to implement the the Logistic Regression Model to Predict the Placement Status of Student is written and verified using python programming.
