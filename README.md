# Student Pass/Fail Prediction using SVM

A beginner-friendly machine learning project that uses a **Support Vector Machine (SVM)** to predict whether a student will **Pass (1)** or **Fail (0)** based on **study hours** and **attendance**.

---

## 1. Project Description

A student's result usually depends on how much they study and how regularly they attend class. This project builds a **binary classification model** that learns this pattern from past data and predicts the result for a new student.

It covers the complete machine learning workflow: creating the data, visualizing it, preprocessing, training, evaluating and predicting.

## 2. Objective

Predict a student's result (**Pass / Fail**) using two input features:

| Feature | Meaning |
|---------|---------|
| `Study_Hours` | Number of hours the student studies |
| `Attendance` | Attendance percentage |

**Output:** `1` = Pass, `0` = Fail

## 3. What is SVM? (Simple Explanation)

A **Support Vector Machine** is a supervised learning algorithm used mainly for classification. It draws the **best possible line (decision boundary)** that separates two classes.

In this project, the two classes are **Pass** and **Fail**. SVM finds the line that separates them with the **largest possible gap (margin)**, so new students can be classified more reliably.

- **Hyperplane:** the decision boundary (a line in 2D) that separates Pass from Fail.
- **Support Vectors:** the data points closest to the boundary. They decide where the line is placed.
- **Margin:** the distance between the boundary and the closest points. SVM tries to maximize it.
- **C:** controls the penalty for misclassified points. A small C allows a wider margin with some errors. A large C tries to classify every training point correctly.
- **Kernel:** lets SVM handle different shapes of boundaries. `linear` gives a straight line, `rbf` gives a curved boundary.
- **Gamma:** controls how far the influence of a single point reaches in the RBF kernel.

## 4. Dataset

File: `student_svm_dataset.csv`

| Column | Description | Range |
|--------|-------------|-------|
| `Study_Hours` | Hours studied | 1 to 11 |
| `Attendance` | Attendance percentage | 40 to 95 |
| `Result` | Target label (0 = Fail, 1 = Pass) | 0 or 1 |

- Total samples: **20** (11 Pass, 9 Fail)
- No missing values
- Students with fewer study hours and low attendance tend to fail, while students with more study hours and high attendance tend to pass.

## 5. Technologies Used

- Python
- Pandas (data handling)
- Matplotlib (visualization)
- Scikit-learn (machine learning)
- Jupyter Notebook

## 6. Step-by-Step Explanation of the Code

### Step 1: Import Libraries
```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
```
Pandas loads the data, Matplotlib draws graphs, and Scikit-learn provides the SVM model, scaling, data splitting and evaluation tools.

### Step 2: Load the Dataset
```python
df = pd.read_csv('student_svm_dataset.csv')
```
Reads the CSV file into a table (DataFrame). `df.head()` and `df.shape` show the first rows and the size of the data.

### Step 3: Check the Data
```python
print(df.info())
print(df.isnull().sum())
```
Checks the data types and confirms there are no missing values before training.

### Step 4: Visualize the Data
```python
plt.scatter(group['Study_Hours'], group['Attendance'], label=label)
```
A scatter plot of Study Hours vs Attendance, with Pass and Fail shown as different groups. This helps us see that the two classes can be separated by a line, which is why SVM works well here.

### Step 5: Separate Features and Target
```python
X = df[['Study_Hours', 'Attendance']]
y = df['Result']
```
`X` holds the **inputs** the model learns from. `y` holds the **answer** (Pass/Fail) the model must predict.

### Step 6: Split into Training and Testing Data
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
- 80% of the data is used to **train** the model.
- 20% is kept aside to **test** it on data it has never seen.
- `stratify=y` keeps the Pass/Fail ratio the same in both sets.
- `random_state=42` makes the split reproducible.

### Step 7: Feature Scaling
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```
Study Hours (1 to 11) and Attendance (40 to 95) are on very different scales. SVM is sensitive to this, so `StandardScaler` puts both on a similar scale. The scaler is **fitted only on training data** and then applied to the test data to avoid data leakage.

### Step 8: Create and Train the SVM Model
```python
model = SVC(kernel='linear', C=1)
model.fit(X_train_scaled, y_train)
```
A **linear kernel** is used first because it is easy to understand. `fit()` trains the model to find the best separating line.

### Step 9: Make Predictions
```python
y_pred = model.predict(X_test_scaled)
```
The trained model predicts Pass/Fail for the test students. We compare these predictions with the actual results.

### Step 10: Evaluate the Model
```python
accuracy_score(y_test, y_pred)
confusion_matrix(y_test, y_pred)
classification_report(y_test, y_pred, target_names=['Fail', 'Pass'])
```
- **Accuracy:** percentage of correct predictions.
- **Confusion Matrix:** shows correct and wrong predictions for each class:

  |  | Predicted Fail | Predicted Pass |
  |--|----------------|----------------|
  | **Actual Fail** | True Negative | False Positive |
  | **Actual Pass** | False Negative | True Positive |

- **Classification Report:** shows precision, recall and F1-score for Pass and Fail.

### Step 11: Predict for a New Student
```python
new_student = pd.DataFrame({'Study_Hours': [9], 'Attendance': [79]})
new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)[0]
```
Enter any study hours and attendance. The data is scaled the same way as the training data, and the model prints **PASS** or **FAIL**.

### Step 12: Try Multiple Students
Predicts results for several students at once and shows them in a table with `Pass` or `Fail` labels.

### Step 13: Try the RBF Kernel
```python
rbf_model = SVC(kernel='rbf', C=1, gamma='scale')
```
The **RBF kernel** can create curved decision boundaries and is useful when data is not linearly separable. Its accuracy is compared with the linear model.

## 7. Results

| Model | Test Accuracy |
|-------|---------------|
| Linear SVM | 100% |
| RBF SVM | 100% |

Confusion matrix (Linear SVM): `[[2, 0], [0, 2]]`. All test students were classified correctly.

> **Note:** The dataset is very small (only 4 test samples), so 100% accuracy does not guarantee the same performance on real-world data. A larger dataset is needed for a reliable evaluation.

## 8. Conclusion

The SVM model successfully separates passing and failing students using only study hours and attendance. Students who study more and attend regularly are predicted to pass. This project shows how SVM works, why feature scaling matters, and how to evaluate a classification model.

## 9. How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/jothisthomas652/students-pass-or-fail.git
   cd students-pass-or-fail
   ```
2. Install the required libraries:
   ```bash
   pip install pandas matplotlib scikit-learn jupyter
   ```
3. Open the notebook:
   ```bash
   jupyter notebook SVM_Student_Pass_Fail.ipynb
   ```
4. Run all cells from top to bottom.

## 10. Project Structure

```
students-pass-or-fail/
├── README.md
├── SVM_Student_Pass_Fail.ipynb
└── student_svm_dataset.csv
```

## 11. Future Improvements

- Use a larger, real-world student dataset
- Add more features such as previous marks, assignment scores and sleep hours
- Tune hyperparameters (`C`, `gamma`) using GridSearchCV
- Use cross-validation for a more reliable evaluation
- Plot the decision boundary and support vectors
- Build a simple web app to predict results interactively

## Author

**Jothis Thomas**
