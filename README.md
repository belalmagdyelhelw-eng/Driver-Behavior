
# Driver Behavior Classification Using Machine Learning

Comparing three baseline machine learning models for detecting anomalous driving events from vehicle and trip data.

## Overview

The dataset has 120,000 driving records and 26 columns, with no missing values or duplicate rows. The target column is anomalous_event. It is heavily imbalanced: about 89.98% of records are normal and 10.02% are anomalous.

The project shows that accuracy alone is misleading on imbalanced data.

## Algorithms

K-Nearest Neighbors (KNN)
Logistic Regression
Random Forest


## Workflow

Explore the data with histograms, boxplots and a correlation heatmap.
Select 11 numeric features (speed, acceleration, steering angle, heading, trip duration, trip distance, fuel consumption, RPM, brake usage, lane deviation, stop events). IDs, timestamps, coordinates and derived fields are excluded.
Split the data 80:20, stratified (96,000 train, 24,000 test).
Train the three models.
Evaluate with accuracy, precision, recall, F1-score and confusion matrices.


## Model Settings

| Model | Settings |
|---|---|
| KNN | n_neighbors=5 |
| Logistic Regression | max_iter=1000, class_weight='balanced', random_state=42 |
| Random Forest | n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', random_state=42 |

## Results

| Model | Accuracy | Recall | Anomalies caught (of 2,404) |
|---|---|---|---|
| KNN | 89.27% | 0.67% | 16 |
| Random Forest | 87.80% | 1.71% | 41 |
| Logistic Regression | 50.10% | 50.00% | 1,202 |

KNN has the highest accuracy but misses almost every anomaly. Logistic Regression has the best recall and F1-score (0.167), but its precision is only about 10%, with 10,774 false alarms.

## Limitations

Features were not scaled, which hurts KNN.
Categorical columns (weather, road type, traffic) were not encoded.
Logistic Regression showed a convergence warning.
A single train-test split was used, with no cross-validation or threshold tuning.


## Future Work

Scale features inside a train-only pipeline.
Encode the categorical columns.
Tune the decision threshold and handle class imbalance.
Use cross-validation and report balanced accuracy and precision-recall metrics.


## Tools

Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## How to Run

Install the requirements:

   
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   
Put driver_behavior_route_anomaly_dataset_with_derived_features.csv in the project folder and update the file path in the first cells of ML.ipynb.
Open and run ML.ipynb.


## Team

Belal Magdy Salama El-Helw
Hassan Magdy Hassan


Supervisors: Dr. Sara El-Metwally and T.A. Mahmoud Abbas

Faculty of Computers and Information, Artificial Intelligence Department
إنشاء
اكتب إلى Abdelaziz Ibrahim
