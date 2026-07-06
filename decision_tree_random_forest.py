# ==========================================
# Decision Tree & Random Forest Classification
# ==========================================

# Import Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

# ==========================================
# Load Dataset
# ==========================================

import os
import pandas as pd

current_folder = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(current_folder, "heart.csv")

df = pd.read_csv(file_path)
# ==========================================
# Split Features and Target
# ==========================================

X = df.drop("target", axis=1)

y = df["target"]

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)

# ==========================================
# Decision Tree Model
# ==========================================

decision_tree = DecisionTreeClassifier(max_depth=4, random_state=42)

decision_tree.fit(X_train, y_train)

dt_prediction = decision_tree.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_prediction)

print("\nDecision Tree Accuracy:", dt_accuracy)

# ==========================================
# Visualize Decision Tree
# ==========================================

plt.figure(figsize=(18,10))

plot_tree(

    decision_tree,

    feature_names=X.columns,

    class_names=["No Disease","Disease"],

    filled=True

)

plt.title("Decision Tree")

plt.show()

# ==========================================
# Random Forest Model
# ==========================================

random_forest = RandomForestClassifier(

    n_estimators=100,

    random_state=42

)

random_forest.fit(X_train, y_train)

rf_prediction = random_forest.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_prediction)

print("\nRandom Forest Accuracy:", rf_accuracy)

# ==========================================
# Compare Accuracy
# ==========================================

print("\nModel Comparison")

print("Decision Tree Accuracy :", dt_accuracy)

print("Random Forest Accuracy :", rf_accuracy)

# ==========================================
# Feature Importance
# ==========================================

importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": random_forest.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=False

)

print("\nFeature Importance")

print(importance)

# ==========================================
# Plot Feature Importance
# ==========================================

plt.figure(figsize=(8,6))

plt.barh(

    importance["Feature"],

    importance["Importance"]

)

plt.title("Feature Importance")

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.show()

# ==========================================
# Cross Validation
# ==========================================

scores = cross_val_score(

    random_forest,

    X,

    y,

    cv=5

)

print("\nCross Validation Scores")

print(scores)

print("\nAverage Accuracy")

print(scores.mean())

print("\nTask Completed Successfully!")