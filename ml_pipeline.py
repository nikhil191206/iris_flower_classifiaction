import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def learn_ml_pipeline():
    print("loading dataset...")
    iris = load_iris
    X = iris.data
    y = iris.target
    feature_names =  iris.feature_names
    target_names = iris.target_names

    print("Splitting the data into training and testing set")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("training the model!")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)