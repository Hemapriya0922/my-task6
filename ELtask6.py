# ==============================
# Task: K-Nearest Neighbors (KNN)
# ==============================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap

# -----------------------------------
# Step 1: Load Dataset & Normalize
# -----------------------------------

df = pd.read_csv(r"C:\Users\hemap\Downloads\Iris.csv")   # Change path if needed

print("First 5 Rows:")
print(df.head())

# Drop Id column if available
if 'Id' in df.columns:
    df = df.drop('Id', axis=1)

# Encode Species into numbers
df['Species'] = df['Species'].astype('category').cat.codes

# Use only first two features for decision boundary visualization
X = df.iloc[:, 0:2]
y = df['Species']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Normalize Features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeatures Normalized Successfully!")

# -----------------------------------
# Step 2 & 3: Train KNN with Different K Values
# -----------------------------------

print("\nAccuracy for Different K Values\n")

best_accuracy = 0
best_k = 1

for k in range(1, 11):

    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print(f"K = {k} --> Accuracy = {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_k = k

print("\nBest K =", best_k)

# -----------------------------------
# Step 4: Evaluate Model
# -----------------------------------

model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nFinal Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------------
# Step 5: Decision Boundary
# -----------------------------------

X_set, y_set = X_train, y_train.values

X1, X2 = np.meshgrid(
    np.arange(X_set[:,0].min()-1, X_set[:,0].max()+1, 0.01),
    np.arange(X_set[:,1].min()-1, X_set[:,1].max()+1, 0.01)
)

plt.figure(figsize=(8,6))

plt.contourf(
    X1,
    X2,
    model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.4,
    cmap=ListedColormap(('red','green','blue'))
)

plt.scatter(
    X_set[:,0],
    X_set[:,1],
    c=y_set,
    cmap=ListedColormap(('red','green','blue')),
    edgecolor='black'
)

plt.title("KNN Decision Boundary")
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])

plt.show()
