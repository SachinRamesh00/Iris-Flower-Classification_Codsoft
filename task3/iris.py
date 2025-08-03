# IRIS FLOWER CLASSIFICATION PROJECT

# 1. Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# 2. Load the dataset
df = pd.read_csv(r"C:\Users\sachi\OneDrive\Desktop\data science\task3\task3.csv")  # Download from Kaggle and place in the same directory
print("First 5 rows of the dataset:")
print(df.head())

# 3. Explore the dataset
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 4. Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# 5. Visualizations
sns.pairplot(df, hue='species')
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.show()

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# 6. Label Encoding
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])  # 0 = setosa, 1 = versicolor, 2 = virginica

# 7. Split the data
X = df.drop('species', axis=1)
y = df['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Train different classifiers

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# Support Vector Machine
svm = SVC()
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# 9. Evaluation Function
def evaluate_model(name, y_true, y_pred):
    print(f"\n{name} Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

# 10. Evaluate all models
evaluate_model("Random Forest", y_test, rf_pred)
evaluate_model("SVM", y_test, svm_pred)
evaluate_model("KNN", y_test, knn_pred)

# 11. Predict a new flower (example)
sample = np.array([[5.1, 3.5, 1.4, 0.2]])  # Sample features
prediction = rf.predict(sample)
predicted_species = le.inverse_transform(prediction)
print(f"\nPredicted species for {sample.tolist()}: {predicted_species[0]}")