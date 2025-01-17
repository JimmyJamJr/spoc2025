import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # Import Seaborn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load the data
data = pd.read_csv("Decision Tree/launch_corpus_modified(in).csv")

# Inspect columns to ensure they match the expected format
print("Original columns:", data.columns)

# Remove non-alphanumeric characters and strip leading/trailing whitespace
data.columns = data.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True).str.strip()
print("Cleaned columns:", data.columns)

# Define feature columns and check if they exist
selected_features = ['SURFACE_PRESSUREHPA', 'PRESSURE_MSLHPA','SOIL_MOISTURE_7_TO_28CMMM','APPARENT_TEMPERATUREF', 'TEMPERATURE_2MF']
for col in selected_features:
    if col not in data.columns:
        raise ValueError(f"Column '{col}' not found in the data. Available columns: {data.columns}")

# Filter out the rows with 'No Launch' or null values from the STATUS column
data_filtered = data[data['STATUS'].notna() & (data['STATUS'] != '')]

# Map the STATUS column to the new categorical labels for the filtered data
status_mapping = {
    'Launch Successful': 'Success',
    'Launch Failure': 'Failure',
    'Launch was a Partial Failure': 'Failure',
    '': 'Failure'
}
data_filtered['launch_outcome'] = data_filtered['STATUS'].map(status_mapping)

# Check for any NaN values after mapping and drop those rows if necessary
data_filtered.dropna(subset=['launch_outcome'], inplace=True)

# Prepare the feature matrix and target variable
X = data_filtered[selected_features].values
y = data_filtered['launch_outcome'].values

# Create a DataFrame for pair plots
df_pairplot = pd.DataFrame(X, columns=selected_features)
df_pairplot['launch_outcome'] = y  # Add the target variable

# Create pair plots
sns.pairplot(df_pairplot, hue='launch_outcome', palette='viridis')
plt.suptitle('Pair Plots of Features Colored by Launch Outcome', y=1.02)  # Adjust title position
plt.show()

# Continue with your existing code for KNN classifier...

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform PCA on scaled features
X_reduced = PCA(n_components=2).fit_transform(X_scaled)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.53, random_state=294967295)

# Set up GridSearchCV for hyperparameter tuning
param_grid = {'n_neighbors': [1, 3, 5, 7, 9, 11, 13, 15, 17, 19], 'metric': ['euclidean', 'manhattan']}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Get the best model from the grid search
best_knn = grid_search.best_estimator_
print("Best parameters:", grid_search.best_params_)

# Predict on the test set using the best model
y_test_pred = best_knn.predict(X_test)

# Calculate and print overall test accuracy
overall_accuracy = accuracy_score(y_test, y_test_pred)
print(f"Overall Test Accuracy: {overall_accuracy:.2f}")

# Generate classification report to see accuracy for each launch condition
report = classification_report(y_test, y_test_pred, target_names=['Failure', 'Success'])
print("Classification Report:\n", report)

# Optional: Confusion matrix for a more detailed overview
confusion = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:\n", confusion)

# Factorize y and get unique labels to verify color mapping
y_factorized, y_unique = pd.factorize(y)
print("Unique classes in y:", y_unique)  # Check if "Failure" is 0 or 1

# Plot with verified colors
colors = ['orange' if label == 'Failure' else 'purple' for label in y]
plt.figure(figsize=(10, 10))
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], color=colors, marker='*', s=100, edgecolors='black', alpha=0.7)
plt.title(f"KNN Classifier with k={grid_search.best_params_['n_neighbors']} (PCA Reduced Features)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.show()



# Predict on the training set using the best model
y_train_pred = best_knn.predict(X_train)

# Calculate training accuracy
training_accuracy = accuracy_score(y_train, y_train_pred)
print(f"Training Accuracy: {training_accuracy:.2f}")

# Prepare data for plotting
accuracies = [training_accuracy, overall_accuracy]
labels = ['Training Accuracy', 'Test Accuracy']

# Plotting the accuracies
plt.figure(figsize=(8, 5))
plt.bar(labels, accuracies, color=['blue', 'orange'])
plt.ylim(0, 1)  # Set limits from 0 to 1
plt.ylabel('Accuracy')
plt.title('Training vs Test Accuracy for KNN Classifier')
plt.grid(axis='y')
plt.show()

pca = PCA(n_components=2)
pca.fit(X_scaled)
print(pca.explained_variance_ratio_)
print(pca.components_)
