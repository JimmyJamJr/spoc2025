import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.ensemble import RandomForestClassifier

# Load the data
data = pd.read_csv("Decision Tree/launch_corpus_modified(in).csv")

# Clean column names
data.columns = data.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True).str.strip()

# Define feature columns
features = ['TEMPERATURE_2MF', 'RELATIVE_HUMIDITY_2M', 'DEW_POINT_2MF', 'APPARENT_TEMPERATUREF', 'PRECIPITATIONINCH', 
            'RAININCH', 'SNOWFALLINCH', 'SNOW_DEPTHFT', 'WEATHER_CODEWMOCODE', 'PRESSURE_MSLHPA', 
            'SURFACE_PRESSUREHPA', 'CLOUD_COVER', 'CLOUD_COVER_LOW', 'CLOUD_COVER_MID', 'CLOUD_COVER_HIGH', 
            'ET0_FAO_EVAPOTRANSPIRATIONINCH', 'VAPOUR_PRESSURE_DEFICITKPA', 'WIND_SPEED_10MMPH', 'WIND_SPEED_100MMPH', 
            'WIND_DIRECTION_10M', 'WIND_DIRECTION_100M', 'WIND_GUSTS_10MMPH', 'SOIL_TEMPERATURE_0_TO_7CMF', 
            'SOIL_TEMPERATURE_7_TO_28CMF', 'SOIL_TEMPERATURE_28_TO_100CMF', 'SOIL_TEMPERATURE_100_TO_255CMF', 
            'SOIL_MOISTURE_0_TO_7CMMM', 'SOIL_MOISTURE_7_TO_28CMMM', 'SOIL_MOISTURE_28_TO_100CMMM', 
            'SOIL_MOISTURE_100_TO_255CMMM', 'IS_DAY', 'SUNSHINE_DURATIONS', 'SHORTWAVE_RADIATIONWM', 
            'DIRECT_RADIATIONWM', 'DIFFUSE_RADIATIONWM', 'DIRECT_NORMAL_IRRADIANCEWM', 'GLOBAL_TILTED_IRRADIANCEWM', 
            'TERRESTRIAL_RADIATIONWM', 'SHORTWAVE_RADIATION_INSTANTWM', 'DIRECT_RADIATION_INSTANTWM', 
            'DIFFUSE_RADIATION_INSTANTWM', 'DIRECT_NORMAL_IRRADIANCE_INSTANTWM', 
            'GLOBAL_TILTED_IRRADIANCE_INSTANTWM', 'TERRESTRIAL_RADIATION_INSTANTWM']
target = 'STATUS'

# Filter the data
status_mapping = {
    'Launch Successful': 'Success',
    'Launch Failure': 'Failure',
    'Launch was a Partial Failure': 'Failure'
}
data['launch_outcome'] = data[target].map(status_mapping)
data_filtered = data[features + ['launch_outcome']].dropna()

# Prepare the feature matrix and target variable
X = data_filtered[features].values
y = data_filtered['launch_outcome'].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 1: Variance Thresholding
selector = VarianceThreshold(threshold=0.1)
X_variance_selected = selector.fit_transform(X_scaled)
selected_features_var = np.array(features)[selector.get_support()]

# Step 2: Feature Importance using Random Forest
forest = RandomForestClassifier(n_estimators=100, random_state=42)
forest.fit(X_scaled, y)
importances = forest.feature_importances_

# Get the top 5 features by Random Forest Importance
top_features_rf = [features[i] for i in np.argsort(importances)[-5:]]

# Step 3: Recursive Feature Elimination (RFE) with Random Forest
rfe = RFE(estimator=forest, n_features_to_select=5)
rfe.fit(X_scaled, y)
selected_features_rfe = np.array(features)[rfe.support_]

# Combine the results from all methods
combined_top_features = list(set(selected_features_var).union(set(top_features_rf)).union(set(selected_features_rfe)))

print("\nSummary of Top Features:")
print("By Variance Thresholding:", selected_features_var)
print("By Random Forest Importance:", top_features_rf)
print("By RFE:", selected_features_rfe)
print("Combined Top Features:", combined_top_features)

# Plot Feature Importances from Random Forest
plt.figure(figsize=(10, 6))
top_importances = sorted(zip(importances, features), reverse=True)[:5]
importance_values, importance_labels = zip(*top_importances)
plt.barh(importance_labels, importance_values, color='skyblue')
plt.xlabel('Importance Score')
plt.title('Top 5 Features by Random Forest Importance')
plt.gca().invert_yaxis()
plt.grid(axis='x')
plt.show()

# Step 4: PCA Analysis with Top Features
X_top_selected = data_filtered[combined_top_features].values
X_top_scaled = scaler.fit_transform(X_top_selected)

# PCA on selected top features
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_top_scaled)

explained_variance = pca.explained_variance_ratio_
components = pca.components_

print("\nExplained Variance Ratio for Top Features:", explained_variance)
print("PCA Components (Loadings) for Top Features:\n", components)

# Visualize the PCA-reduced features
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_reduced[:, 0], y=X_reduced[:, 1], hue=y, palette=['orange', 'purple'], s=100, edgecolor='black')
plt.title('PCA of Top Selected Features')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid()
plt.show()
