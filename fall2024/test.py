import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the data
data = pd.read_csv("Decision Tree/launch_corpus_modified(in).csv")

# Remove non-alphanumeric characters and strip leading/trailing whitespace
data.columns = data.columns.str.replace('[^A-Za-z0-9_]+', '', regex=True).str.strip()
# Display all column names as a list
print(list(data.columns))
print(list(data))
