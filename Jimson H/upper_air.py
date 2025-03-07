import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import learning_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn import utils
from sklearn import metrics


ua_kxmr = pd.read_csv("../Datasets/KXMR_UA.csv")
ua_kxmr['DATETIME'] = pd.to_datetime(ua_kxmr['DATETIME'], format="%m/%d/%Y  %I:%M:%S %p", errors='coerce')
ua_kxmr = ua_kxmr.drop_duplicates(subset=['DATETIME'], keep='first')
ua_kxmr = ua_kxmr.sort_values(by=['DATETIME'], ascending=True)
print(ua_kxmr["DATETIME"].to_numpy()[:100])



