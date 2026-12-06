import pandas as pd 
from sklearn.impute import SimpleImputer 
from sklearn.preprocessing import MinMaxScaler  
data = pd.read_csv(r"diabetes (4).csv") 
data[data.columns] = SimpleImputer(strategy="mean").fit_transform(data) 
data = pd.get_dummies(data) 
data[data.columns] = MinMaxScaler().fit_transform(data) 
print("Summary Statistics") 
print(data.describe()) 
print("\nPreprocessed Dataset") 
print(data.head())