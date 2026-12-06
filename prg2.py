import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.impute import SimpleImputer 
from sklearn.metrics import mean_squared_error, r2_score 
data = pd.read_csv(r"auto-mpg (2).csv")  
data['horsepower'] = pd.to_numeric(data['horsepower'], errors='coerce') 
data[['horsepower']] = SimpleImputer(strategy='mean').fit_transform(data[['horsepower']])  
X = data[['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model-year']] 
y = data['mpg'] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) 
model = LinearRegression().fit(X_train, y_train) 
y_pred = model.predict(X_test) 
print("MSE:", mean_squared_error(y_test, y_pred)) 
print("R2:", r2_score(y_test, y_pred)) 
print(pd.DataFrame({"Actual": y_test, "Predicted": y_pred}).head())