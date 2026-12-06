
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score

data = pd.read_csv(r"aaa.csv")

data = data.drop(
    ["Customer ID", "Name", "Surname", "Date Joined"],
    axis=1,
    errors="ignore"
)

y = (data["Balance"] > data["Balance"].median()).astype(int)

X = data.drop("Balance", axis=1)

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(max_depth=5, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
