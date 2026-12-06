import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv(r"glass (3).csv")
X = df.drop("Type", axis=1)
y = df["Type"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
acc = []
for k in range(1, 16):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    acc.append(score)
    print("K =", k, "Accuracy =", score)
best_k = acc.index(max(acc)) + 1
print("\nBest K =", best_k)
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Final Accuracy =", accuracy_score(y_test, y_pred))
plt.plot(range(1, 16), acc)
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy Graph")
plt.show()