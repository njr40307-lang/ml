import numpy as np 
from sklearn.linear_model import Perceptron 
X = np.array([[0,0],[0,1],[1,0],[1,1]]) 
gates = { 
"AND": [0,0,0,1], 
"OR":  [0,1,1,1] 
} 
for name, y in gates.items(): 
    model = Perceptron() 
    model.fit(X, y) 
    pred = model.predict(X) 
    print("\n", name) 
    print("Pred:", pred) 
    print("Acc:", model.score(X, y))