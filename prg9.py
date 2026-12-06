import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import Perceptron 
X = np.array([[2,3],[3,3],[4,5],[5,6],[1,1],[2,1],[3,2],[1,2]]) 
y = np.array([1,1,1,1,0,0,0,0]) 
model = Perceptron().fit(X, y) 
print("Accuracy:", model.score(X, y)) 
xx, yy = np.meshgrid( 
np.arange(X[:,0].min()-1, X[:,0].max()+1, 0.1), 
np.arange(X[:,1].min()-1, X[:,1].max()+1, 0.1) 
) 
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape) 
plt.contourf(xx, yy, Z, alpha=0.3) 
plt.scatter(X[:,0], X[:,1], c=y, edgecolors='k') 
plt.show()