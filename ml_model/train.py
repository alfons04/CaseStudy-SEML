import pickle
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


data = load_iris()
iris_data = data.data
iris_target = data.target

X_train, X_test, y_train, y_test = train_test_split(iris_data, iris_target, train_size=0.8)

tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Test accuracy: {tree.score(X_test, y_test):.2%}")

with open('./ml_model/model.pkl', 'wb') as f:
    pickle.dump(tree, f)