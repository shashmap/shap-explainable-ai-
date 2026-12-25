import shap
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

iris = load_iris()
X=pd.DataFrame(iris.data, columns=iris.feature_names)
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

explainer=shap.TreeExplainer(model)
predictions=model.predict(X_test)
print("Predictions:", predictions)
shap_values=explainer.shap_values(X_test)
for i in range(3):
    print("SHAP explanation for:", iris.target_names[i])

shap.summary_plot(shap_values, X_test, feature_names=iris.feature_names)


