import numpy as np
import pandas as pd
import matplotlib.pyplot as mplt
import joblib as jb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

preprocessing = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler())
    ]
)

model = Pipeline(
    steps=[
        ("preprocessing", preprocessing),
        ("model", LogisticRegression())
    ]
)

# model.fit(X_train, y_train)
# y_pred = model.predict(X_test)
# print("Accuracy : ", accuracy_score(y_test, y_pred))

model.predict_proba

pd.DataFrame