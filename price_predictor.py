import joblib
import numpy as np
model = joblib.load("price_model.pkl")
result = model.predict(np.array([[3285,1,2,2,2]]))
print(result)