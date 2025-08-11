import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
mydata = pd.read_csv("scenario_7_real_estate_100k.csv")
le = LabelEncoder()
mydata["furnishing_encoded"] = le.fit_transform(mydata[["Furnishing"]])
x = mydata[["Area_sqft","Bedrooms","Bathrooms","City_Tier","furnishing_encoded"]]
y = mydata[["Price"]]
x_train,y_train,x_test,y_test = train_test_split(x,y,test_size=0.2)
print(x_train)
print(x_test)
model = Sequential()
model.add(Dense(5,activation = "relu",input_shape=(5,)))
model.add(Dense(5,activation = "relu"))
model.add(Dense(5,activation = "relu"))
model.add(Dense(1))
model.compile(optimizer="adam",loss="mse")
joblib.dump(model,"price_model.pkl")
print("training is complete and model is created")