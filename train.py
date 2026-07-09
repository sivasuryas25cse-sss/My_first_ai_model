import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
##import seaborn as sns
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM

import pandas as pd
from sklearn.preprocessing import LabelEncoder


df = pd.read_csv("Obesity Classification.csv")

# Label
le = LabelEncoder()
columns = ['Gender']

for col in columns:
    df[col] = le.fit_transform(df[col])

print(df['Gender'])

# Label Encoding
le1 = LabelEncoder()
column1 = ['Label']

for col1 in column1:
    df[col1] = le1.fit_transform(df[col1])

print(df['Label'])

# Features
x = df[['Age', 'Gender', 'Height', 'Weight', 'BMI']]

# Target
y = df['Label']

##print(x)
##print(y)

scaler=StandardScaler()
X=scaler.fit_transform(x)
#print(X)

X_train,X_test,Y_train,Y_test = train_test_split(X,y,test_size=0.30,random_state=121)
Y_train_cat=to_categorical(Y_train)
Y_test_cat=to_categorical(Y_test)

#print(Y_train_cat,Y_test_cat)

#ANN

####X = X.reshape(X.shape[0], X.shape[1],1)
##model=Sequential([
##    Dense(5,activation='relu',#input_shape=(X.shape[1],1)
##          ),
##    Dense(64,activation='relu'),
##    Dense(4,activation='softmax')
##])


##X = X.reshape(X.shape[0], X.shape(108,4,1))
model=Sequential([
    LSTM(16, input_shape=(5,1)),
    Dense(16, activation='relu'),
    Dense(4, activation='softmax')
])


model.compile(
    loss="categorical_crossentropy",
    optimizer='adam',
    metrics=['accuracy'])

history=model.fit(
    X_train,
    Y_train_cat,
    epochs=60,
    batch_size=32,
    validation_data=(X_test,Y_test_cat)
    )

plt.figure()
plt.plot(history.history['accuracy'],label='Train Accuracy')
plt.plot(history.history['val_accuracy'],label='Validation Accuracy')
plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(history.history['loss'],label='Train Loss')
plt.plot(history.history['val_loss'],label='Validation Loss')
plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
y_pred = model.predict(X_test)

# Convert probabilities to class labels
y_pred_classes = np.argmax(y_pred, axis=1)

cm = confusion_matrix(Y_test, y_pred_classes)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Normal Weight",
        "Obese",
        "Overweight",
        "Underweight"
    ]
)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()
