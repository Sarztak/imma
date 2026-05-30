import numpy as np
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization, Dropout
from sklearn.model_selection import train_test_split
from keras.activations import relu, linear
from keras.optimizers import adam
from keras.regularizers import l2
from keras.losses import mse

x = np.linspace(-3, 6, 200)
mx = np.mean(x)
varx = np.mean((x - mx) ** 2)
X = (x - mx) / np.sqrt(varx)

x1 = X[0:25]
x2 = X[25:50]
x3 = X[50:75]
x4 = X[75:100]
y1 = 0.2 * x1 + 8.63 * x2 - 4 * x3 - 5.9 * x4
y2 = 3 * x3 + 0.69 * x1
x = np.c_[x1, x2, x3, x4].reshape((25,4))
y = np.c_[y1, y2].reshape((25,2))
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2,random_state=42)

nn = Sequential()
nn.add(Dense(8, input_dim=4, activation=relu, kernel_initializer='normal', kernel_regularizer=l2(0.0001)))
nn.add(Dense(2, activation=linear))

nn.summary()

nn.compile(loss=mse, optimizer=adam(learning_rate=0.005), metrics=['mse'])

history = nn.fit(x_train,y_train, epochs=300, validation_split=0.2)

print(nn.test_on_batch(x_test,y_test))

