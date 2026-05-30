from numpy import sqrt, stack
from numpy.random import randn
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization, MaxPool2D, Conv2D, Flatten, Dropout
N = 20000
p = 16  # 8 by 8
s = int(sqrt(p))
x = 2 * (randn(N,p) >= 0.5) - 1
h = sqrt(1 / 2) * (randn(N,p) + 1j * randn(N,p))
n = sqrt(1 / 2) * (randn(N,p) + 1j * randn(N,p))
y = h * x + 10 ** (-2) * n  # SNR=20 dB

y_hat = y/x
y_abs = abs(y_hat).reshape(N, s, s)
y_re = y_hat.real.reshape(N, s, s)
y_im = y_hat.imag.reshape(N, s, s)
v = stack((y_abs,y_im,y_re), axis=3)

y_test = stack((abs(y).reshape(N,s,s), y.imag.reshape(N,s,s), y.real.reshape(N,s,s)), axis=3)[16000:20000]
v_train = v[0:16000]
h_train = h[0:16000]
h_test = h[16000:20000]
nn = Sequential()
nn.add(Conv2D(128,2, activation='relu', input_shape=v.shape[1:], padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Conv2D(128, 2, activation='relu', padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Conv2D(128, 2, activation='relu', padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Conv2D(128, 2, activation='relu', padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Conv2D(128, 2, activation='relu', padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Conv2D(128, 2, activation='relu', padding='same'))
nn.add(BatchNormalization())
nn.add(MaxPool2D(strides=2, padding='same'))
nn.add(Flatten())
nn.add(Dense(1024, activation='relu', kernel_regularizer='l2'))
nn.add(Dropout(rate=0.6))
nn.add(Dense(1024, activation='relu', kernel_regularizer='l2'))
nn.add(Dropout(rate=0.6))
nn.add(Dense(p))

nn.summary()
nn.compile(optimizer='adam', loss='mse', metrics=['mse'])
nn.fit(v_train, h_train, epochs=10, batch_size=1000)
nn.test_on_batch(y_test, h_test)



