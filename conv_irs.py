from numpy.random import randn
from numpy import hstack, dot, sqrt, real, imag, vstack, ones
from keras.models import Sequential
from keras.layers import Dense
from keras.initializers import glorot_normal
N = 1000
x = 2*(randn(N,2)>=0.5)-1
h = sqrt(1/2)*(randn(N,2) + 1j*randn(N,2))
n = 10**(-2)*sqrt(1/2)*(randn(N,2)+ 1j*randn(N,2))
y = x*h + n
y = hstack((real(y), imag(y)))
h = hstack((real(h), imag(h)))
nn = Sequential()
nn.add(Dense(input_dim=4, units=20, kernel_initializer=glorot_normal(), kernel_regularizer='l2',activation='relu'))
nn.add(Dense(20, kernel_initializer=glorot_normal(), kernel_regularizer='l2',activation='relu'))
nn.add(Dense(4))
nn.summary()
nn.compile(optimizer='adam', loss='mse', metrics=['accuracy'])
nn.fit(y,h,epochs=5)
