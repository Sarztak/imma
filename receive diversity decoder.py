from numpy.random import randn
from numpy import sqrt, dot, hstack, real, imag
from keras.layers import Dense
from keras.models import Sequential
from keras.initializers import glorot_normal
N = 1000


x_train = (2*(randn(N)>=0.5)-1).reshape(N,1)
x_test = (2*(randn(300)>=0.5)-1).reshape(300,1)

n_train = 10 ** (-2)*sqrt(1 / 2) * (randn(N,4) + randn(N,4))
n_test = 10**(-4)*sqrt(1/2)*(randn(300, 4) + 1j*randn(300,4))

h_train = sqrt(1/2)*(randn(4,1) + 1j*randn(4,1))
h_test = sqrt(1/2)*(randn(4,1) + 1j*randn(4,1))


y = dot(x_train, h_train.T) + n_train
y_train = hstack((real(y), imag(y)))

y_test = dot(x_test, h_test.T) + n_test
y_test = hstack((real(y_test), imag(y_test)))


neuralNet = Sequential()
neuralNet.add(Dense(input_dim=8, units=20, kernel_initializer=glorot_normal(),kernel_regularizer='l2'))
neuralNet.add(Dense(20, kernel_regularizer='l2', kernel_initializer=glorot_normal()))
neuralNet.add(Dense(1))
neuralNet.summary()
neuralNet.compile(optimizer='adam', loss='hinge', metrics=['accuracy'])
neuralNet.fit(y_train,x_train,epochs=10)
print(neuralNet.test_on_batch(y_test, x_test))

