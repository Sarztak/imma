import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.backend import function

QPSK = np.sqrt(1 / 2) * np.asarray((1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j), dtype=complex)


def data(N, R):
    t = []
    s = np.zeros((N, 4))
    for i in range(0, N):
        p = np.random.randint(0, 4)
        t.append(QPSK[p])
        s[i, p] = 1
    t = np.array(t)

    R = 20
    sigma = np.sqrt(1 / 10 ** (R / 10))
    received = t * np.sqrt(1 / 2) * (np.random.normal(0,1, (N,)) + 1j * np.random.normal(0,1, (N,))) + np.sqrt(1 / 2) * sigma * (
            np.random.normal(0,1, (N,)) + 1j * np.random.normal(0,1, (N,)))

    received = received.reshape(N,1)
    r = np.concatenate((received.real, received.imag), axis=1)
    return r, s


r, s = data(10000, 20)
model = Sequential()
model.add(Dense(units=10, kernel_initializer='glorot_normal', activation='relu', input_shape=(2,)))
model.add(Dense(units=10, kernel_initializer='glorot_normal', activation='relu'))
model.add(Dense(units=4, kernel_initializer='glorot_normal', activation='softmax'))
model.compile(optimizer='Adagrad', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(r, s, epochs=1, batch_size=100)

error = []
for s in range(0, 42, 2):
    m, n = data(1000, s)
    L = function([model.layers[0].input], [model.layers[2].output])
    my_output = L(m)[0]

    k = np.mean(np.where(np.argmax(my_output,axis=1)-np.argmax(n, axis=1)!=0, 1, 0))

    error.append(k*100)

print('error in percent'+ str(error))




