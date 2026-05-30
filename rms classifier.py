import numpy as np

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
x = np.c_[x1, x2, x3, x4].reshape((4, 25))
y = np.c_[y1, y2].reshape((2, 25))
w = 0.1 * np.random.rand(4, 10)
h = 0.1*np.random.rand(10,2)
a = np.zeros((10, 1))
b = np.zeros((2,1))
step_size = 0.005

for i in range(500):
    hidden = (np.dot(w.T, x) + a)
    z = np.dot(h.T, hidden) + b
    loss = np.mean((y - z) ** 2, axis=1)

    dloss = z - y
    dhidden = np.dot(h, dloss)
    dh = np.dot(hidden, dloss.T) / 25
    db = np.mean(dloss, axis=1).reshape((2, 1))
    dw = np.dot(x,dhidden.T)/25

    da =np.mean(dhidden, axis=1).reshape((10, 1))
    h -= step_size * dh
    b -= step_size * db
    w -= step_size*dw
    a -= step_size*da
    if i % 100 == 0:
        print(np.mean(loss))


