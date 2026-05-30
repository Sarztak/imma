import numpy as np
import matplotlib.pyplot as plt


def pam(M):
    y = np.arange(-M + 1, M, 2)
    return y


'''building rectangular QAM using PAM'''


def qam(M):
    if np.log2(M) % 2 == 0:
        L = int(M ** 0.5)
        dim = (L, L)
        z = np.zeros(dim, dtype=complex)
        y = pam(L)
        for i in range(0, L):
            for j in range(0, L):
                z[i][j] = y[i] + y[j] * 1j
        return z
    else:
        K = 2 ** int(np.log2(M) // 2)
        L = 2 ** int(np.log2(M) - np.log2(M) // 2)
        dim = (K, L)
        z = np.zeros(dim, dtype=complex)
        x = pam(K)
        y = pam(L)
        for i in range(0, K):
            for j in range(0, L):
                z[i][j] = x[i] + y[j] * 1j
        return z


M = 16
E_avg = 2/3*(M-1)
QPSK = qam(M).reshape((M,))/np.sqrt(E_avg)
K = M
D = 2
X = np.zeros((100 * K, D))
y = np.random.randint(0, M, size=100 * K, dtype=int)
for i in range(100 * K):
    sym = QPSK[y[i]]
    in_phase = (np.real(sym))
    q_phase = (np.imag(sym))
    X[i] = np.c_[in_phase, q_phase]

snr = 5
var = 10 ** (-snr / 5)
X += var * np.random.randn(X.shape[0], X.shape[1])

plt.scatter(X[:, 0], X[:, 1], c=y, s=40)
plt.show()

reg = 1e-3
step_size = 1
num_examples = X.shape[0]
W = 0.01 * np.random.randn(D, K)
B = np.zeros((1, K))

y.reshape((100 * K,))

for i in range(10000):

    score = np.dot(X, W) + B
    exp_prob = np.exp(score)
    prob = exp_prob / np.sum(exp_prob, axis=1, keepdims=True)
    loss = - np.log(prob[range(num_examples), y])

    data_loss = np.sum(loss) / num_examples
    reg_loss = 0.5 * reg * (np.sum(W * W))
    avg_loss = data_loss + reg_loss
    if i % 1000 == 0:
        print("iterations %d loss %.4f" % (i, avg_loss))
    dscore = prob
    dscore[range(num_examples), y] -= 1

    dW = np.dot(X.T, dscore) / num_examples
    dB = np.sum(dscore, axis=0, keepdims=True) / num_examples

    dW += reg * W

    W -= step_size * dW
    B -= step_size * dB

score = np.dot(X, W) + B
predicted_class = np.argmax(score, axis=1)
accuracy = np.sum(predicted_class == y) / num_examples
print("accuracy %.4f" % accuracy)

# plotting the learned decision boundary

h = 0.02
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = np.dot(np.c_[xx.ravel(), yy.ravel()], W) + B
Z = np.argmax(Z, axis=1)
Z = Z.reshape(xx.shape)
fig = plt.figure()
plt.contourf(xx, yy, Z, alpha=0.8)
plt.scatter(X[:, 0], X[:, 1], c=y, s=40)
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.show()

