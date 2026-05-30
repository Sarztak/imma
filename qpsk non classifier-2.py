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


K = 4
D = 2
one_class_examples = 100
QPSK = qam(4).reshape((4,))

y = np.random.randint(0, K, size=one_class_examples*K, dtype=int)

X = np.zeros((one_class_examples*K, 2))

for i in range(X.shape[0]):
    sym = QPSK[y[i]]
    in_phase = np.real(sym)
    q_phase = np.imag(sym)
    X[i] = np.c_[in_phase, q_phase]

snr = 2
var = 10 ** (-snr / 5)
X += var * np.random.randn(X.shape[0], X.shape[1])
num_examples = X.shape[0]
mu_X = np.sum(X, axis=0) / num_examples
var_X = np.sum((X - mu_X) ** 2, axis=0) / num_examples
X = (X - mu_X) / np.sqrt(var_X)

H = 300
reg = 1e-3
step_size = 1
W = 0.01 * np.random.randn(D, H)
B = np.zeros((1, H))
W2 = 0.01 * np.random.randn(H, K)
B2 = np.zeros((1, K))

y.reshape((len(y),))

for i in range(5000):
    hidden = np.maximum(0, np.dot(X, W) + B)
    score = np.dot(hidden, W2) + B2
    exp_prob = np.exp(score)
    prob = exp_prob / np.sum(exp_prob, axis=1, keepdims=True)
    loss = - np.log(prob[range(num_examples), y])

    data_loss = np.sum(loss) / num_examples
    reg_loss = 0.5 * reg * (np.sum(W * W) + np.sum(W2 * W2))
    avg_loss = data_loss + reg_loss
    if i % 100 == 0:
        print("iterations %d loss %.4f" % (i, avg_loss))
    dscore = prob
    dscore[range(num_examples), y] -= 1
    dhidden = np.dot(dscore, W2.T)
    dhidden[hidden <= 0] = 0

    dW2 = np.dot(hidden.T, dscore) / num_examples
    dB2 = np.sum(dscore, axis=0, keepdims=True) / num_examples
    dW = np.dot(X.T, dhidden) / num_examples
    dB = np.sum(dhidden, axis=0, keepdims=True) / num_examples

    dW2 += reg * W2
    dW += reg * W

    W2 -= step_size * dW2
    B2 -= step_size * dB2
    W -= step_size * dW
    B -= step_size * dB

score = np.dot(X, W) + B
predicted_class = np.argmax(score, axis=1)
accuracy = np.sum(predicted_class == y) / num_examples
print("accuracy %.4f" % accuracy)
