import numpy as np
import matplotlib.pyplot as plt

N = 100
K = 3
D = 2
H = 100
X = np.zeros((N * K, D))
y = np.zeros((N * K,), dtype=int)

for j in range(K):
    ix = range(N * j, N * (j + 1))
    r = np.linspace(0.0, 1, N)
    t = np.linspace(j * 4, (j + 1) * 4, N) + np.random.rand(N) * 0.2
    X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
    y[ix] = j

num_examples = X.shape[0]
W = np.sqrt(2/H)* np.random.rand(D, H)  # the initialization of weights to avoid vanishing and exploding gradients is proper initialization. RElu uses var =  2/no. of layer
W2 = np.sqrt(2/K)* np.random.randn(H, K)
B = np.zeros((1, H))
B2 = np.zeros((1, K))
V_dW = 0
V_dW2 = 0
V_dB = 0
V_dB2 = 0
S_dW = 0
S_dB = 0
S_dW2 = 0
S_dB2 = 0
beta = np.ones((1, H))
lmbd = np.ones((1, H))
step_size = 1
reg = 1e-3
momentum = 0.9
rms_prop = 0.999
keep_prob = 1

for i in range(10000):
    # dropout = np.random.uniform(0, 1, W2.shape) < keep_prob  # dropout regularization , only to be used in very large and very deep neural network that tends to over fit often
    # W2 = dropout*W2

    hidden_layer = np.dot(X, W) + B
    # mean = np.sum(hidden_layer, axis=0, keepdims=True)/num_examples
    # hidden_layer-=mean
    # variance = np.sum(hidden_layer**2, axis=0, keepdims=True)/num_examples
    # hidden_layer_norm = hidden_layer/np.sqrt(variance + 1e-7)  # batch normalization, only to be used for deep nets
    # hidden_layer = lmbd*hidden_layer_norm + beta
    hidden = np.maximum(0, hidden_layer)
    score = np.dot(hidden, W2) + B2
    exp_scores = np.exp(score)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    loss = -np.log(probs[range(num_examples), y])
    data_loss = np.sum(loss) / num_examples
    reg_loss = 0.5 * reg * (np.sum(W2 * W2) + np.sum(W * W))
    avg_loss = data_loss + reg_loss
    if i % 500 == 0:
        print("iteration %d loss %f" % (i, data_loss))

    dscores = probs
    dscores[range(num_examples), y] -= 1
    dscores /= num_examples

    dW2 = np.dot(hidden.T, dscores)
    dW2 += reg * W2
    V_dW2 = (momentum * V_dW2 + (1 - momentum) * dW2)
    # S_dW2 = rms_prop*S_dW2 + (1-rms_prop)*(dW2*dW2)
    dB2 = np.sum(dscores, axis=0, keepdims=True)
    V_dB2 = (momentum * V_dB2 + (1 - momentum) * dB2)
    # S_dB2 = rms_prop*S_dB2 + (1-rms_prop)*(dB2*dB2)
    dhidden = np.dot(dscores, W2.T)
    dhidden[hidden <= 0] = 0

    dW = np.dot(X.T, dhidden)
    dW += reg * W
    V_dW = (momentum*V_dW + (1-momentum)*dW)  # momentum gradient descent
    # S_dW = rms_prop*S_dW + (1-rms_prop)*(dW*dW) # rms prop does not work well and encounters divide by zero problem
    dB = np.sum(dhidden, axis=0, keepdims=True)
    dlmbd = np.sum(dhidden, axis=0, keepdims=True)
    dbeta = np.sum(dhidden, axis=0, keepdims=True)
    V_dB = (momentum * V_dB + (1 - momentum) * dB)
    # S_dB = rms_prop*S_dB + (1-rms_prop)*(dB*dB)
    W -= step_size * V_dW
    B -= step_size * V_dB
    lmbd-=step_size*dlmbd
    beta-=step_size*dbeta
    W2 -= step_size * V_dW2
    B2 -= step_size * V_dB2

hidden = np.maximum(0, np.dot(X, W) + B)
scores = np.dot(hidden, W2) + B2
predicted_class = np.argmax(scores, axis=1)
accuracy = np.sum(predicted_class == y) / num_examples
print("training accuracy: %.4f" % accuracy)

# plotting the learned decision boundary

h = 0.02
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = np.dot(np.maximum(0, np.dot(np.c_[xx.ravel(), yy.ravel()], W) + B), W2) + B2
Z = np.argmax(Z, axis=1)
Z = Z.reshape(xx.shape)
fig = plt.figure()
plt.contourf(xx, yy, Z, alpha=0.8)
plt.scatter(X[:, 0], X[:, 1], c=y, s=40)
plt.xlim(xx.min(), xx.max())
plt.ylim(yy.min(), yy.max())
plt.show()

