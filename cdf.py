from scipy.special import i0
import numpy as np
import matplotlib.pyplot as plt
K_dB = 5
z = np.arange(0.1, 3, 0.001)
Pr = 1
K = 10 ** (K_dB / 10)
pdf = 2 * z * (K + 1) * np.exp(-K - (K + 1) * (z ** 2) / Pr) * \
        i0(2 * z * ((K * (K + 1) / Pr) ** 0.5)) / Pr
cdf = np.zeros(z.shape)
for i in range(0, z.shape[0]):
    cdf[i] = 0.001 * np.sum(pdf[0:i])

x = min(np.absolute(cdf - 0.5))
median = 0.1 + 0.001 * np.argwhere(np.absolute(cdf - 0.5) == x)[0][0]

z = 20 * np.log10(z / median)
plt.plot(z, cdf, 'b')
plt.title('Ricean CDF')
plt.xlabel('power amplitude relative to median level in dB')
plt.ylabel('probability')
plt.legend(['K = 5dB'])
plt.show()

x = np.zeros(1000)
y = np.zeros(1000)
x[0] = 1
y[0] = 4
d = 0.1
h = 0.001

for i in range(999):
    y[i + 1] = y[i] + (3 * (x[i] + 1) - y[i]) * h
    x[i + 1] = x[i] + h

Y = 3 * x + np.exp(1 - x)
plt.plot(x, y)

plt.plot(x, Y)

