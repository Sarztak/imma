from scipy.special import i0
import numpy as np
import matplotlib.pyplot as plt

K_dB = np.array([5,25])
for k in K_dB:
    z = np.arange(0.1, 2, 0.001)
    Pr = 1

    K = 10 ** (k / 10)
    pdf = 2 * z * (K + 1) * np.exp(-K - (K + 1) * (z ** 2) / Pr) * \
          i0(2 * z * ((K * (K + 1) / Pr) ** 0.5)) / Pr

    cdf = np.zeros(z.shape)

    for i in range(0, z.shape[0]):
        cdf[i] = 0.001 * np.sum(pdf[0:i])
    x = min(np.absolute(cdf-0.5))
    median = 0.1 + 0.001 * np.argwhere(np.absolute(cdf-0.5)==x)[0][0]

    z = 20 * np.log10(z / median)

    plt.plot(z, cdf)
plt.title('Ricean CDF')
plt.xlabel('power amplitude relative to median level in dB')
plt.ylabel('probability')
plt.legend(['K = 5dB', 'K = 25dB'])
plt.show()



