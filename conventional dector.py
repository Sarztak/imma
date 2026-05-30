import numpy as np
import matplotlib.pyplot as plt

N = 10000  # no of symbols
M = 8  # numbers of antennas
a = np.sqrt(1 / 2)  # the factor for QPSK
QPSK = np.sqrt(1 / 2) * np.asarray((1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j), dtype=complex)
BPSK = np.asarray((-1, 1), dtype=complex)
eight_PSK = np.asarray((1, a + a * 1j, -a + a * 1j, 1j, a - a * 1j, -1j, -1, -a - a * 1j), dtype=complex)
sixteen_psk = np.asarray((-3 + 3j, -3 + 1j, -3 - 3j, -3 - 1j,
                          -1 + 3j, -1 + 1j, -1 - 3j, -1 - 1j,
                          3 + 3j, 3 + 1j, 3 - 3j, 3 - 1j,
                          1 + 3j, 1 + 1j, 1 - 3j, 1 - 1j), dtype=complex)
factor = np.absolute(sixteen_psk)
sixteen_psk = (1 / factor) * sixteen_psk
runs = 1


def detector(snr):
    l = snr.shape[0]
    ber = np.zeros((l,))

    for i in range(0, l):
        k = 0
        for j in range(0, runs):
            r = np.zeros((N, M), dtype=complex)
            for n in range(0, N):
                r[n, np.random.randint(0, M)] = QPSK[np.random.randint(0, QPSK.shape[0])]
            sigma = np.sqrt(1 / 10 ** (snr[i] / 10))
            k += np.mean(np.where((np.argmax(np.absolute(r), axis=1) - np.argmax(
                np.absolute(r * (np.sqrt(1/2) * (np.random.normal(0,1, (N, M)) + 1j * np.random.normal(0,1,(N, M)))) + (
                       sigma) * np.sqrt(1 / 2) * (
                                    np.random.normal(0,1,(N, M))+ 1j * (np.random.normal(0,1,(N, M))))),
                axis=1)) == 0, 0, 1))

        ber[i] = k / runs

    return ber


ser = detector(np.asarray(range(0, 40, 2)))
plt.yscale('log')
plt.plot(np.asarray(range(0, 40, 2)), ser)
plt.show()
print('ser = ' + str(ser))



