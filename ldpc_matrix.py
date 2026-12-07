# 1. H Matrix Generation
# 802.16e Base Matrix 정의
# generate_H()

import numpy as np

# ---- Simulation Parameters(18p) ----
n  = 576             # Codeword length
Rc = 1/2             # Code rate
k  = int(n * Rc)     # Number of information bits
m  = n - k           # Number of parity bits
z0 = 96              # Reference expansion factor (6p)
z  = n // 24         # Expansion factor (default: 24)

print("n:", n, "k:", k, "m:", m, "z:", z)


# ------ Define Base Matrix(7p) -------
H_bm = np.loadtxt("H_bm.txt", dtype=int)
# print("H_bm:\n", H_bm)
# print("H_bm shape:", H_bm.shape)


# --------- Scaling of Shift Values (6p) ----------
H_b = H_bm.copy()

for i in range(H_bm.shape[0]):
    for j in range(H_bm.shape[1]):
        if H_bm[i, j] > 0:
            H_b[i, j] = H_bm[i, j] * z // z0

# print("H_b:\n", H_b)
# print("H_b shape:", H_b.shape)

# ------- Submatrix P_{i,j}(5p) --------
I = np.eye(z, dtype=int)
Z = np.zeros((z, z), dtype=int)

mb, nb = H_b.shape
H = np.zeros((mb*z, nb*z), dtype=int)
# print("H shape:", H.shape)

for i in range(mb):
    for j in range(nb):
        p = H_b[i, j]

        if p == -1:
            P = Z
        else:
            P = np.roll(I, shift=p, axis=1)

        H[i*z:(i+1)*z, j*z:(j+1)*z] = P

print("H:\n", H)
# ----- Plot H Matrix -----
# import matplotlib.pyplot as plt
#
# plt.figure()
# plt.spy(H, markersize=1)
# plt.title("IEEE 802.16e LDPC Parity Check Matrix H")
# plt.xlabel("Variable Node")
# plt.ylabel("Check Node")
# plt.show()