# 2. LDPC Encoder
# A, B, C, D, E, T 분리 및 패리티 계산
# ldpc_encode(u)

import numpy as np
from ldpc_matrix import H, m, n, k, z

# ----- H Partitioning(9p) -----
A = H[:m-z, :k]
B = H[:m-z, k:k+z]
T = H[:m-z, k+z:]
C = H[m-z:, :k]
D = H[m-z:, k:k+z]
E = H[m-z:, k+z:]

T_inv = np.round(np.linalg.inv(T)).astype(int) % 2
F = (E @ T_inv @ A + C) % 2

# u = np.random.randint(0, 2, size=(k, 1))  # random

def ldpc_encode(u):
    """
    LDPC encoding a vector u
    :param u: information vector(288 bits)
    :return: encoded vector(576 bits)
    """

    # First parity bits
    p1 = (F @ u) % 2

    # Second parity bits
    a = (A @ u) % 2
    d = (B @ p1) % 2
    p2 = (T_inv @ ((a + d) % 2)) % 2

    # Codeword generation
    x = np.vstack([u, p1, p2])

    return x

# --------- test code ---------
# if __name__ == "__main__":
#
#     for _ in range(100):
#         u = np.random.randint(0, 2, size=(k, 1))
#         x = ldpc_encode(u)
#
#         assert np.all((H @ x) % 2 == 0)
#         assert np.array_equal(x[:k], u)
#
#     print("All 100 encoding tests passed.")
