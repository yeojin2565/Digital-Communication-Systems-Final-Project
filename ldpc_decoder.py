# ldpc_decode()
import numpy as np
from ldpc_matrix import H, m, n, k

check_neighbors = [
    np.where(H[i] == 1)[0]
    for i in range(m)
]

def channel_llr(y, sigma2):
    """
    LLR 계산 함수(0보다 크면 0, 아니면 1로 추정)
    :param y: 수신 신호(576, 1)
    :param sigma2: Noise Variation
    :return: q.flatten() (576,)
    """
    q = 2 * y / sigma2

    return q.flatten()

def initialize_message(q):
    """
    Variable Node, Check Node 초기화 함수
    :param q: LLR(576,)
    :return: Q(288, 576), R(288, 576)
    """
    Q = H * q   # LLR
    R = np.zeros((m, n))

    return Q, R

def check_node_update(Q, R):
    """
    Check node를 업데이트하는 함수(최적화 전)
    :param Q: LLR(288, 576)
    :param R: tanh로 구하는 값 (288, 576)
    :return: R
    """
    for i in range(m): # i: check node index
        neighbors = check_neighbors[i]
        buffer    = np.tanh(Q[i] / 2) # 각 행 마다 순환 돌면서 계산

        for j in neighbors:
            others  = neighbors[neighbors != j]
            product = np.prod(buffer[others])
            product = np.clip(
                product, -1 + 1e-12, 1 - 1e-12
            )
            R[i, j] = 2 * np.arctanh(product)

    return R

# def check_node_update(Q, R):
#     """
#     Check Node Update (Optimized)
#     :param Q: Variable-to-Check LLR messages (288, 576)
#     :param R: Check-to-Variable LLR messages (288, 576)
#     :return: Updated R
#     """
#     for i in range(m):
#         neighbors = check_neighbors[i]
#
#         # 연결된 노드에 대해서만 tanh 계산
#         buffer = np.tanh(Q[i, neighbors] / 2)
#
#         # buffer를 행 방향으로 복제
#         d_c = len(neighbors)
#         T = np.tile(buffer, (d_c, 1))
#
#         # 자기 자신을 곱셈에서 제외
#         np.fill_diagonal(T, 1)
#
#         # 각 행의 곱 계산
#         product = np.prod(T, axis=1)
#
#         # 수치적 오류 방지
#         product = np.clip(product, -1 + 1e-12, 1 - 1e-12)
#
#         # 연결된 노드의 R을 한 번에 업데이트
#         R[i, neighbors] = 2 * np.arctanh(product)
#
#     return R

def variable_node_update(Q, R, q):
    """최적화 전"""

    for j in range(n):
        neighbors = np.where(H[:, j] == 1)[0]

        for i in neighbors:
            others = neighbors[neighbors != i]
            Q[i, j] = q[j] + np.sum(R[others, j])

    return Q

# def veriable_node_update(Q, R, q):
#     """최적화 후"""
#     L = q + np.sum(R, axis=0)
#     Q = (L - R) * H
#
#     return Q

def hard_decision(R, q):
    L = q + np.sum(R, axis=0)
    x_hat = np.where(L > 0, 0, 1)

    return x_hat.reshape(-1, 1)

def ldpc_decode(y, sigma2, max_iter=50):
    q = channel_llr(y, sigma2)
    Q, R = initialize_message(q)
    x_hat = hard_decision(R, q)

    for iteration in range(max_iter):
        R = check_node_update(Q, R)
        Q = variable_node_update(Q, R, q)
        x_hat = hard_decision(R, q)

        syndrome = (H @ x_hat) % 2

        if np.all(syndrome == 0):
            break

    u_hat = x_hat[:k]

    return u_hat