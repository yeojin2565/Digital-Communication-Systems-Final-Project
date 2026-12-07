# bpsk_modulate(), awgn()
import numpy as np

def bpsk_modulate(x):
    """
    비트 값 {0, 1}을 BPSK {-1, 1}로 변환
    :param x: 0 or 1 (shape: (576, 1))
    :return: -1 or 1
    """
    s = np.where(x == 0, 1, -1)
    return s

def noise_variance(EbN0_dB, Rc): # (39p)
    """
    N ~ (0, sigma^2)에서 sigma^2 역산
    :param EbN0_dB: SNR
    :param Rc: Code rate
    :return: sigma^2
    """
    EbN0 = 10 ** (EbN0_dB / 10)

    sigma2 = 1 / (2 * Rc * EbN0)

    return sigma2

def awgn_channel(s, EbN0_dB, Rc):
    """
    y = s + w를 구하는 함수
    :param s: BPSK symbol(-1 or 1)
    :param EbN0_dB: SNR
    :param Rc: Code rate
    :return: Received noisy symbols y, sigma2
    """
    sigma2 = noise_variance(EbN0_dB, Rc)

    w = np.random.normal(
        loc=0,
        scale=np.sqrt(sigma2), # 표준편차
        size=s.shape
    )

    y = s + w

    return y, sigma2