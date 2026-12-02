"""RawBoost augmentation adapted from TakHemlata/RawBoost-antispoofing.

Source: https://github.com/TakHemlata/RawBoost-antispoofing
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal


def randRange(x1, x2, integer):
    y = np.random.uniform(low=x1, high=x2, size=(1,))
    if integer:
        y = int(y)
    return y


def normWav(x, always):
    if always:
        x = x / np.amax(abs(x))
    elif np.amax(abs(x)) > 1:
        x = x / np.amax(abs(x))
    return x


def genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs):
    b = 1
    for i in range(0, nBands):
        fc = randRange(minF, maxF, 0)
        bw = randRange(minBW, maxBW, 0)
        c = randRange(minCoeff, maxCoeff, 1)

        if c / 2 == int(c / 2):
            c = c + 1
        f1 = fc - bw / 2
        f2 = fc + bw / 2
        if f1 <= 0:
            f1 = 1 / 1000
        if f2 >= fs / 2:
            f2 = fs / 2 - 1 / 1000
        b = np.convolve(signal.firwin(c, [float(f1), float(f2)], window="hamming", fs=fs), b)

    G = randRange(minG, maxG, 0)
    _, h = signal.freqz(b, 1, fs=fs)
    b = pow(10, G / 20) * b / np.amax(abs(h))
    return b


def filterFIR(x, b):
    N = b.shape[0] + 1
    xpad = np.pad(x, (0, N), "constant")
    y = signal.lfilter(b, 1, xpad)
    y = y[int(N / 2) : int(y.shape[0] - N / 2)]

    # --- Ensure same length as input ---
    if len(y) > len(x):
        y = y[: len(x)]  # crop
    elif len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)), "constant")  # pad

    return y


def LnL_convolutive_noise(
    x,
    N_f,
    nBands,
    minF,
    maxF,
    minBW,
    maxBW,
    minCoeff,
    maxCoeff,
    minG,
    maxG,
    minBiasLinNonLin,
    maxBiasLinNonLin,
    fs,
):
    # Ensure input is always 2D (batch=1, samples)
    if x.ndim == 1:
        x = x[np.newaxis, :]

    y = np.zeros_like(x)

    for i in range(N_f):
        if i == 1:
            minG = minG - minBiasLinNonLin
            maxG = maxG - minBiasLinNonLin

        b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)

        y_out = filterFIR(np.power(x, (i + 1)), b)

        # --- enforce same time length (axis=1) ---
        if y_out.shape[1] > x.shape[1]:
            y_out = y_out[:, : x.shape[1]]
        elif y_out.shape[1] < x.shape[1]:
            y_out = np.pad(y_out, ((0, 0), (0, x.shape[1] - y_out.shape[1])), "constant")

        y = y + y_out

    # Normalize
    y = y - np.mean(y)
    y = normWav(y, 0)
    return y


# Impulsive signal dependent noise
def ISD_additive_noise(x, P, g_sd):
    if x.ndim == 1:
        x = x[np.newaxis, :]

    x_len = x.shape[1]
    y = np.copy(x)

    n = int(np.round(x_len * P))
    p = np.random.permutation(x_len)[:n]
    f_r = ((2 * np.random.rand(n)) - 1) * ((2 * np.random.rand(n)) - 1)

    r = g_sd * x[0, p] * f_r
    y[0, p] = x[0, p] + r

    y = normWav(y, 0)
    return y


# Stationary signal independent noise


def SSI_additive_noise(
    x,
    SNRmin,
    SNRmax,
    nBands,
    minF,
    maxF,
    minBW,
    maxBW,
    minCoeff,
    maxCoeff,
    minG,
    maxG,
    fs,
):
    noise = np.random.normal(0, 1, x.shape[0])
    b = genNotchCoeffs(nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG, fs)
    noise = filterFIR(noise, b)
    noise = normWav(noise, 1)
    SNR = randRange(SNRmin, SNRmax, 0)
    noise = noise / np.linalg.norm(noise, 2) * np.linalg.norm(x, 2) / 10.0 ** (0.05 * SNR)
    x = x + noise
    return x


@dataclass
class Args:
    N_f: int = 5
    nBands: int = 5
    minF: int = 20
    maxF: int = 8000
    minBW: int = 100
    maxBW: int = 1000
    minCoeff: int = 10
    maxCoeff: int = 100
    minG: int = 0
    maxG: int = 0
    minBiasLinNonLin: int = 5
    maxBiasLinNonLin: int = 20
    P: int = 0.1
    g_sd: int = 2
    SNRmin: int = 10
    SNRmax: int = 40


args = Args()


def apply_augmentation(waveform, sr: int, algorithm: str):
    match algorithm:
        case "rawboost_1":
            # Data process by Convolutive noise (1st algo)
            feature = LnL_convolutive_noise(
                waveform,
                args.N_f,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                args.minBiasLinNonLin,
                args.maxBiasLinNonLin,
                sr,
            )

        case "rawboost_2":
            feature = ISD_additive_noise(waveform, args.P, args.g_sd)

        case "rawboost_3":
            feature = SSI_additive_noise(
                waveform,
                args.SNRmin,
                args.SNRmax,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                sr,
            )

        case "rawboost_4":
            # Data process by all 3 algo. together in series (1+2+3)
            feature = LnL_convolutive_noise(
                waveform,
                args.N_f,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                args.minBiasLinNonLin,
                args.maxBiasLinNonLin,
                sr,
            )
            feature = ISD_additive_noise(waveform, args.P, args.g_sd)
            feature = SSI_additive_noise(
                feature,
                args.SNRmin,
                args.SNRmax,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                sr,
            )

        case "rawboost_5":
            # Data process by 1st two algo. together in series (1+2)
            feature = LnL_convolutive_noise(
                waveform,
                args.N_f,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                args.minBiasLinNonLin,
                args.maxBiasLinNonLin,
                sr,
            )
            feature = ISD_additive_noise(feature, args.P, args.g_sd)

        case "rawboost_6":
            # Data process by 1st and 3rd algo. together in series (1+3)
            feature = LnL_convolutive_noise(
                waveform,
                args.N_f,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                args.minBiasLinNonLin,
                args.maxBiasLinNonLin,
                sr,
            )
            feature = SSI_additive_noise(
                feature,
                args.SNRmin,
                args.SNRmax,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                sr,
            )
        case "rawboost_7":
            # Data process by 2nd and 3rd algo. together in series (2+3)
            feature = ISD_additive_noise(waveform, args.P, args.g_sd)
            feature = SSI_additive_noise(
                feature,
                args.SNRmin,
                args.SNRmax,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                sr,
            )
        case "rawboost_8":
            # Data process by 1st two algo. together in Parallel (1||2)
            feature1 = LnL_convolutive_noise(
                waveform,
                args.N_f,
                args.nBands,
                args.minF,
                args.maxF,
                args.minBW,
                args.maxBW,
                args.minCoeff,
                args.maxCoeff,
                args.minG,
                args.maxG,
                args.minBiasLinNonLin,
                args.maxBiasLinNonLin,
                sr,
            )
            feature2 = ISD_additive_noise(waveform, args.P, args.g_sd)

            feature_para = feature1 + feature2
            feature = normWav(feature_para, 0)  # normalized resultant waveform
        case _:
            # original data without Rawboost processing
            feature = waveform

    return feature
