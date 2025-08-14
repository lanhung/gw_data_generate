import numpy as np
import matplotlib.pyplot as plt
from pycbc.waveform import get_td_waveform
from pycbc.noise import noise_from_psd
from pycbc.psd import aLIGOZeroDetHighPower
from pycbc.types import TimeSeries

# 1. 模拟 GW 波形（双黑洞为例）
hp, _ = get_td_waveform(approximant="SEOBNRv4_opt",
                        mass1=30, mass2=30,
                        delta_t=1.0/2048, f_lower=20)

# 2. 模拟强透镜效应（点透镜模型简化：幅度调制 + 时间延迟叠加）
def lens_signal(signal, delay=0.01, mu1=1.3, mu2=0.7):
    dt = int(delay / signal.delta_t)
    lensed = mu1 * signal.copy()
    echo = mu2 * signal.copy()
    echo.data = np.roll(echo.data, dt)
    return lensed + echo

lensed_hp = lens_signal(hp, delay=0.01)

# 3. 构造 PSD 并生成噪声背景
duration = lensed_hp.duration
sample_rate = 1 / lensed_hp.delta_t
flen = int(sample_rate * duration // 2 + 1)
psd = aLIGOZeroDetHighPower(flen, lensed_hp.delta_f, lensed_hp.sample_rate)
noise = noise_from_psd(len(lensed_hp), lensed_hp.delta_t, psd, seed=127)

# 4. 注入噪声
noisy_signal = lensed_hp.copy()
noisy_signal.data += noise.data

# 5. 可视化：对比波形和带噪图
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(hp.sample_times, hp, label="Original")
plt.plot(hp.sample_times, lensed_hp, label="Lensed", alpha=0.8)
plt.legend()
plt.title("Original vs Lensed GW Waveform")

plt.subplot(2, 1, 2)
plt.plot(noisy_signal.sample_times, noisy_signal, label="Lensed + Noise")
plt.title("Lensed Signal with Noise")
plt.xlabel("Time (s)")
plt.ylabel("Strain")
plt.tight_layout()
plt.show()
