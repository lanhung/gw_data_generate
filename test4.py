# -*- coding: utf-8 -*-
"""
用 IMRPhenomD 生成双星并合的引力波形（h_plus, h_cross）
并标注启并( inspiral )、并合( merger )、振铃( ringdown )阶段。
"""

import numpy as np
import matplotlib.pyplot as plt
from pycbc import waveform

def plot_gw_waveform(
    mass1=35.0, mass2=30.0,          # 组分质量 (单位: Msun)
    spin1z=0.0, spin2z=0.0,          # 自旋 z 分量（对齐自旋, [-0.99, 0.99]）
    distance=500.0,                  # 距离 (单位: Mpc)
    inclination=0.0,                 # 轨道倾角 (弧度, 0=face-on)
    f_lower=20.0,                    # 低频截止 (Hz)，与探测器带宽相关
    delta_t=1/4096.0,                # 采样间隔 (s)
    approximant="IMRPhenomD",        # IMR 全阶段模型
    annotate=True                    # 是否标注三个阶段
):
    # 生成时域波形（t=0 附近为幅值峰值~并合时刻）
    hp, hc = waveform.get_td_waveform(
        approximant=approximant,
        mass1=mass1, mass2=mass2,
        spin1z=spin1z, spin2z=spin2z,
        distance=distance,
        inclination=inclination,
        delta_t=delta_t,
        f_lower=f_lower
    )

    # 将时间轴移到以并合峰值为 0 点，方便标注阶段
    # get_td_waveform 已经让末端接近并合峰值，这里再精细找峰
    amp = np.sqrt(hp.numpy()**2 + hc.numpy()**2)
    peak_idx = int(np.argmax(amp))
    t = (np.arange(len(hp)) - peak_idx) * delta_t  # 并合峰值处 t=0

    # 简单地按峰值前后划分阶段；你也可基于 QNM 频率更精细地切分
    # 这里给一个直观可视的分段：峰前较早部分视作启并，峰前最后 ~20ms 视作临近并合，
    # 峰后 ~40ms 视作振铃（可按需要调整）
    merger_window = 0.02   # 20 ms
    ringdown_window = 0.04 # 40 ms
    t_merger_start = -merger_window
    t_ringdown_end = ringdown_window

    # 作图
    plt.figure(figsize=(11, 5))
    plt.plot(t, hp.numpy(), lw=1.0, label=r"$h_{+}$")
    plt.plot(t, hc.numpy(), lw=1.0, label=r"$h_{\times}$", alpha=0.8)

    if annotate:
        # 阶段着色
        ymin, ymax = plt.ylim()
        # 启并：t < t_merger_start
        plt.axvspan(t[0], t_merger_start, alpha=0.08, label="Inspiral")
        # 并合：t_merger_start 到 0（峰值）
        plt.axvspan(t_merger_start, 0.0, alpha=0.12, label="Merger")
        # 振铃：0 到 t_ringdown_end
        plt.axvspan(0.0, t_ringdown_end, alpha=0.08, label="Ringdown")
        # 标注峰值
        plt.axvline(0.0, ls="--", lw=1.2, color="k", alpha=0.6)
        plt.text(0.001, 0.9*ymax, "peak / merger", fontsize=9)

    plt.title(f"IMR waveform ({approximant})  |  m1={mass1} Msun, m2={mass2} Msun, "
              f"spin1z={spin1z}, spin2z={spin2z}, d={distance} Mpc, i={inclination} rad\n"
              f"f_lower={f_lower} Hz, fs={1/delta_t:.0f} Hz")
    plt.xlabel("Time relative to peak (s)")
    plt.ylabel("Strain")
    plt.legend(loc="upper right")
    plt.grid(True, lw=0.3, alpha=0.5)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 示例：偏高质量的双黑洞，便于在音频带宽内看到完整 IMR 结构
    plot_gw_waveform(
        mass1=36, mass2=29,
        spin1z=0.0, spin2z=0.0,
        distance=400,           # Mpc
        inclination=0.3,        # 适当倾角可看到两极化差异
        f_lower=20.0,
        delta_t=1/4096.0,
        approximant="IMRPhenomD",
        annotate=True
    )