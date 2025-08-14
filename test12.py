# -*- coding: utf-8 -*-
"""
端到端流程（每组一张图）：
1) 原始未透镜 BBH 波形 (hp, hc)
2) 频域物理透镜化 -> 两张像的两条波形 (min / saddle)，并计算时间延迟 Δt
3) 注入 ET-D 形状 colored 噪声（“原始数据”）
4) 白化并作图
保存：run_k.png, k=1..10
"""

import numpy as np
import matplotlib.pyplot as plt

from pycbc import waveform
from pycbc.filter import highpass_fir, lowpass_fir
from pycbc.types import TimeSeries, FrequencySeries
from pycbc.noise import noise_from_psd

# 兼容不同版本的 PSD 工厂函数
try:
    from pycbc.psd import from_string as psd_from_string
except Exception:
    from pycbc.psd.analytical import from_string as psd_from_string

# ------------------ 常量与简化宇宙学 ------------------
C_KMS = 299792.458     # 光速 km/s
H0 = 67.74             # H0 km/s/Mpc
OMEGA_M = 0.308
OMEGA_L = 1.0 - OMEGA_M

def Ez(z):
    return np.sqrt(OMEGA_M * (1+z)**3 + OMEGA_L)

def comoving_distance(z, n=2048):
    """ 共动距离 Dc(z) [Mpc]（数值积分） """
    if z == 0.0:
        return 0.0
    zs = np.linspace(0.0, z, n)
    integrand = 1.0 / Ez(zs)
    Dc = (C_KMS / H0) * np.trapezoid(integrand, zs)  # 用 trapezoid 避免 trapz 警告
    return Dc

def angular_diameter_distance(z1, z2=None):
    """ 角径距离 [Mpc]；若给 z2 则返回 D_A(z1,z2) """
    if z2 is None:
        if z1 == 0.0:
            return 0.0
        return comoving_distance(z1) / (1+z1)
    if z2 <= z1:
        return 0.0
    Dc1 = comoving_distance(z1)
    Dc2 = comoving_distance(z2)
    return (Dc2 - Dc1) / (1+z2)

def z_from_luminosity_distance(dL_mpc, it=50):
    """ 光度距离反解红移（简单二分） """
    z_low, z_high = 0.0, 5.0
    for _ in range(it):
        z_mid = 0.5*(z_low+z_high)
        dL_mid = (1+z_mid)*comoving_distance(z_mid)
        if dL_mid < dL_mpc:
            z_low = z_mid
        else:
            z_high = z_mid
    return 0.5*(z_low+z_high)

# ------------------ 采样分布 ------------------
def sample_bbh_params():
    """ 按设定采样 BBH 参数 """
    # 质量：Uniform [6,70] Msun
    m1 = np.random.uniform(6, 70)
    m2 = np.random.uniform(6, 70)
    # 自旋大小 Uniform[0,0.99] + 倾角正弦分布 -> 取 z 分量
    a1 = np.random.uniform(0, 0.99)
    a2 = np.random.uniform(0, 0.99)
    tilt1 = np.arccos(1 - 2*np.random.rand())
    tilt2 = np.arccos(1 - 2*np.random.rand())
    s1z = a1 * np.cos(tilt1)
    s2z = a2 * np.cos(tilt2)
    # 距离：近似“共动体积均匀”
    dmin, dmax = 44.64, 15924.57  # Mpc
    u = np.random.rand()
    distance = ((u * (dmax**3 - dmin**3)) + dmin**3) ** (1/3)
    # 观测倾角：正弦分布
    inclination = np.arccos(1 - 2*np.random.rand())
    return m1, m2, s1z, s2z, distance, inclination

def sample_sis_params(distance_mpc, force_double=True):
    """ 采样 SIS；若 force_double=True 则尽量强制 y<1 产生双像 """
    z_s = z_from_luminosity_distance(distance_mpc)
    z_l = 0.5 * z_s
    sigma_v = np.random.uniform(200.0, 300.0)  # km/s
    # 目标：y = beta/theta_E < 1 -> 双像
    for _ in range(20):
        sgnx = -1 if np.random.rand() < 0.5 else 1
        sgny = -1 if np.random.rand() < 0.5 else 1
        beta_x = sgnx * np.random.uniform(0.05, 0.2)  # arcsec
        beta_y = sgny * np.random.uniform(0.05, 0.2)  # arcsec
        if not force_double:
            break
        thetaE = theta_E_sis(z_l, z_s, sigma_v)
        if thetaE <= 0:
            continue
        beta = np.deg2rad(np.hypot(beta_x, beta_y) / 3600.0)
        y = beta / thetaE
        if y < 1.0:
            break
    return z_l, z_s, sigma_v, beta_x, beta_y

# ------------------ SIS 透镜：θ_E 与像/时延 ------------------
def theta_E_sis(z_l, z_s, sigma_v):
    """ θ_E [rad] = 4π (σ_v^2/c^2) (D_ds / D_s) """
    if z_s <= z_l or z_s == 0.0:
        return 0.0
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    return 4.0*np.pi * (sigma_v / C_KMS)**2 * (D_ds / D_s)

def sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec):
    """
    返回像列表 [(mu_signed, dt_sec, n), ...]
    n: Morse 指数（极小像 n=0；鞍点像 n=1）
    """
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    if D_d == 0 or D_s == 0 or D_ds == 0:
        return [(1.0, 0.0, 0)]

    thetaE = theta_E_sis(z_l, z_s, sigma_v)
    if thetaE <= 0:
        return [(1.0, 0.0, 0)]

    beta = np.deg2rad(beta_arcsec / 3600.0)
    y = beta / thetaE

    # 单像情形
    if y >= 1.0:
        mu = 1.0 + 1.0/y
        return [(mu, 0.0, 0)]

    # 双像：时间延迟尺度 Δt0 = (1+z_l) / c * (D_d D_s / D_ds) * θ_E^2
    # 单位换算：D[*] 用 Mpc, c 用 km/s -> 需要乘 Mpc->km
    Mpc_to_km = 3.08567758e19
    Dt0_sec = (1.0 + z_l) * (D_d * D_s / D_ds) * (thetaE**2) * (Mpc_to_km / C_KMS)
    delta_t = float(Dt0_sec * (2.0 * y))  # 鞍点相对极小像延迟（秒）

    mu_plus  = 1.0 + 1.0/y    # 极小像（正）
    mu_minus = 1.0 - 1.0/y    # 鞍点像（负）
    return [(mu_plus, 0.0, 0), (mu_minus, delta_t, 1)]

# ------------------ 元信息携带：确保 delta_t 与 epoch 继承 ------------------
def _carry_meta(dst_ts: TimeSeries, src_ts: TimeSeries):
    """把 src_ts 的 delta_t 和 epoch 复制给 dst_ts"""
    dst_ts._delta_t = src_ts.delta_t
    dst_ts._epoch = src_ts._epoch
    return dst_ts

# ------------------ 频域透镜化（两种） ------------------
def lens_single_image(ts: TimeSeries, mu_signed: float, dt_sec: float, morse_n: int):
    """ 对单个像在频域施加放大与相位 -> 回时域（继承 epoch） """
    Hf = ts.to_frequencyseries()
    freqs = Hf.sample_frequencies.numpy()
    amp = np.sqrt(abs(mu_signed))
    morse_phase = -np.pi * morse_n / 2.0
    phase = 2.0 * np.pi * freqs * dt_sec + morse_phase
    phase[0] = morse_phase
    F = amp * np.exp(1j * phase)
    Hf_img = Hf * F
    ht_img = Hf_img.to_timeseries()
    return _carry_meta(ht_img, ts)

def lens_sum(ts: TimeSeries, images):
    """ 多像叠加后的总信号（频域相加；回时域后继承 epoch） """
    Hf = ts.to_frequencyseries()
    freqs = Hf.sample_frequencies.numpy()
    F = np.zeros_like(freqs, dtype=np.complex128)
    for mu_signed, dt, n in images:
        amp = np.sqrt(abs(mu_signed))
        morse_phase = -np.pi * n / 2.0
        phase = 2.0 * np.pi * freqs * dt + morse_phase
        phase[0] = morse_phase
        F += amp * np.exp(1j * phase)
    F[0] = np.sum([np.sqrt(abs(mu)) * np.exp(-1j*np.pi*n/2) for (mu, _, n) in images])
    Hf_l = Hf * F
    ht_l = Hf_l.to_timeseries()
    return _carry_meta(ht_l, ts)

# ------------------ 带限/构建 PSD/白化 ------------------
def bandlimit(h: TimeSeries, f_low=20.0, f_high=2048.0):
    """ 用 FIR 高/低通将波形限制在 [f_low, f_high) """
    fs = 1.0 / h.delta_t
    nyq = 0.5 * fs
    f_low = max(0.1, float(f_low))
    f_high_eff = min(float(f_high), 0.98*nyq)
    if f_low >= f_high_eff:
        f_low = 0.5 * f_high_eff
    order = int(2 * fs)  # ~2 秒的滤波器长度
    order = max(256, order)
    h = highpass_fir(h, f_low, order)
    h = lowpass_fir(h, f_high_eff, order)
    return h

PSD_NAME = 'EinsteinTelescopeP1600143'

def build_et_psd(n_samples: int, delta_t: float, f_low=20.0):
    """ 生成 ET-D 的 PSD（FrequencySeries） """
    duration = n_samples * delta_t
    df = 1.0 / duration
    flen = n_samples // 2 + 1
    psd = psd_from_string(PSD_NAME, flen, df, f_low)
    return psd

def whiten_by_psd(ts: TimeSeries, psd: FrequencySeries, f_low=20.0):
    """ 按给定 PSD 白化（单边 PSD），保持 epoch """
    hf = ts.to_frequencyseries()
    if len(psd) != len(hf) or abs(psd.delta_f - hf.delta_f) > 1e-12:
        psd = psd_from_string(PSD_NAME, len(hf), hf.delta_f, f_low)
    # 截掉低频
    kmin = int(np.floor(f_low / hf.delta_f))
    hf.data[:kmin] = 0
    white_hf = hf / (psd ** 0.5)
    white_ts = white_hf.to_timeseries()
    _carry_meta(white_ts, ts)        # 继承 epoch
    # 轻微高通稳定
    white_ts = highpass_fir(white_ts, f_low, int(max(256, 2/ts.delta_t)))
    return white_ts

# ------------------ 绘图 ------------------
def plot_imr_with_shading(ax, t, hp, hc, title):
    """ IMR 阶段着色（峰前 20ms / 峰后 40ms） """
    amp = np.sqrt(hp**2 + hc**2)
    peak_idx = int(np.argmax(amp))
    dt = t[1] - t[0]
    t_rel = (np.arange(len(hp)) - peak_idx) * dt

    merger_window = 0.02
    ringdown_window = 0.04
    t_merger_start = -merger_window
    t_ringdown_end = ringdown_window

    ax.plot(t_rel, hp, lw=1.0, label=r"$h_{+}$")
    ax.plot(t_rel, hc, lw=1.0, label=r"$h_{\times}$", alpha=0.85)
    ax.axvspan(t_rel[0], t_merger_start, alpha=0.08, label="Inspiral")
    ax.axvspan(t_merger_start, 0.0, alpha=0.12, label="Merger")
    ax.axvspan(0.0, t_ringdown_end, alpha=0.08, label="Ringdown")
    ax.axvline(0.0, ls="--", lw=1.0, color="k", alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("Time relative to peak (s)")
    ax.set_ylabel("Strain")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)

# ------------------ 单次模拟并作图 ------------------
def simulate_once(
        f_lower=20.0, fs=4096.0, approximant="IMRPhenomD",
        seed=None, save_path=None
):
    if seed is not None:
        np.random.seed(seed)

    # 1) 采样 BBH 并生成未透镜波形
    m1, m2, s1z, s2z, d_mpc, inc = sample_bbh_params()
    hp, hc = waveform.get_td_waveform(
        approximant=approximant,
        mass1=m1, mass2=m2,
        spin1z=s1z, spin2z=s2z,
        distance=d_mpc,
        inclination=inc,
        delta_t=1.0/fs,
        f_lower=f_lower
    )
    # 带限
    hp_u = bandlimit(hp, f_low=f_lower)
    hc_u = bandlimit(hc, f_low=f_lower)
    n_samples = len(hp_u)
    delta_t = hp_u.delta_t
    t = np.arange(n_samples) * delta_t

    # 2) 采样 SIS，得到两张像（尽量强制双像）
    z_l, z_s, sigma_v, beta_x, beta_y = sample_sis_params(d_mpc, force_double=True)
    beta_arcsec = float(np.hypot(beta_x, beta_y))
    images = sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec)
    if len(images) == 1:
        images = [images[0], (0.0, 0.0, 0)]  # 第二像为空波形

    # 分别生成两张像（hp/hc 各自处理）
    hp_img0 = lens_single_image(hp_u, images[0][0], images[0][1], images[0][2])
    hp_img1 = lens_single_image(hp_u, images[1][0], images[1][1], images[1][2])
    hc_img0 = lens_single_image(hc_u, images[0][0], images[0][1], images[0][2])
    hc_img1 = lens_single_image(hc_u, images[1][0], images[1][1], images[1][2])

    # 合成总的透镜信号（两像叠加）
    hp_l = lens_sum(hp_u, images)
    hc_l = lens_sum(hc_u, images)
    hp_l = bandlimit(hp_l, f_low=f_lower)
    hc_l = bandlimit(hc_l, f_low=f_lower)

    # 两像时间延迟（以鞍点相对极小像）
    dt_sec = abs(images[1][1] - images[0][1])

    # 3) 生成 ET-D “原始数据”（colored 噪声）并注入“透镜合成信号”
    psd = build_et_psd(n_samples, delta_t, f_low=f_lower)
    noise = noise_from_psd(n_samples, delta_t, psd, seed=np.random.randint(1, 2**31-1))
    # ★ 关键：让噪声的 epoch 与信号一致，避免 different epoch 错误
    noise._epoch = hp_u._epoch

    sig_unlensed = hp_u.copy()
    sig_lensed   = hp_l.copy()

    data_unlensed = noise + sig_unlensed
    data_lensed   = noise + sig_lensed

    # 4) 白化（保持 epoch）
    data_unlensed_white = whiten_by_psd(data_unlensed, psd, f_low=f_lower)
    data_lensed_white   = whiten_by_psd(data_lensed,   psd, f_low=f_lower)

    # 可选：打印确认 epoch 一致
    # print("epoch check | hp_u:", hp_u.start_time, "hp_l:", hp_l.start_time,
    #       "noise:", noise.start_time, "data:", data_lensed.start_time)

    # ------------------ 画图：4 行 ------------------
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=False)

    # Row 1: 未透镜 hp,hc + IMR 标注
    title1 = (f"Unlensed  |  IMRPhenomD  m1={m1:.1f}, m2={m2:.1f} Msun; "
              f"spin1z={s1z:.2f}, spin2z={s2z:.2f}; d={d_mpc:.1f} Mpc; i={inc:.2f} rad\n"
              f"f_low=20 Hz, fs=4096 Hz")
    plot_imr_with_shading(axes[0], t, hp_u.numpy(), hc_u.numpy(), title1)

    # Row 2: 两张像（hp 通道）及合成
    axes[1].plot(t, hp_img0.numpy(), lw=0.9, label="Image 1 (min)")
    axes[1].plot(t, hp_img1.numpy(), lw=0.9, label="Image 2 (saddle)")
    axes[1].plot(t, hp_l.numpy(),   lw=1.0, alpha=0.85, label="Lensed sum")
    axes[1].set_title(
        f"Lensed (SIS)  |  z_s={z_s:.3f}, z_l={z_l:.3f}, sigma_v={sigma_v:.1f} km/s, "
        f"beta={beta_arcsec:.3f}\"  |  Δt = {dt_sec*1e3:.2f} ms"
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Strain")
    axes[1].grid(True, lw=0.3, alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=8)

    # Row 3: 注入后“原始数据”（colored）
    axes[2].plot(t, data_unlensed.numpy(), lw=0.7, label="Noise + Unlensed")
    axes[2].plot(t, data_lensed.numpy(),   lw=0.7, label="Noise + Lensed", alpha=0.9)
    axes[2].set_title("ET-D colored data (noise + signal)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Strain")
    axes[2].grid(True, lw=0.3, alpha=0.5)
    axes[2].legend(loc="upper right", fontsize=8)

    # Row 4: 白化后
    axes[3].plot(t, data_unlensed_white.numpy(), lw=0.7, label="Whitened (unlensed)")
    axes[3].plot(t, data_lensed_white.numpy(),   lw=0.7, label="Whitened (lensed)", alpha=0.9)
    axes[3].set_title("Whitened data")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("Whitened strain")
    axes[3].grid(True, lw=0.3, alpha=0.5)
    axes[3].legend(loc="upper right", fontsize=8)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    # 控制台打印关键数值（时间延迟等）
    print(f"[INFO] Δt (saddle - min) = {dt_sec*1e3:.3f} ms | "
          f"z_s={z_s:.3f}, z_l={z_l:.3f}, sigma_v={sigma_v:.1f} km/s, beta={beta_arcsec:.4f} arcsec")

    return fig

# ------------------ 批量生成 10 组 ------------------
if __name__ == "__main__":
    np.random.seed()  # 每次运行随机不同
    figs = []
    for k in range(10):
        png = f"run_{k+1:02d}.png"
        fig = simulate_once(save_path=png)
        fig.suptitle(f"Run {k+1}", y=1.02, fontsize=12)
        figs.append(fig)
    plt.show()
