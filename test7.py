# -*- coding: utf-8 -*-
"""
IMRPhenomD 生成 BBH 波形 (h_plus, h_cross)，并标注 IMR 三阶段
加入 SIS 透镜：在频域乘放大因子后 IFFT 回时域，输出未透镜 vs 透镜对比
带宽固定：f_low=20 Hz, f_high=2048 Hz (fs=4096 Hz)
"""

import numpy as np
import matplotlib.pyplot as plt
from pycbc import waveform
from pycbc.filter import highpass_fir, lowpass_fir

# ------------------ 物理常量与宇宙学近似 ------------------
C = 299792.458  # 光速, km/s
H0 = 67.74      # H0, km/s/Mpc
OMEGA_M = 0.308
OMEGA_L = 1.0 - OMEGA_M

def Ez(z):
    return np.sqrt(OMEGA_M * (1+z)**3 + OMEGA_L)

def comoving_distance(z, n=2048):
    """ 简单数值积分计算共动距离 Dc(z) [Mpc] """
    zs = np.linspace(0.0, z, n)
    if z == 0.0:
        return 0.0
    integrand = 1.0 / Ez(zs)
    # 梯形积分
    Dc = (C / H0) * np.trapz(integrand, zs)
    return Dc

def angular_diameter_distance(z1, z2=None):
    """ 角径距离 [Mpc]；若 z2 提供，则返回 D_A(z1,z2) """
    if z2 is None:
        if z1 == 0.0:
            return 0.0
        return comoving_distance(z1) / (1+z1)
    # z1->z2 的角径距离
    if z2 <= z1:
        return 0.0
    Dc1 = comoving_distance(z1)
    Dc2 = comoving_distance(z2)
    return (Dc2 - Dc1) / (1+z2)

def z_from_luminosity_distance(dL_mpc, n=2048):
    """ 由光度距离 dL 反解近似红移（数值查找） """
    # 粗略单峰函数，二分法
    z_low, z_high = 0.0, 5.0
    for _ in range(50):
        z_mid = 0.5 * (z_low + z_high)
        dL_mid = (1 + z_mid) * comoving_distance(z_mid)
        if dL_mid < dL_mpc:
            z_low = z_mid
        else:
            z_high = z_mid
    return 0.5 * (z_low + z_high)

# ------------------ 采样分布（取自你的 PPT） ------------------
def sample_bbh_params():
    """ 按 PPT 的 BBH 注入分布采样 """
    # 质量：Uniform [6,70] Msun
    m1 = np.random.uniform(6, 70)
    m2 = np.random.uniform(6, 70)

    # 自旋大小：Uniform [0, 0.99]，倾角：Sine[0, pi]
    a1 = np.random.uniform(0, 0.99)
    a2 = np.random.uniform(0, 0.99)
    tilt1 = np.arccos(1 - 2*np.random.rand())  # p(tilt) ∝ sin(tilt)
    tilt2 = np.arccos(1 - 2*np.random.rand())
    spin1z = a1 * np.cos(tilt1)
    spin2z = a2 * np.cos(tilt2)

    # 距离：Uniform Comoving Volume [44.64, 15924.57] Mpc（近似用 d^3 均匀）
    dmin, dmax = 44.64, 15924.57
    u = np.random.rand()
    distance = ((u * (dmax**3 - dmin**3)) + dmin**3) ** (1/3)

    # 倾角：Sine[0, pi]
    inclination = np.arccos(1 - 2*np.random.rand())

    return m1, m2, spin1z, spin2z, distance, inclination

def sample_sis_params(distance_mpc):
    """ 按 PPT 的 SIS 注入分布采样；z_s 由 dL 反解，z_l = z_s/2 """
    z_s = z_from_luminosity_distance(distance_mpc)
    z_l = 0.5 * z_s
    sigma_v = np.random.uniform(200.0, 300.0)  # km/s
    # beta_x, beta_y：Uniform [0.05, 0.2] arcsec * random sign
    sgnx = -1 if np.random.rand() < 0.5 else 1
    sgny = -1 if np.random.rand() < 0.5 else 1
    beta_x = sgnx * np.random.uniform(0.05, 0.2)  # arcsec
    beta_y = sgny * np.random.uniform(0.05, 0.2)  # arcsec
    return z_l, z_s, sigma_v, beta_x, beta_y

# ------------------ SIS 透镜：θ_E、y、像的放大与时延 ------------------
def theta_E_sis(z_l, z_s, sigma_v):
    """ SIS 爱因斯坦角 θ_E [弧度]：θ_E = 4π (σ_v^2/c^2) (D_ds / D_s) """
    if z_s <= z_l or z_s == 0.0:
        return 0.0
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    theta_E = 4.0*np.pi * (sigma_v/C)**2 * (D_ds / D_s)  # radians
    return theta_E

def sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec):
    """
    给定 SIS 与源偏置 β（角秒），计算：
    - 像个数（y>=1 单像；y<1 双像）
    - 各像的有符号放大 μ_i（负值代表鞍点像）
    - 各像的相对时延 Δt_i（相对最先到达像，单位：秒）
    注：Δt 使用几何光学 + SIS 解析结果（见注释）
    """
    # 角径距离
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    if D_d == 0 or D_s == 0 or D_ds == 0:
        return [(1.0, 0.0, 0)]  # 无透镜

    # β（弧度）与 θ_E（弧度）
    beta = np.deg2rad(beta_arcsec / 3600.0)
    theta_E = theta_E_sis(z_l, z_s, sigma_v)
    if theta_E <= 0:
        return [(1.0, 0.0, 0)]

    y = beta / theta_E

    # 放大与像：SIS
    # y >= 1: 单像，μ = 1 + 1/y（正像，n=0）
    # 0 <= y < 1: 双像
    #   外像：μ_+ = 1 + 1/y（极小像，n=0）
    #   内像：μ_- = 1 - 1/y（负号 -> 鞍点像，n=1；幅度取 |μ_-|）
    images = []
    if y >= 1.0:
        mu = 1.0 + 1.0/y
        # 单像，时延取 0
        images.append((mu, 0.0, 0))  # (mu_signed, delay_sec, Morse index n)
        return images

    # 双像：计算相对时延
    # 维度化时延尺度：
    # Δt0 = (1+z_l)/c * D_d * D_s / D_ds * θ_E^2
    # 两像之间的无量纲时延差 Δτ = 2y
    # 因此 鞍点像 相对极小像的时延：Δt = Δt0 * 2y
    theta_E_rad = theta_E
    Dt0 = (1.0 + z_l) * (D_d * D_s / D_ds) * (theta_E_rad**2) / (C/1000.0)  # 注意 C km/s，要转 m/s 影响？这里使用单位一致性处理：Mpc/(km/s)
    # 解释：角径距离单位 Mpc，速度 km/s，最终得到秒（1 Mpc / (km/s) ≈ 3.0857e19 s）
    # 将上式乘以 Mpc→km：1 Mpc = 3.08567758e19 km
    Mpc_to_km = 3.08567758e19
    Dt0_sec = Dt0 * Mpc_to_km  # 秒
    delta_t = Dt0_sec * (2.0 * y)  # 鞍点相对极小像的到达延迟（秒，>0）

    mu_plus = 1.0 + 1.0/y            # 极小像（n=0）
    mu_minus = 1.0 - 1.0/y           # 鞍点像（n=1），有符号为负
    # 规范：以最先到达的像作为参考 (t=0)。SIS 下极小像先到，鞍点滞后 delta_t
    images.append((mu_plus, 0.0, 0))         # (μ_signed, 0 sec, n=0)
    images.append((mu_minus, delta_t, 1))    # (μ_signed(负), Δt, n=1)
    return images

# ------------------ 频域透镜化：F(f) 乘未透镜 H(f) ------------------
def apply_lensing_frequency_domain(ts, images):
    """
    对单个极化的 TimeSeries 进行频域透镜化，返回新的 TimeSeries
    images: 列表 [(mu_signed, delay_sec, n), ...]
            n 为 Morse 指数：极小像 n=0，鞍点像 n=1
    """
    fs = 1.0 / ts.delta_t
    Hf = ts.to_frequencyseries()           # 正频率半谱
    freqs = Hf.sample_frequencies.numpy()  # Hz，长度与半谱一致
    F = np.zeros_like(freqs, dtype=np.complex128)

    # 构造放大因子 F(f)
    for mu_signed, dt, n in images:
        amp = np.sqrt(abs(mu_signed))
        morse_phase = -np.pi * n / 2.0     # n=0 -> 0；n=1 -> -pi/2
        # 注意 f=0 的相位项置 0，避免 nan
        phase = 2.0 * np.pi * freqs * dt + morse_phase
        phase[0] = morse_phase
        F += amp * np.exp(1j * phase)

    # 若 images 为空或异常，默认为 1
    if not np.any(np.isfinite(F)):
        F = np.ones_like(freqs, dtype=np.complex128)
    else:
        # f=0 处避免无意义放大：设为实数和
        F[0] = np.sum([np.sqrt(abs(mu)) * np.exp(-1j*np.pi*n/2) for (mu, _, n) in images])

    # 频域乘法
    Hf_lensed = Hf * F
    # 回到时域
    ts_lensed = Hf_lensed.to_timeseries()
    ts_lensed._delta_t = ts.delta_t  # 保持采样间隔
    return ts_lensed

# ------------------ 波形生成与绘图 ------------------
def bandlimit(h, f_low=20.0, f_high=2048.0):
    """ 用 FIR 高/低通将波形限制在 [f_low, f_high) ，低通截止必须 < Nyquist """
    fs = 1.0 / h.delta_t
    nyq = 0.5 * fs

    # 保护：避免非法参数
    f_low = max(0.1, float(f_low))
    # 低通截止严格小于 Nyquist，留一点过渡带（例如 98% Nyquist）
    f_high_eff = min(float(f_high), 0.98 * nyq)
    if f_low >= f_high_eff:
        # 如果带宽设置反了，自动给个安全间隔
        f_low = 0.5 * f_high_eff

    # 滤波器阶数不宜太大，否则很慢；按采样率设置一个合理长度
    order = int(2 * fs)  # 例如 2 秒长度的核；够用且不太慢
    order = max(256, order)  # 下限

    from pycbc.filter import highpass_fir, lowpass_fir
    h = highpass_fir(h, f_low, order)
    h = lowpass_fir(h, f_high_eff, order)
    return h


def plot_with_imr_shading(t, hp, hc, title):
    """ 画图并标注 IMR 三阶段（固定窗：峰前20ms、峰后40ms） """
    # 合成幅值，找峰值对齐 t=0
    amp = np.sqrt(hp**2 + hc**2)
    peak_idx = int(np.argmax(amp))
    t_rel = (np.arange(len(hp)) - peak_idx) * (t[1]-t[0])

    merger_window = 0.02
    ringdown_window = 0.04
    t_merger_start = -merger_window
    t_ringdown_end = ringdown_window

    plt.plot(t_rel, hp, lw=1.0, label=r"$h_{+}$")
    plt.plot(t_rel, hc, lw=1.0, label=r"$h_{\times}$", alpha=0.85)
    plt.axvspan(t_rel[0], t_merger_start, alpha=0.08, label="Inspiral")
    plt.axvspan(t_merger_start, 0.0, alpha=0.12, label="Merger")
    plt.axvspan(0.0, t_ringdown_end, alpha=0.08, label="Ringdown")
    plt.axvline(0.0, ls="--", lw=1.2, color="k", alpha=0.6)
    plt.title(title)
    plt.xlabel("Time relative to peak (s)")
    plt.ylabel("Strain")
    plt.legend(loc="upper right")
    plt.grid(True, lw=0.3, alpha=0.5)

def simulate_and_plot_one(
    f_lower=20.0, fs=4096.0, approximant="IMRPhenomD", annotate=True
):
    """ 随机采样一次：未透镜 vs 透镜 对比 """
    # ---- 1) 采样 BBH ----
    m1, m2, s1z, s2z, d_mpc, inc = sample_bbh_params()

    # ---- 2) 生成未透镜波形 ----
    hp, hc = waveform.get_td_waveform(
        approximant=approximant,
        mass1=m1, mass2=m2,
        spin1z=s1z, spin2z=s2z,
        distance=d_mpc,
        inclination=inc,
        delta_t=1.0/fs,
        f_lower=f_lower
    )

    # 带宽限制 [20, 2048]
    hp_u = bandlimit(hp)
    hc_u = bandlimit(hc)

    # ---- 3) 采样并构造 SIS 透镜 ----
    z_l, z_s, sigma_v, beta_x, beta_y = sample_sis_params(d_mpc)
    beta_arcsec = np.sqrt(beta_x**2 + beta_y**2)  # 总偏置角秒
    images = sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec)

    # ---- 4) 频域透镜化 ----
    hp_l = apply_lensing_frequency_domain(hp_u, images)
    hc_l = apply_lensing_frequency_domain(hc_u, images)

    # 再做一次带限（数值稳定）
    hp_l = bandlimit(hp_l)
    hc_l = bandlimit(hc_l)

    # ---- 5) 画图：未透镜 vs 透镜 ----
    t = np.arange(len(hp_u)) * hp_u.delta_t
    plt.figure(figsize=(12, 9))

    # (a) 未透镜
    plt.subplot(2,1,1)
    plot_with_imr_shading(
        t, hp_u.numpy(), hc_u.numpy(),
        title=(f"Unlensed  |  IMRPhenomD  m1={m1:.1f}, m2={m2:.1f} Msun; "
               f"spin1z={s1z:.2f}, spin2z={s2z:.2f}; d={d_mpc:.1f} Mpc; i={inc:.2f} rad\n"
               f"f_low=20 Hz, fs=4096 Hz")
    )

    # (b) 透镜
    # 显示透镜参数与像信息
    lens_info = f"SIS lens: z_s={z_s:.3f}, z_l={z_l:.3f}, sigma_v={sigma_v:.1f} km/s, beta={beta_arcsec:.3f}\""
    img_strs = []
    for (mu, dt, n) in images:
        parity = "min" if n==0 else "saddle"
        img_strs.append(f"μ={mu:+.3f}, Δt={dt*1e3:.2f} ms, {parity}")
    img_info = " | ".join(img_strs)

    plt.subplot(2,1,2)
    plot_with_imr_shading(
        t, hp_l.numpy(), hc_l.numpy(),
        title=f"Lensed  |  {lens_info}\n{img_info}"
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    np.random.seed()  # 可固定随机种子便于复现
    simulate_and_plot_one()
