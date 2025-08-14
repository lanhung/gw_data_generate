# -*- coding: utf-8 -*-
"""
IMRPhenomD 生成 BBH 波形 (h_plus, h_cross)，并标注 IMR 三阶段
加入 SIS 透镜：在频域乘放大因子后 IFFT 回时域，输出未透镜 vs 透镜对比
带宽固定：f_low=20 Hz, f_high=2048 Hz (fs=4096 Hz)
一次生成 10 组，每组一张图（两行子图：未透镜 / 透镜），并加入 PSD 有色噪声（默认 ET-D）
"""

import numpy as np
import matplotlib.pyplot as plt
from pycbc import waveform
from pycbc.filter import highpass_fir, lowpass_fir
from pycbc.noise import noise_from_psd
from pycbc.psd import from_string as psd_from_string
from pycbc.types import FrequencySeries

# ---------- 兼容：NumPy 2.0 起 trapz 弃用，优先使用 trapezoid ----------
_trapz = getattr(np, "trapezoid", np.trapz)

# ------------------ 物理常量与宇宙学近似 ------------------
C = 299792.458  # 光速, km/s
H0 = 67.74      # H0, km/s/Mpc
OMEGA_M = 0.308
OMEGA_L = 1.0 - OMEGA_M

def Ez(z):
    return np.sqrt(OMEGA_M * (1+z)**3 + OMEGA_L)

def comoving_distance(z, n=2048):
    """ 简单数值积分计算共动距离 Dc(z) [Mpc] """
    if z == 0.0:
        return 0.0
    zs = np.linspace(0.0, z, n)
    integrand = 1.0 / Ez(zs)
    Dc = (C / H0) * _trapz(integrand, zs)
    return Dc

def angular_diameter_distance(z1, z2=None):
    """ 角径距离 [Mpc]；若 z2 提供，则返回 D_A(z1,z2) """
    if z2 is None:
        if z1 == 0.0:
            return 0.0
        return comoving_distance(z1) / (1+z1)
    if z2 <= z1:
        return 0.0
    Dc1 = comoving_distance(z1)
    Dc2 = comoving_distance(z2)
    return (Dc2 - Dc1) / (1+z2)

def z_from_luminosity_distance(dL_mpc, n=2048):
    """ 由光度距离 dL 反解近似红移（简单二分） """
    z_low, z_high = 0.0, 5.0
    for _ in range(50):
        z_mid = 0.5 * (z_low + z_high)
        dL_mid = (1 + z_mid) * comoving_distance(z_mid)
        if dL_mid < dL_mpc:
            z_low = z_mid
        else:
            z_high = z_mid
    return 0.5 * (z_low + z_high)

# ------------------ 采样分布（按你的 PPT 设定） ------------------
def sample_bbh_params():
    """ 按 PPT 的 BBH 注入分布采样 """
    # 质量：Uniform [6,70] Msun
    m1 = np.random.uniform(6, 70)
    m2 = np.random.uniform(6, 70)

    # 自旋大小：Uniform [0, 0.99]；倾角：Sine[0, pi]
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

    # 观测倾角：Sine[0, pi]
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

# ------------------ SIS 透镜：θ_E、像放大与时延 ------------------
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
    按 SIS 模型返回像列表 [(μ_signed, Δt_sec, n), ...]
    n: Morse 指数（极小像 n=0，鞍点像 n=1）
    """
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    if D_d == 0 or D_s == 0 or D_ds == 0:
        return [(1.0, 0.0, 0)]  # 无透镜

    beta = np.deg2rad(beta_arcsec / 3600.0)
    theta_E = theta_E_sis(z_l, z_s, sigma_v)
    if theta_E <= 0:
        return [(1.0, 0.0, 0)]

    y = beta / theta_E

    # y>=1 单像；y<1 双像
    images = []
    if y >= 1.0:
        mu = 1.0 + 1.0/y
        images.append((mu, 0.0, 0))
        return images

    # 双像：时延尺度 Δt0 = (1+z_l)/c * (D_d D_s / D_ds) * θ_E^2；两像无量纲时延差 Δτ = 2y
    theta_E_rad = theta_E
    Dt0 = (1.0 + z_l) * (D_d * D_s / D_ds) * (theta_E_rad**2) / (C/1000.0)
    Mpc_to_km = 3.08567758e19
    Dt0_sec = Dt0 * Mpc_to_km
    delta_t = Dt0_sec * (2.0 * y)  # 鞍点相对极小像的延迟（秒）

    mu_plus = 1.0 + 1.0/y       # 极小像（n=0）
    mu_minus = 1.0 - 1.0/y      # 鞍点像（n=1，符号为负）
    images.append((mu_plus, 0.0, 0))
    images.append((mu_minus, float(delta_t), 1))
    return images

# ------------------ 频域透镜化：F(f) 乘未透镜 H(f) ------------------
def apply_lensing_frequency_domain(ts, images):
    """ 对单个极化的 TimeSeries 进行频域透镜化，返回新的 TimeSeries """
    Hf = ts.to_frequencyseries()                     # 正频率半谱
    freqs = Hf.sample_frequencies.numpy()           # Hz
    F = np.zeros_like(freqs, dtype=np.complex128)

    for mu_signed, dt, n in images:
        amp = np.sqrt(abs(mu_signed))
        morse_phase = -np.pi * n / 2.0              # n=0 -> 0；n=1 -> -pi/2
        phase = 2.0 * np.pi * freqs * dt + morse_phase
        phase[0] = morse_phase                      # f=0 处避免 nan
        F += amp * np.exp(1j * phase)

    if not np.any(np.isfinite(F)):
        F = np.ones_like(freqs, dtype=np.complex128)
    else:
        F[0] = np.sum([np.sqrt(abs(mu)) * np.exp(-1j*np.pi*n/2)
                       for (mu, _, n) in images])

    Hf_lensed = Hf * F
    ts_lensed = Hf_lensed.to_timeseries()
    ts_lensed._delta_t = ts.delta_t
    return ts_lensed

# ------------------ 波形带限与绘图 ------------------
def bandlimit(h, f_low=20.0, f_high=2048.0):
    """ 用 FIR 高/低通将波形限制在 [f_low, f_high) ，低通截止必须 < Nyquist """
    fs = 1.0 / h.delta_t
    nyq = 0.5 * fs
    f_low = max(0.1, float(f_low))
    f_high_eff = min(float(f_high), 0.98 * nyq)
    if f_low >= f_high_eff:
        f_low = 0.5 * f_high_eff

    # 根据采样率给一个合适的滤波器长度（约 2 秒）
    order = int(2 * fs)
    order = max(256, order)

    h = highpass_fir(h, f_low, order)
    h = lowpass_fir(h, f_high_eff, order)
    return h

def plot_with_imr_shading(t, hp, hc, title):
    """ 画图并标注 IMR 三阶段（固定窗：峰前20ms、峰后40ms） """
    amp = np.sqrt(hp**2 + hc**2)
    peak_idx = int(np.argmax(amp))
    dt = t[1] - t[0]
    t_rel = (np.arange(len(hp)) - peak_idx) * dt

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

# ------------------ 噪声：依据 PSD 生成，自动回退，并对齐 epoch ------------------
def make_noise_like(h, flow=20.0, psd_name="EinsteinTelescopeP1600143", seed=None):
    """
    依据 PSD 生成与 h 同长度/采样率的有色高斯噪声。
    优先使用 ET-D（EinsteinTelescopeP1600143），失败则回退到 aLIGOZeroDetHighPower，再不行白噪声。
    返回： (noise_ts, used_psd_name)；并确保 noise.start_time 与 h.start_time 对齐。
    """
    N = len(h)
    dt = h.delta_t
    df = 1.0 / (N * dt)
    flen = N // 2 + 1

    used = psd_name
    try:
        psd = psd_from_string(psd_name, flen, df, flow)
    except Exception:
        try:
            # 回退：aLIGO ZDHP（某些版本字符串名不可用，直接从 analytical 导入）
            from pycbc.psd.analytical import aLIGOZeroDetHighPower
            psd = aLIGOZeroDetHighPower(flen, df, flow)
            used = "aLIGOZeroDetHighPower"
        except Exception:
            # 最后回退：白噪声 PSD = 1
            psd = FrequencySeries(np.ones(flen, dtype=float), delta_f=df)
            used = "white"

    n = noise_from_psd(N, dt, psd, seed=seed)
    # ★ 对齐噪声的起始时间到信号的起始时间，避免 “different epoch” 报错
    n.start_time = h.start_time
    return n, used

def simulate_and_plot_one(
        f_lower=20.0, fs=4096.0, approximant="IMRPhenomD",
        save_path=None, seed=None, add_noise=True,
        noise_psd="EinsteinTelescopeP1600143", noise_flow=20.0, noise_seed=1234
):
    """
    随机采样一次并绘图（未透镜 vs 透镜），返回 fig。
    - add_noise: 是否加入 PSD 有色噪声
    - noise_psd: PSD 名称（默认 ET-D: EinsteinTelescopeP1600143）
    - noise_flow: PSD 的低频截断（与带限保持一致，默认 20 Hz）
    - noise_seed: 噪声随机种子（同一次 run 中未透镜/透镜共用同一噪声，便于对比）
    """
    if seed is not None:
        np.random.seed(seed)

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
    beta_arcsec = float(np.hypot(beta_x, beta_y))  # 弧秒
    images = sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec)

    # ---- 4) 频域透镜化 ----
    hp_l = apply_lensing_frequency_domain(hp_u, images)
    hc_l = apply_lensing_frequency_domain(hc_u, images)

    # 再次带限（数值稳定）
    hp_l = bandlimit(hp_l)
    hc_l = bandlimit(hc_l)

    # ---- 5) 生成并加入噪声（同一次 run 中两幅图共用同一噪声，以便对比）----
    used_psd = "none"
    if add_noise:
        n_plus, used_psd = make_noise_like(hp_u, flow=noise_flow, psd_name=noise_psd, seed=noise_seed)
        n_cross, _      = make_noise_like(hc_u, flow=noise_flow, psd_name=noise_psd, seed=(None if noise_seed is None else noise_seed+1))

        # 噪声也带限，并再次强制对齐起始时间（以防滤波过程变动）
        n_plus  = bandlimit(n_plus);  n_plus.start_time  = hp_u.start_time
        n_cross = bandlimit(n_cross); n_cross.start_time = hc_u.start_time

        # ★ 现在可以安全相加（epoch 一致）
        hp_u_plot = (hp_u + n_plus).numpy()
        hc_u_plot = (hc_u + n_cross).numpy()
        hp_l_plot = (hp_l + n_plus).numpy()
        hc_l_plot = (hc_l + n_cross).numpy()
        noise_tag = f" + noise ({used_psd})"
    else:
        hp_u_plot, hc_u_plot = hp_u.numpy(), hc_u.numpy()
        hp_l_plot, hc_l_plot = hp_l.numpy(), hc_l.numpy()
        noise_tag = ""

    # ---- 6) 画图 ----
    t = np.arange(len(hp_u)) * hp_u.delta_t
    fig = plt.figure(figsize=(12, 9))

    # (a) 未透镜
    plt.subplot(2, 1, 1)
    plot_with_imr_shading(
        t, hp_u_plot, hc_u_plot,
        title=(f"Unlensed  |  IMRPhenomD  m1={m1:.1f}, m2={m2:.1f} Msun; "
               f"spin1z={s1z:.2f}, spin2z={s2z:.2f}; d={d_mpc:.1f} Mpc; i={inc:.2f} rad\n"
               f"f_low=20 Hz, fs=4096 Hz{noise_tag}")
    )

    # (b) 透镜（展示透镜参数与像信息）
    lens_info = f"SIS lens: z_s={z_s:.3f}, z_l={z_l:.3f}, sigma_v={sigma_v:.1f} km/s, beta={beta_arcsec:.3f}\""
    img_strs = []
    for (mu, dt, n) in images:
        parity = "min" if n == 0 else "saddle"
        img_strs.append(f"μ={mu:+.3f}, Δt={dt*1e3:.2f} ms, {parity}")
    img_info = " | ".join(img_strs)

    plt.subplot(2, 1, 2)
    plot_with_imr_shading(
        t, hp_l_plot, hc_l_plot,
        title=f"Lensed  |  {lens_info}\n{img_info}{noise_tag}"
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    return fig

# ------------------ 批量生成 10 组 ------------------
if __name__ == "__main__":
    np.random.seed()  # 每次运行得到不同的 10 组
    for k in range(10):
        save_png = f"bbh_sis_run_{k+1:02d}.png"
        # 可改 noise_seed 保持或改变每张图的噪声实现
        fig = simulate_and_plot_one(save_path=save_png,
                                    add_noise=True,
                                    noise_psd="EinsteinTelescopeP1600143",
                                    noise_flow=20.0,
                                    noise_seed=1234 + k)  # 每张图不同噪声
        fig.suptitle(f"Run {k+1}", y=1.02, fontsize=12)
    plt.show()
