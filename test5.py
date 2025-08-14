# -*- coding: utf-8 -*-
"""
按“参数分布.pptx”采样 + 生成 IMRPhenomD 波形 + 透镜(SIS/点透镜) + ET 噪声
不依赖 LeR
修复要点：
1) TimeSeries 负索引切片报错 -> 先 .numpy() 再切片
2) np.trapz 弃用 -> 改为 np.trapezoid
并加了窗口长度不足时的 zero-pad 稳健性处理
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from typing import Tuple, Dict, Any
from pycbc import waveform, psd, noise, types, filter as pycbc_filter

# ===================== 基本配置 =====================
FS = 4096.0
DT = 1.0 / FS
F_LOW = 20.0
F_HIGH = 2048.0
APPROX = "IMRPhenomD"
DURATION = 8.0            # 取末尾 DURATION 秒
WIN_LEN = 4.0             # 峰值对齐后窗口
DO_WHITEN = True
BANDPASS = (20.0, 2048.0)

# 宇宙学参数（可按需调整）
H0 = 67.74               # km/s/Mpc
OMEGA_M = 0.3089
OMEGA_L = 1.0 - OMEGA_M
C_KMS = 299792.458       # km/s
RAD_PER_ARCSEC = np.deg2rad(1.0/3600.0)

# ===================== 宇宙学工具 =====================
def Ez(z):  # E(z)
    return np.sqrt(OMEGA_M*(1+z)**3 + OMEGA_L)

def comoving_distance(z, n=512):
    # Dc = (c/H0) ∫0^z dz'/E(z')
    zs = np.linspace(0.0, z, n)
    Ezs = Ez(zs)
    Dc = (C_KMS / H0) * np.trapezoid(1.0 / Ezs, zs)  # 用 trapezoid 替代 trapz
    return Dc  # Mpc

def angular_diameter_distance(z):
    return comoving_distance(z) / (1.0 + z)

def luminosity_distance(z):
    return (1.0 + z)**2 * angular_diameter_distance(z)

def z_from_luminosity_distance(DL_target, zmin=0.0, zmax=5.0, tol=1e-4, itmax=100):
    # 二分反解 DL(z)=DL_target
    lo, hi = zmin, zmax
    for _ in range(itmax):
        mid = 0.5*(lo+hi)
        DL_mid = luminosity_distance(mid)
        if abs(DL_mid - DL_target) < tol:
            return mid
        if DL_mid < DL_target:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo+hi)

# ===================== 分布采样（按 PPT） =====================
def sample_bbh_params_from_ppt() -> Dict[str, Any]:
    # mass_1, mass_2 ~ U[6,70]
    m1 = np.random.uniform(6.0, 70.0)
    m2 = np.random.uniform(6.0, 70.0)
    if m2 > m1:
        m1, m2 = m2, m1

    # a1, a2 ~ U[0,0.99]；对齐自旋 z 分量幅度，随机正负
    a1 = np.random.uniform(0.0, 0.99) * np.random.choice([-1, 1])
    a2 = np.random.uniform(0.0, 0.99) * np.random.choice([-1, 1])

    # tilt_1, tilt_2 ~ Sine[0,π]（占位）
    tilt1 = np.arccos(1.0 - 2.0*np.random.rand())
    tilt2 = np.arccos(1.0 - 2.0*np.random.rand())

    # phi_12, phi_jl ~ U[0,2π]（占位）
    phi12 = np.random.uniform(0.0, 2*np.pi)
    phijl = np.random.uniform(0.0, 2*np.pi)

    # luminosity_distance ~ Uniform Comoving Volume in [44.64, 15924.57] Mpc
    dmin, dmax = 44.64, 15924.57
    u = np.random.rand()
    DL = ((dmax**3 - dmin**3) * u + dmin**3)**(1/3)  # 等体积近似
    z_s = z_from_luminosity_distance(DL)             # 反解红移（供透镜用）

    # ra ~ U[0,2π]；dec ~ Cosine[-π/2, π/2]
    ra = np.random.uniform(0.0, 2*np.pi)
    dec = np.arcsin(2.0*np.random.rand()-1.0)  # cosine 分布

    # theta_jn ~ Sine[0,π]；psi ~ U[0,π]；相位 ~ U[0,2π]
    theta_jn = np.arccos(1.0 - 2.0*np.random.rand())
    psi = np.random.uniform(0.0, np.pi)
    phase = np.random.uniform(0.0, 2*np.pi)

    return dict(
        mass1=m1, mass2=m2,
        spin1z=a1, spin2z=a2,
        inclination=theta_jn,
        polarization=psi,
        phase=phase,
        distance_mpc=DL,
        z_s=z_s,
        ra=ra, dec=dec,
        tilt1=tilt1, tilt2=tilt2,
        phi12=phi12, phijl=phijl
    )

def sample_sis_lens_from_ppt(z_s: float) -> Dict[str, Any]:
    # z_l = z_s / 2
    z_l = max(1e-3, 0.5 * z_s)
    # sigma_v ~ U[200,300] km/s
    sigma_v = np.random.uniform(200.0, 300.0)
    # beta_x, beta_y ~ U[0.05,0.2] arcsec * 随机符号
    bx = np.random.uniform(0.05, 0.2) * np.random.choice([-1, 1])
    by = np.random.uniform(0.05, 0.2) * np.random.choice([-1, 1])
    return dict(z_l=z_l, z_s=z_s, sigma_v=sigma_v, beta_x_arcsec=bx, beta_y_arcsec=by)

# ===================== 波形/噪声/预处理 =====================
def gen_imr_waveform(m1, m2, spin1z, spin2z, distance_mpc, inclination):
    """修复：先转 numpy，再做负索引切片；不足则前端 zero-pad。"""
    hp, hc = waveform.get_td_waveform(
        approximant=APPROX,
        mass1=m1, mass2=m2,
        spin1z=spin1z, spin2z=spin2z,
        distance=distance_mpc,
        inclination=inclination,
        delta_t=DT,
        f_lower=F_LOW
    )
    total = int(DURATION / DT)
    hp_np = hp.numpy()
    hc_np = hc.numpy()
    if len(hp_np) >= total:
        hp_np = hp_np[-total:]   # numpy 允许负索引切片
        hc_np = hc_np[-total:]
    else:
        pad = total - len(hp_np)
        hp_np = np.pad(hp_np, (pad, 0))
        hc_np = np.pad(hc_np, (pad, 0))
    return hp_np, hc_np

def bandpass_filter(x, fs, flo, fhi):
    nyq = 0.5*fs
    b, a = butter(4, [flo/nyq, fhi/nyq], btype='band')
    return filtfilt(b, a, x)

def whiten_timeseries(x, fs, f_low):
    ts = types.TimeSeries(x, delta_t=1.0/fs)
    flen = len(ts)//2 + 1
    delta_f = 1.0 / ts.duration
    P = psd.from_string("EinsteinTelescopeP1600143", flen, delta_f, f_low)
    w = pycbc_filter.whiten(ts, P, low_frequency_cutoff=f_low)
    return w.numpy()

def center_on_peak(x):
    return int(np.argmax(np.abs(x)))

def ensure_min_window(x, fs, win_len):
    """若波形过短，zero-pad 到至少 win_len 秒。"""
    need = int(win_len * fs)
    if len(x) < need:
        pad = need - len(x)
        x = np.pad(x, (pad//2, pad - pad//2))
    return x

def window_around_peak(x, fs, win_len):
    x = ensure_min_window(x, fs, win_len)
    peak = center_on_peak(x)
    half = int((win_len/2.0)*fs)
    s = max(0, peak - half)
    e = s + int(win_len*fs)
    if e > len(x):
        e = len(x); s = e - int(win_len*fs)
    return x[s:e]

def add_et_noise(x, delta_t, f_low=20.0, seed=None):
    n = len(x)
    flen = n//2 + 1
    delta_f = 1.0/(n*delta_t)
    P = psd.from_string("EinsteinTelescopeP1600143", flen, delta_f, f_low)
    n_ts = noise.noise_from_psd(n, delta_t, P, seed=seed).numpy()
    return x + n_ts

# ===================== 透镜模型 =====================
# 点透镜（保持精确公式）
G_c3 = 4.92549095e-6  # s/Msun
def point_lens_two_images(u, M_lens_Msun, z_lens):
    u = float(abs(u)) + 1e-6
    mu_p = 0.5 + (u*u + 2.0) / (2.0*u*np.sqrt(u*u + 4.0))
    mu_m = 0.5 - (u*u + 2.0) / (2.0*u*np.sqrt(u*u + 4.0))
    geom = (u/2.0)*np.sqrt(u*u+4.0) + np.log((np.sqrt(u*u+4.0)+u)/(np.sqrt(u*u+4.0)-u))
    dt = 4.0 * G_c3 * M_lens_Msun * (1.0 + z_lens) * geom
    return float(mu_p), float(abs(mu_m)), float(dt)

# SIS（θ_E/β 的标准表达式；Δt 采用常见近似）
def sis_magnifications_and_delay(z_l, z_s, sigma_v_kms, beta_rad):
    # 距离（角径距）
    D_l = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ls = (comoving_distance(z_s) - comoving_distance(z_l)) / (1.0 + z_s)
    D_ratio = D_ls / max(D_s, 1e-12)
    # 爱因斯坦角（弧度）
    theta_E = 4.0*np.pi*(sigma_v_kms/C_KMS)**2 * D_ratio
    beta = float(abs(beta_rad)) + 1e-16
    u = beta / max(theta_E, 1e-20)
    # 两像放大（取正幅值用于应变叠加）
    mu_plus = 1.0 + 1.0/u
    mu_minus = abs(1.0 - 1.0/u)
    # 时间延迟（近似）：Δt ≈ 8π (σ_v^2/c^2) (1+z_l) (D_l D_s / D_ls) |β|
    D_factor = (D_l*D_s/max(D_ls,1e-12))  # Mpc
    sec_per_Mpc_over_c = (3.085677581e19) / (C_KMS*1000.0)  # (m/Mpc)/(m/s) = s
    dt = 8.0*np.pi*(sigma_v_kms/C_KMS)**2 * (1.0+z_l) * D_factor * beta * sec_per_Mpc_over_c
    return mu_plus, mu_minus, float(dt), theta_E, u

def apply_lens_to_timeseries(h, delta_t, mus, dts):
    y = np.zeros_like(h, dtype=float)
    for m, delay in zip(mus, dts):
        shift = int(round(delay / delta_t))
        shift = max(1, shift)  # 至少平移一个采样点，避免完全重合
        hs = np.zeros_like(h)
        if shift < len(h):
            hs[shift:] = h[:-shift]
        y += m * hs
    return y

# ===================== 端到端：一次样本 =====================
def make_sample(lens_model="sis", add_noise=True, seed=2025) -> Dict[str, Any]:
    np.random.seed(seed)
    # 1) 源参数（按 PPT）
    src = sample_bbh_params_from_ppt()

    # 2) 生成波形
    hp, hc = gen_imr_waveform(src["mass1"], src["mass2"],
                              src["spin1z"], src["spin2z"],
                              src["distance_mpc"], src["inclination"])
    # 合成一个极化（也可随机 psi：hp*cos(2ψ)+hc*sin(2ψ)）
    h = hp.copy()

    # 3) 透镜
    if lens_model is None:
        h_sig = h
        lens_info = {"model": None}
    elif lens_model == "sis":
        L = sample_sis_lens_from_ppt(src["z_s"])
        beta_rad = np.hypot(L["beta_x_arcsec"], L["beta_y_arcsec"]) * RAD_PER_ARCSEC
        mu1, mu2, dt, theta_E, u = sis_magnifications_and_delay(
            L["z_l"], L["z_s"], L["sigma_v"], beta_rad
        )
        h_sig = apply_lens_to_timeseries(h, DT, [mu1, mu2], [0.0, dt])
        lens_info = {"model":"sis", **L, "beta_rad":beta_rad, "theta_E_rad":theta_E, "u":u,
                     "mu1":mu1, "mu2":mu2, "dt":dt}
    elif lens_model == "point":
        # 演示：给 u/M_lens（如需也可按实验再约束范围）
        u = np.random.uniform(0.1, 2.0)
        M_lens = 10**np.random.uniform(1, 4)
        z_l = max(1e-3, 0.5*src["z_s"])
        mu1, mu2, dt = point_lens_two_images(u, M_lens, z_l)
        h_sig = apply_lens_to_timeseries(h, DT, [mu1, mu2], [0.0, dt])
        lens_info = {"model":"point", "u":u, "M_solar":M_lens, "z_l":z_l,
                     "mu1":mu1, "mu2":mu2, "dt":dt}
    else:
        raise ValueError("lens_model ∈ {None,'sis','point'}")

    # 4) 注噪（ET PSD）
    x = h_sig.copy()
    if add_noise:
        x = add_et_noise(x, DT, f_low=F_LOW, seed=seed+123)

    # 5) 预处理（带通+白化）→峰对齐→定长窗口→标准化
    x = bandpass_filter(x, FS, *BANDPASS)
    if DO_WHITEN:
        x = whiten_timeseries(x, FS, F_LOW)
    xw = window_around_peak(x, FS, WIN_LEN)
    xw = xw / (np.std(xw) + 1e-8)

    return dict(waveform=xw, src=src, lens=lens_info)

# ===================== 演示 =====================
def demo_plot(n=3, lens_model="sis"):
    arr = []
    for i in range(n):
        d = make_sample(lens_model=lens_model, add_noise=True, seed=2025+i)
        arr.append(d["waveform"])
    T = np.arange(len(arr[0]))/FS
    plt.figure(figsize=(11,5))
    for i, y in enumerate(arr):
        plt.plot(T, y, lw=0.9, label=f"sample {i+1}")
    plt.xlabel("Time in window (s)")
    plt.ylabel("Whitened / normalized strain")
    plt.title(f"IMRPhenomD | {lens_model or 'unlensed'} | f_low=20 Hz, bandpass 20–2048 Hz")
    plt.legend(); plt.grid(alpha=0.4, lw=0.3); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    # 示例：画出 3 条 SIS 透镜样本（按 PPT 分布采样）
    demo_plot(n=3, lens_model="sis")
    # 也可以：demo_plot(n=3, lens_model=None)  # 未透镜
    # 或者： demo_plot(n=3, lens_model="point")
