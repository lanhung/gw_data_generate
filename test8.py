# -*- coding: utf-8 -*-
"""
批量生成 BBH 波形 (IMRPhenomD)，并施加 SIS 透镜（频域放大因子法）
输出：多组 未透镜 vs 透镜 的时域叠加图 + 控制台放大量度统计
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
MPC_TO_KM = 3.08567758e19

def Ez(z):
    return np.sqrt(OMEGA_M * (1+z)**3 + OMEGA_L)

def comoving_distance(z, n=2048):
    """ 简单数值积分计算共动距离 Dc(z) [Mpc] """
    if z == 0.0:
        return 0.0
    zs = np.linspace(0.0, z, n)
    integrand = 1.0 / Ez(zs)
    # numpy 2.x 中替代 trapz
    Dc = (C / H0) * np.trapezoid(integrand, zs)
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

def z_from_luminosity_distance(dL_mpc):
    """ 由光度距离 dL 反解近似红移（简单二分法） """
    z_low, z_high = 0.0, 5.0
    for _ in range(50):
        z_mid = 0.5 * (z_low + z_high)
        dL_mid = (1 + z_mid) * comoving_distance(z_mid)
        if dL_mid < dL_mpc:
            z_low = z_mid
        else:
            z_high = z_mid
    return 0.5 * (z_low + z_high)

# ------------------ 采样分布（与您现有设定一致） ------------------
def sample_bbh_params():
    """ 按 PPT 的 BBH 注入分布采样 """
    m1 = np.random.uniform(6, 70)
    m2 = np.random.uniform(6, 70)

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

    inclination = np.arccos(1 - 2*np.random.rand())
    return m1, m2, spin1z, spin2z, distance, inclination

def sample_sis_params(distance_mpc):
    """ 按 PPT 的 SIS 注入分布采样；z_s 由 dL 反解，z_l = z_s/2 """
    z_s = z_from_luminosity_distance(distance_mpc)
    z_l = 0.5 * z_s
    sigma_v = np.random.uniform(200.0, 300.0)  # km/s
    sgnx = -1 if np.random.rand() < 0.5 else 1
    sgny = -1 if np.random.rand() < 0.5 else 1
    beta_x = sgnx * np.random.uniform(0.05, 0.2)  # arcsec
    beta_y = sgny * np.random.uniform(0.05, 0.2)  # arcsec
    return z_l, z_s, sigma_v, beta_x, beta_y

# ------------------ SIS 透镜核心公式 ------------------
def theta_E_sis(z_l, z_s, sigma_v):
    """ SIS 爱因斯坦角 θ_E [rad]：θ_E = 4π (σ_v^2/c^2) (D_ds / D_s) """
    if z_s <= z_l or z_s == 0.0:
        return 0.0
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    theta_E = 4.0*np.pi * (sigma_v/C)**2 * (D_ds / D_s)
    return theta_E

def sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec):
    """
    返回像列表：[(μ_signed, delay_sec, n), ...]
    n: Morse 指数（极小像 0，鞍点 1）
    """
    D_d = angular_diameter_distance(z_l)
    D_s = angular_diameter_distance(z_s)
    D_ds = angular_diameter_distance(z_l, z_s)
    if D_d == 0 or D_s == 0 or D_ds == 0:
        return [(1.0, 0.0, 0)]

    beta = np.deg2rad(beta_arcsec / 3600.0)
    theta_E = theta_E_sis(z_l, z_s, sigma_v)
    if theta_E <= 0:
        return [(1.0, 0.0, 0)]

    y = beta / theta_E
    images = []
    if y >= 1.0:
        mu = 1.0 + 1.0/y
        images.append((mu, 0.0, 0))
        return images

    # 双像时延尺度（单位一致性：把 Mpc/(km/s) 变为 秒）
    theta_E_rad = theta_E
    Dt0 = (1.0 + z_l) * (D_d * D_s / D_ds) * (theta_E_rad**2) / (C/1000.0)
    Dt0_sec = Dt0 * MPC_TO_KM
    delta_t = Dt0_sec * (2.0 * y)

    mu_plus = 1.0 + 1.0/y
    mu_minus = 1.0 - 1.0/y  # （有符号为负）
    images.append((mu_plus, 0.0, 0))
    images.append((mu_minus, delta_t, 1))
    return images

def compute_y_thetaE(z_l, z_s, sigma_v, beta_arcsec):
    """ 辅助：返回 (y, theta_E[rad]) """
    beta = np.deg2rad(beta_arcsec / 3600.0)
    theta_E = theta_E_sis(z_l, z_s, sigma_v)
    y = beta / theta_E if theta_E > 0 else np.inf
    return y, theta_E

# ------------------ 频域透镜化 ------------------
def apply_lensing_frequency_domain(ts, images):
    """ 对 TimeSeries 进行频域透镜化 """
    Hf = ts.to_frequencyseries()           # 正频率半谱
    freqs = Hf.sample_frequencies.numpy()
    F = np.zeros_like(freqs, dtype=np.complex128)

    for mu_signed, dt, n in images:
        amp = np.sqrt(abs(mu_signed))
        morse_phase = -np.pi * n / 2.0
        phase = 2.0 * np.pi * freqs * dt + morse_phase
        phase[0] = morse_phase
        F += amp * np.exp(1j * phase)

    if not np.any(np.isfinite(F)):
        F = np.ones_like(freqs, dtype=np.complex128)
    else:
        F[0] = np.sum([np.sqrt(abs(mu)) * np.exp(-1j*np.pi*n/2) for (mu, _, n) in images])

    Hf_lensed = Hf * F
    ts_lensed = Hf_lensed.to_timeseries()
    ts_lensed._delta_t = ts.delta_t
    return ts_lensed

# ------------------ 带宽限制与对齐 ------------------
def bandlimit(h, f_low=20.0, f_high=2048.0):
    """ FIR 高/低通限制在 [f_low, f_high) """
    fs = 1.0 / h.delta_t
    nyq = 0.5 * fs
    f_low = max(0.1, float(f_low))
    f_high_eff = min(float(f_high), 0.98 * nyq)
    if f_low >= f_high_eff:
        f_low = 0.5 * f_high_eff
    order = int(2 * fs)
    order = max(256, order)
    h = highpass_fir(h, f_low, order)
    h = lowpass_fir(h, f_high_eff, order)
    return h

def peak_align_time(hp, hc):
    """ 返回以合成幅值峰值对齐的时间轴与合成幅值（NumPy 数组） """
    hp_np = hp.numpy()  # ← 关键：转 ndarray
    hc_np = hc.numpy()
    amp = np.sqrt(hp_np**2 + hc_np**2)
    peak_idx = int(np.argmax(amp))  # 现在是纯 NumPy，安全
    dt = hp.delta_t                 # 仍然用 TimeSeries 的 delta_t
    t_rel = (np.arange(len(amp)) - peak_idx) * dt
    return t_rel, amp


def energy_ratio(hp_u, hc_u, hp_l, hc_l):
    """ 能量放大比 ~ ∫|h_l|^2 / ∫|h_u|^2 """
    num = np.sum(hp_l.numpy()**2 + hc_l.numpy()**2)
    den = np.sum(hp_u.numpy()**2 + hc_u.numpy()**2)
    return float(num / den) if den > 0 else np.nan

def peak_ratio(amp_u, amp_l):
    """ 峰值放大比 = max|h_l| / max|h_u| """
    au_arr = np.asarray(amp_u)  # ← 强制 ndarray
    al_arr = np.asarray(amp_l)
    if au_arr.size == 0 or al_arr.size == 0:
        return np.nan
    au = float(np.max(au_arr))
    al = float(np.max(al_arr))
    return (al / au) if au > 0 else np.nan


# ------------------ 单次模拟 ------------------
def simulate_one(f_lower=20.0, fs=4096.0, approximant="IMRPhenomD"):
    """ 生成一组 未透镜/透镜 波形 + 透镜元信息 """
    # 采样 BBH
    m1, m2, s1z, s2z, d_mpc, inc = sample_bbh_params()

    # 未透镜波形（两极化）
    hp, hc = waveform.get_td_waveform(
        approximant=approximant,
        mass1=m1, mass2=m2,
        spin1z=s1z, spin2z=s2z,
        distance=d_mpc,
        inclination=inc,
        delta_t=1.0/fs,
        f_lower=f_lower
    )
    hp_u = bandlimit(hp)
    hc_u = bandlimit(hc)

    # 透镜参数与像
    z_l, z_s, sigma_v, beta_x, beta_y = sample_sis_params(d_mpc)
    beta_arcsec = float(np.hypot(beta_x, beta_y))
    images = sis_images_and_delays(z_l, z_s, sigma_v, beta_arcsec)
    y, thetaE = compute_y_thetaE(z_l, z_s, sigma_v, beta_arcsec)

    # 频域透镜化
    hp_l = apply_lensing_frequency_domain(hp_u, images)
    hc_l = apply_lensing_frequency_domain(hc_u, images)
    hp_l = bandlimit(hp_l)
    hc_l = bandlimit(hc_l)

    # 相对峰值时间轴与合成幅值
    t_rel_u, amp_u = peak_align_time(hp_u, hc_u)
    t_rel_l, amp_l = peak_align_time(hp_l, hc_l)

    # 放大量度
    pr = peak_ratio(amp_u, amp_l)
    er = energy_ratio(hp_u, hc_u, hp_l, hc_l)

    meta = {
        "m1": m1, "m2": m2, "s1z": s1z, "s2z": s2z,
        "distance_mpc": d_mpc, "inc": inc,
        "z_s": z_s, "z_l": z_l, "sigma_v": sigma_v,
        "beta_arcsec": beta_arcsec, "y": y, "thetaE_rad": thetaE,
        "images": images, "peak_ratio": pr, "energy_ratio": er
    }
    return (t_rel_u, amp_u, t_rel_l, amp_l, meta)

# ------------------ 批量模拟并绘图 ------------------
def simulate_and_plot_multi(num_pairs=6, f_lower=20.0, fs=4096.0, approximant="IMRPhenomD",
                            save_path=None, random_seed=None):
    """
    生成 num_pairs 组事件；每行一组，叠加 Unlensed vs Lensed 的合成幅值曲线
    控制台打印每组的透镜像/时延/放大量度
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    rows = num_pairs
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.8*rows), sharex=True)

    if rows == 1:
        axes = [axes]

    print("\n=== Summary per pair ===")
    for i in range(num_pairs):
        t_rel_u, amp_u, t_rel_l, amp_l, meta = simulate_one(
            f_lower=f_lower, fs=fs, approximant=approximant
        )

        ax = axes[i]
        ax.plot(t_rel_u, amp_u, lw=1.0, label="Unlensed")
        ax.plot(t_rel_l, amp_l, lw=1.0, label="Lensed", alpha=0.9)
        ax.axvline(0.0, ls="--", lw=0.8, color="k", alpha=0.5)
        ax.grid(True, lw=0.3, alpha=0.4)

        # 标题：简要显示 y、像数、主时延与放大量度
        imgs = meta["images"]
        n_img = len(imgs)
        main_dt_ms = 0.0
        if n_img >= 2:
            # 取鞍点像的相对时延（若存在）
            for (mu, dt, n) in imgs:
                if n == 1:
                    main_dt_ms = dt * 1e3
                    break

        title = (f"#{i+1}  y={meta['y']:.2f} | images={n_img} | "
                 f"Δt_saddle≈{main_dt_ms:.2f} ms | "
                 f"peak×≈{meta['peak_ratio']:.2f} | energy×≈{meta['energy_ratio']:.2f}")
        ax.set_title(title)
        ax.set_ylabel("Strain amplitude")

        if i == 0:
            ax.legend(loc="upper right", fontsize=9)

        # 控制台详细输出
        img_strs = []
        for (mu, dt, n) in imgs:
            parity = "min" if n == 0 else "saddle"
            img_strs.append(f"(μ={mu:+.3f}, Δt={dt*1e3:.2f} ms, {parity})")
        img_info = " | ".join(img_strs)
        print(f"[{i+1:02d}] y={meta['y']:.3f}, beta={meta['beta_arcsec']:.3f}\"; "
              f"imgs={n_img}: {img_info}; "
              f"peak×={meta['peak_ratio']:.3f}, energy×={meta['energy_ratio']:.3f}")

    axes[-1].set_xlabel("Time relative to peak (s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\nSaved figure to: {save_path}")
    plt.show()

# ------------------ 运行入口 ------------------
if __name__ == "__main__":
    # 可调参数：num_pairs 组数、是否固定随机种子便于复现实验
    simulate_and_plot_multi(num_pairs=6, f_lower=20.0, fs=4096.0,
                            approximant="IMRPhenomD",
                            save_path="bbh_lensed_multi.png",
                            random_seed=None)

