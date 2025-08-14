# generate_ler_dataset_and_plot.py
# -*- coding: utf-8 -*-
"""
使用 hemantaph/ler 生成实验数据集并绘制时域波形图。
功能：
1. 模拟可探测的引力波事件（未透镜 + 透镜，3G 探测器 ET/CE）
2. 保存 JSON 参数文件
3. 绘制一个未透镜事件和一个透镜事件（显示各个像和总信号）
注意：时域图中保持英文标签
"""

import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from ler.rates import LeR
from ler.utils import get_param_from_json, load_json
from pycbc.waveform import get_td_waveform

# --------------------------- 配置参数 ---------------------------
UNLENSED_SIZE = int(2e5)  # 未透镜样本数
LENSED_SIZE   = int(2e5)  # 透镜样本数
BATCH_SIZE    = 50000     # 每批生成的样本数量

IFOS = ["CE", "ET"]       # 使用的探测器，可以改为 ["ET"]
WAVEFORM = "IMRPhenomD"   # 波形模型
FS       = 2048.0         # 采样率 (Hz)
F_LO     = 10.0           # 最低频率 (Hz)

# 输出目录
OUTDIR = Path("ler_data")
FIGDIR = Path("figs")
OUTDIR.mkdir(exist_ok=True)
FIGDIR.mkdir(exist_ok=True)

# 并行进程数（取 CPU 核心数一半，至少 4 个）
NPOOL = min(max(4, mp.cpu_count() // 2), mp.cpu_count())
print(f"npool={NPOOL}, IFOS={IFOS}, unlensed={UNLENSED_SIZE}, lensed={LENSED_SIZE}")

# --------------------- 生成数据 ---------------------
ler = LeR(npool=NPOOL, batch_size=BATCH_SIZE, ifos=IFOS, verbose=False, spin_zero=True, spin_precession=False)

print("[LeR] Generating UNLENSED events...")
ler.unlensed_cbc_statistics(size=UNLENSED_SIZE, save_batch=False, resume=True, output_jsonfile="unlensed_3G.json")
ler.unlensed_rate()

print("[LeR] Generating LENSED events...")
ler.lensed_cbc_statistics(size=LENSED_SIZE, save_batch=False, resume=True, output_jsonfile="lensed_3G.json")
ler.lensed_rate()

# 打印每年可探测速率
ler_params = load_json(OUTDIR / "ler_params.json")
print("\n=== Yearly detectable rates ===")
print("Unlensed:", ler_params.get("detectable_unlensed_rate_per_year"))
print("Lensed:",  ler_params.get("detectable_lensed_rate_per_year"))
print("Ratio:", ler_params.get("rate_ratio"))

# --------------------- 加载参数 ---------------------
unlensed_det = get_param_from_json(OUTDIR / "unlensed_param_detectable.json")
lensed_det   = get_param_from_json(OUTDIR / "lensed_param_detectable.json")

print(f"Unlensed count: {len(unlensed_det['mass_1'])}, Lensed count: {len(lensed_det['mass_1'])}")

# --------------------- 波形生成函数 ---------------------
def build_td_waveform(m1_det, m2_det, dist_mpc, inclination, coa_phase):
    """使用 PyCBC 生成时域波形"""
    hp, _ = get_td_waveform(approximant=WAVEFORM, mass1=float(m1_det), mass2=float(m2_det), distance=float(dist_mpc),
                            inclination=float(inclination), coa_phase=float(coa_phase), delta_t=1/FS, f_lower=F_LO)
    t = np.arange(0, len(hp.numpy()) / FS, 1 / FS)
    return t, hp.numpy()

# --------------------- 绘制未透镜事件 ---------------------
if len(unlensed_det['mass_1']) > 0:
    keys_u = ['mass_1','mass_2','luminosity_distance','theta_jn','phase','optimal_snr_net']
    N_u = min(len(unlensed_det[k]) for k in keys_u if k in unlensed_det)
    if N_u > 0:
        m1_u_arr = np.asarray(unlensed_det['mass_1'][:N_u])
        m2_u_arr = np.asarray(unlensed_det['mass_2'][:N_u])
        dl_u_arr = np.asarray(unlensed_det['luminosity_distance'][:N_u])
        th_u_arr = np.asarray(unlensed_det['theta_jn'][:N_u])
        ph_u_arr = np.asarray(unlensed_det['phase'][:N_u])
        snr_u    = np.asarray(unlensed_det['optimal_snr_net'][:N_u])
        idx_u = int(np.nanargmax(snr_u)) if np.any(np.isfinite(snr_u)) else 0
        m1_u, m2_u = m1_u_arr[idx_u], m2_u_arr[idx_u]
        dl_u       = dl_u_arr[idx_u]
        th_u       = th_u_arr[idx_u]
        ph_u       = ph_u_arr[idx_u]

        t_u, h_u = build_td_waveform(m1_u, m2_u, dl_u, th_u, ph_u)
        plt.figure(figsize=(10, 4))
        plt.plot(t_u, h_u)
        plt.xlabel("Time (s)")  # 英文坐标轴
        plt.ylabel("Strain")    # 英文坐标轴
        plt.title(f"Unlensed idx={idx_u}, m1={m1_u:.1f}, m2={m2_u:.1f}, dL={dl_u:.0f} Mpc")
        plt.savefig(FIGDIR / "example_unlensed.png", dpi=200)
        plt.close()

# --------------------- 绘制透镜事件 ---------------------
if len(lensed_det['mass_1']) > 0:
    keys_l = ['mass_1','mass_2','luminosity_distance','theta_jn','phase','optimal_snr_net','magnifications','time_delays']
    N_l = min(len(lensed_det[k]) for k in keys_l if k in lensed_det)
    if N_l > 0:
        m1_l_arr = np.asarray(lensed_det['mass_1'][:N_l])
        m2_l_arr = np.asarray(lensed_det['mass_2'][:N_l])
        dl_l_arr = np.asarray(lensed_det['luminosity_distance'][:N_l])
        th_l_arr = np.asarray(lensed_det['theta_jn'][:N_l])
        ph_l_arr = np.asarray(lensed_det['phase'][:N_l])
        snr_l    = np.asarray(lensed_det['optimal_snr_net'][:N_l])
        mags_all = lensed_det['magnifications'][:N_l]
        dlys_all = lensed_det['time_delays'][:N_l]
        idx_l = int(np.nanargmax(snr_l)) if np.any(np.isfinite(snr_l)) else 0
        m1_l, m2_l = m1_l_arr[idx_l], m2_l_arr[idx_l]
        dl_l       = dl_l_arr[idx_l]
        th_l       = th_l_arr[idx_l]
        ph_l       = ph_l_arr[idx_l]

        mags   = np.array(mags_all[idx_l], dtype=float)
        delays = np.array(dlys_all[idx_l], dtype=float)
        if mags.size > 0 and delays.size > 0:
            order = np.argsort(-np.abs(mags))[:min(4, mags.size)]
            mags, delays = mags[order], delays[order]
            t0, h0 = build_td_waveform(m1_l, m2_l, dl_l, th_l, ph_l)
            delta_t = 1.0 / FS
            h_images = []
            for mu, tau in zip(mags, delays):
                amp = math.sqrt(abs(mu))
                shift_samples = int(round(tau / delta_t))
                h_img = np.zeros_like(h0)
                if shift_samples >= 0:
                    h_img[shift_samples:] = amp * h0[:len(h0) - shift_samples]
                else:
                    h_img[:shift_samples] = amp * h0[-shift_samples:]
                h_images.append(h_img)
            h_sum = np.sum(h_images, axis=0)
            plt.figure(figsize=(12, 6))
            for k, h_img in enumerate(h_images, 1):
                plt.plot(t0, h_img, alpha=0.6, label=f"Image{k}: mu={mags[k-1]:.2f}, dt={delays[k-1]:.3f}s")
            plt.plot(t0, h_sum, linewidth=2.0, label="Sum")
            plt.xlabel("Time (s)")
            plt.ylabel("Strain")
            plt.title(f"Lensed idx={idx_l}, m1={m1_l:.1f}, m2={m2_l:.1f}")
            plt.legend()
            plt.savefig(FIGDIR / "example_lensed_images_and_sum.png", dpi=220)
            plt.close()

print("Done!")
