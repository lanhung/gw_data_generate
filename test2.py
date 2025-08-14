# simulate_lensed_gw_et.py
# -*- coding: utf-8 -*-
import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Any, Tuple

from pycbc.waveform import get_td_waveform
from pycbc.psd.analytical import aLIGOZeroDetHighPower
from pycbc.noise import gaussian
from pycbc.types import TimeSeries, FrequencySeries
from pycbc.filter import matched_filter
from numpy.fft import rfft, irfft, rfftfreq
import numpy as np
from pycbc.filter import matched_filter
from pycbc.types import TimeSeries, FrequencySeries
# 可选：使用 lensingGW 做放大因子（点透镜/SIE）
try:
    from lensinggw.waveforms import Amplification  # 若 API 变化，请查看本地安装文档
    HAS_LENSINGGW = True
except Exception:
    HAS_LENSINGGW = False

# --------- 配置 ---------
@dataclass
class SimuConfig:
    delta_t: float = 1/4096.0        # 采样周期
    f_low: float = 10.0              # 最低频
    seglen: float = 32.0             # 秒，整段时域长度
    approximant: str = "IMRPhenomPv2"  # 波形模型
    snr_template_same: bool = True   # 匹配滤波模板是否与注入信号同参
    seed: int = 42

# --------- 工具函数 ---------
def sample_population(N: int, rng: np.random.Generator):
    # 质量分布：幂律（5~50 Msun）；质量比 0.3~1；自旋 -0.5~0.5；距离 200~5000 Mpc（示例）
    m1 = rng.power(2.3, N) * (50 - 5) + 5
    q  = rng.uniform(0.3, 1.0, N)
    m2 = m1 * q
    spin = rng.uniform(-0.5, 0.5, N)
    dl = rng.uniform(200.0, 5000.0, N)  # Mpc
    inc = np.arccos(rng.uniform(-1, 1, N))  # 各向同性倾角
    return m1, m2, spin, dl, inc

def gen_unlensed_td(m1, m2, dl, inc, cfg: SimuConfig) -> TimeSeries:
    hp, hc = get_td_waveform(approximant=cfg.approximant,
                             mass1=float(m1), mass2=float(m2),
                             distance=float(dl),
                             inclination=float(inc),
                             delta_t=cfg.delta_t, f_lower=cfg.f_low)
    # 对齐长度到 seglen
    target_len = int(cfg.seglen / cfg.delta_t)
    h = hp  # 用 + 极化；也可矢量合成
    if len(h) < target_len:
        pad = np.zeros(target_len - len(h))
        h = TimeSeries(np.concatenate([h.numpy(), pad]), delta_t=cfg.delta_t)
    else:
        h = h[:target_len]
    return h

def ts_to_freq(ts: TimeSeries) -> Tuple[np.ndarray, np.ndarray]:
    h = ts.numpy()
    Hf = rfft(h)
    freqs = rfftfreq(len(h), ts.delta_t)
    return Hf, freqs

# ---- lensing: 如果没有 lensingGW，仅提供 point-lens 的简约波动光学近似（兜底）----
from scipy.special import gamma as Gamma, hyp1f1

def point_lens_F_fallback(freqs, M_lz_solar, y):
    """简化版点透镜放大因子 F(f) 兜底实现（波动光学近似）。
       M_lz_solar: (1+z_lens)*M_lens/Msun；y 为无量纲源位移，~O(1)。
       注意：此为演示用近似，推荐优先使用 lensingGW 的实现。"""
    # 单位转换：G=c=1 下，1 Msun ~ 4.92549095e-6 s
    Msec = M_lz_solar * 4.92549095e-6
    w = 8.0 * np.pi * Msec * freqs  # 角频率无量纲化
    # 避免 f=0
    w = np.clip(w, 1e-12, None)
    # F(w, y) = exp(pi w/4) * Gamma(1 - i w/2) * 1F1(i w/2, 1, i w y^2/2)
    iw2 = 1j * w / 2.0
    z = 1j * w * y * y / 2.0
    F = np.exp(np.pi * w / 4.0) * Gamma(1.0 - iw2) * hyp1f1(iw2, 1.0, z)
    return F

def apply_lens(ts: TimeSeries,
               model: str,
               cfg: SimuConfig,
               lens_kwargs: Dict[str, Any],
               rng: np.random.Generator) -> TimeSeries:
    Hf, freqs = ts_to_freq(ts)

    if model.lower() == "point":
        if HAS_LENSINGGW:
            # 典型参数：M_lz（红移质量）、y、z_l、z_s 等
            # lensingGW 里放大因子接口命名可能略有不同，请按本地版本适配：
            F = Amplification.point_lens(freqs,
                                         M_lz=lens_kwargs.get("M_lz", 1e4),
                                         y=lens_kwargs.get("y", 0.8))
        else:
            F = point_lens_F_fallback(freqs,
                                      M_lz_solar=lens_kwargs.get("M_lz", 1e4),
                                      y=lens_kwargs.get("y", 0.8))
    elif model.lower() == "sie":
        if not HAS_LENSINGGW:
            raise RuntimeError("需要 lensingGW 支持 SIE；请在 conda 环境中确保已安装 lensinggw + lenstronomy。")
        # SIE 需要更多参数（速度弥散、椭率、外剪切等），这里只给常见字段示例：
        F = Amplification.SIE(freqs,
                              sigma_v=lens_kwargs.get("sigma_v", 220.0),  # km/s
                              e1=lens_kwargs.get("e1", 0.0),
                              e2=lens_kwargs.get("e2", 0.0),
                              gamma_ext=lens_kwargs.get("gamma_ext", 0.0),
                              phi_ext=lens_kwargs.get("phi_ext", 0.0),
                              y1=lens_kwargs.get("y1", 0.5),
                              y2=lens_kwargs.get("y2", 0.0))
    else:
        raise ValueError("lens-model 仅支持 point 或 SIE")

    Hf_lensed = Hf * F
    h_lensed = irfft(Hf_lensed, n=len(ts))
    return TimeSeries(h_lensed, delta_t=ts.delta_t)

def make_psd(n_samples: int, delta_t: float, f_low: float) -> FrequencySeries:
    """占位 PSD：若你本地已准备 ET-D PSD，可在此替换为 ET-D 加载函数。
       这里用 aLIGOZeroDetHighPower 作为 fallback，能跑通流程与 matched_filter。"""
    df = 1.0 / (n_samples * delta_t)
    flen = n_samples // 2 + 1
    psd = aLIGOZeroDetHighPower(flen, df, f_low)
    return psd

def inject_noise(signal: TimeSeries, psd: FrequencySeries, rng: np.random.Generator) -> TimeSeries:
    n = gaussian.noise_from_psd(len(signal), signal.delta_t, psd, seed=rng.integers(1<<31))
    return signal + n

def compute_snr(data: TimeSeries, template: TimeSeries, psd: FrequencySeries, f_low: float) -> float:
    """Return peak SNR using numpy ndarray ops to avoid PyCBC Array.max quirk."""
    snr_series = matched_filter(template, data, psd=psd, low_frequency_cutoff=f_low)
    # 关键修改：先转为 ndarray 再取绝对值与最大值，避免走 PyCBC 的 Array.max()
    snr_arr = np.abs(np.asarray(snr_series))
    return float(snr_arr.max())

def pick_lens_params(model: str, rng: np.random.Generator) -> Dict[str, Any]:
    if model.lower() == "point":
        return {
            "M_lz": float(10**rng.uniform(3, 6)),  # 1e3~1e6 Msun
            "y": float(rng.uniform(0.1, 1.5))
        }
    else:  # SIE
        return {
            "sigma_v": float(rng.uniform(150, 300)),
            "e1": float(rng.uniform(-0.2, 0.2)),
            "e2": float(rng.uniform(-0.2, 0.2)),
            "gamma_ext": float(rng.uniform(0.0, 0.1)),
            "phi_ext": float(rng.uniform(0.0, 2*np.pi)),
            "y1": float(rng.uniform(-1.0, 1.0)),
            "y2": float(rng.uniform(-1.0, 1.0)),
        }

def ensure_outdir(outdir: str):
    os.makedirs(outdir, exist_ok=True)

# --------- 主流程 ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=500, help="总事件数")
    ap.add_argument("--lens-fraction", type=float, default=1e-4, help="强透镜比例（例如 1e-4）")
    ap.add_argument("--lens-model", type=str, default="point", choices=["point", "SIE"], help="透镜模型")
    ap.add_argument("--outdir", type=str, default="./out", help="输出目录")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    args = ap.parse_args()

    cfg = SimuConfig()
    rng = np.random.default_rng(args.seed)
    ensure_outdir(args.outdir)

    # 采样天体物理分布
    m1, m2, spin, dl, inc = sample_population(args.N, rng)

    # 标注哪些是透镜事件
    n_lensed = max(1, int(args.N * args.lens_fraction))
    lens_idx = set(rng.choice(args.N, size=n_lensed, replace=False).tolist())

    # PSD（可替换为 ET-D）
    n_samples = int(cfg.seglen / cfg.delta_t)
    psd = make_psd(n_samples, cfg.delta_t, cfg.f_low)

    records = []
    example_plots_done = 0

    for i in range(args.N):
        h = gen_unlensed_td(m1[i], m2[i], dl[i], inc[i], cfg)

        is_lensed = (i in lens_idx)
        if is_lensed:
            lp = pick_lens_params(args.lens_model, rng)
            h_lensed = apply_lens(h, args.lens_model, cfg, lp, rng)
        else:
            lp = {}
            h_lensed = h

        # 加噪声并算 SNR
        data = inject_noise(h_lensed, psd, rng)
        template = h_lensed if cfg.snr_template_same else h  # 简洁起见：模板=注入
        snr = compute_snr(data, template, psd, cfg.f_low)

        records.append({
            "idx": i,
            "is_lensed": bool(is_lensed),
            "lens_model": args.lens_model if is_lensed else "none",
            "lens_params": lp,
            "m1": float(m1[i]),
            "m2": float(m2[i]),
            "dl_Mpc": float(dl[i]),
            "inc_rad": float(inc[i]),
            "snr": float(snr)
        })

        # 画少量示例时域图（省时）
        if example_plots_done < 6 and is_lensed:
            t = np.arange(len(h)) * cfg.delta_t
            plt.figure(figsize=(10, 3))
            plt.plot(t, h.numpy(), label="unlensed")
            plt.plot(t, h_lensed.numpy(), label="lensed")
            plt.xlabel("Time (s)")
            plt.ylabel("Strain")
            plt.title(f"Event {i} (lensed) | SNR ~ {snr:.2f}")
            plt.legend()
            png_path = os.path.join(args.outdir, f"wave_event_{i}.png")
            plt.tight_layout()
            plt.savefig(png_path, dpi=150)
            plt.close()
            example_plots_done += 1

    # 保存结果
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(records, f, indent=2)

    # 统计直方图
    snrs = np.array([r["snr"] for r in records])
    is_lens_arr = np.array([r["is_lensed"] for r in records], dtype=bool)

    plt.figure(figsize=(6,4))
    plt.hist(snrs[~is_lens_arr], bins=30, alpha=0.7, label="unlensed")
    plt.hist(snrs[is_lens_arr], bins=30, alpha=0.7, label="lensed")
    plt.xlabel("SNR")
    plt.ylabel("Count")
    plt.title("SNR distribution (lensed vs unlensed)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "snr_hist.png"), dpi=150)
    plt.close()

    print(f"[OK] Done. N={args.N}, lensed={n_lensed}, outdir={args.outdir}")
    print("  - summary.json: 每个事件的参数与SNR")
    print("  - wave_event_*.png: 部分透镜事件的时域对比图")
    print("  - snr_hist.png: SNR分布图")

if __name__ == "__main__":
    main()
