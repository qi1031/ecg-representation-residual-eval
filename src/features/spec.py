# -*- coding: utf-8 -*-
"""特征规范（唯一来源）：名称、单位、导联、定义、计算方法。

提取代码与特征字典文档都从这里生成，避免“文档与实现不一致”。
版本号写入配置；任何改动必须升级版本并记录。
"""

A_VERSION = "A-v1.0"
B_VERSION = "B-v1.0"

# (name, unit, leads, definition, method)
A_SPEC = [
    ("hr_bpm", "bpm", "II", "心率 = 60 / 中位 RR 间期", "R 峰检测后取 RR 中位数"),
    ("rr_mean_ms", "ms", "II", "RR 间期均值", "相邻 R 峰间隔"),
    ("rr_sd_ms", "ms", "II", "RR 间期标准差", "相邻 R 峰间隔"),
    ("rr_rmssd_ms", "ms", "II", "相邻 RR 差值的均方根", "RMSSD"),
    ("qrs_dur_ms", "ms", "多导联", "QRS 时限（起止点差）", "多导联导数包络 15% 阈值，跨搏中位数"),
    ("qt_ms", "ms", "多导联", "QT 间期（QRS 起点到 T 波终点）", "T 波终点：幅度降至峰值 15% 处"),
    ("qtc_bazett_ms", "ms", "多导联", "QTc = QT / sqrt(RR 秒)", "Bazett 校正"),
    ("pr_ms", "ms", "II", "PR 间期（P 起点到 QRS 起点）", "lead II P 波阈值法；不可测为缺失"),
    ("qrs_axis_deg", "deg", "-90~90", "额面 QRS 电轴", "atan2(QRS 净面积 aVF, I)"),
    ("t_axis_deg", "deg", "-180~180", "额面 T 波电轴", "atan2(T 幅值 aVF, I)"),
    ("sokolow_lyon_mv", "mV", "V1,V5,V6", "Sokolow-Lyon 电压 = |S_V1| + max(R_V5,R_V6)", "标准电压标准"),
    ("cornell_mv", "mV", "aVL,V3", "Cornell 电压 = R_aVL + |S_V3|", "标准电压标准"),
    ("st_max_abs_mv", "mV", "12 导联", "各导联 J+60ms ST 水平绝对值的最大值", "基线为 PR 段中位数"),
    ("st_elev_leads", "count", "12 导联", "ST 抬高 ≥0.1 mV 的导联数", "J+60ms"),
    ("st_dep_leads", "count", "12 导联", "ST 压低 ≤-0.1 mV 的导联数", "J+60ms"),
    ("t_amp_max_abs_mv", "mV", "12 导联", "T 波幅值绝对值的最大值", "T 波主峰减基线"),
    ("t_inv_leads", "count", "12 导联", "T 波倒置（≤-0.1 mV）的导联数", "T 波主峰"),
    ("tpeak_tend_ms", "ms", "多导联", "Tpeak-Tend 间期", "T 峰到 T 终点"),
    ("lead_std_mean_mv", "mV", "12 导联", "各导联信号标准差（全段）的平均", "原始 mV"),
    ("lead_std_max_mv", "mV", "12 导联", "各导联信号标准差的最大值", "原始 mV"),
    ("r_amp_max_mv", "mV", "12 导联", "QRS 内最大正向幅值（全导联取最大）", "相对 PR 基线"),
    ("s_amp_min_mv", "mV", "12 导联", "QRS 内最负向幅值（全导联取最小）", "相对 PR 基线"),
    ("qrs_amp_range_mv", "mV", "12 导联", "r_amp_max - s_amp_min", "峰峰值"),
    ("qrs_area_mean_mv", "mV", "12 导联", "QRS 净面积绝对值的跨导联均值", "积分 (x-baseline)"),
    ("r_v5_mv", "mV", "V5", "V5 R 波幅值", "QRS 内最大值减基线"),
    ("s_v1_mv", "mV", "V1", "V1 S 波深度", "QRS 内最小值减基线"),
    ("r_avl_mv", "mV", "aVL", "aVL R 波幅值", "QRS 内最大值减基线"),
    ("q_iii_mv", "mV", "III", "III 导联 Q 波深度", "QRS 起点至 R 峰间最小值减基线"),
    ("q_avf_mv", "mV", "aVF", "aVF 导联 Q 波深度", "QRS 起点至 R 峰间最小值减基线"),
    ("t_ii_mv", "mV", "II", "II 导联 T 波幅值", "T 波主峰减基线"),
    ("t_v2_mv", "mV", "V2", "V2 导联 T 波幅值", "T 波主峰减基线"),
    ("t_v5_mv", "mV", "V5", "V5 导联 T 波幅值", "T 波主峰减基线"),
    ("st_v2_mv", "mV", "V2", "V2 导联 ST 水平（J+60ms）", "减 PR 基线"),
    ("st_v5_mv", "mV", "V5", "V5 导联 ST 水平（J+60ms）", "减 PR 基线"),
]

B_SPEC = [
    ("bp_0p5_4_rel", "ratio", "12 导联均值", "0.5–4 Hz 相对功率", "Welch PSD 频带功率/总功率"),
    ("bp_4_8_rel", "ratio", "12 导联均值", "4–8 Hz 相对功率", "Welch"),
    ("bp_8_15_rel", "ratio", "12 导联均值", "8–15 Hz 相对功率", "Welch"),
    ("bp_15_30_rel", "ratio", "12 导联均值", "15–30 Hz 相对功率", "Welch"),
    ("bp_30_45_rel", "ratio", "12 导联均值", "30–45 Hz 相对功率", "Welch"),
    ("spectral_entropy", "nats", "12 导联均值", "归一化功率谱熵", "-Σp·ln p / ln N（0.5–45 Hz）"),
    ("dominant_freq_hz", "Hz", "12 导联均值", "主频", "PSD 最大处频率（0.5–45 Hz）"),
    ("band_ratio_low_high", "ratio", "12 导联均值", "低频/高频功率比", "(0.5–4)/(15–45) Hz"),
    ("wav_rel_A5", "ratio", "12 导联均值", "db4 5 层近似系数相对能量（0–3.9 Hz）", "小波能量/总能量"),
    ("wav_rel_D5", "ratio", "12 导联均值", "D5 相对能量（3.9–7.8 Hz）", "同上"),
    ("wav_rel_D4", "ratio", "12 导联均值", "D4 相对能量（7.8–15.6 Hz）", "同上"),
    ("wav_rel_D3", "ratio", "12 导联均值", "D3 相对能量（15.6–31.25 Hz）", "同上"),
    ("wav_rel_D2", "ratio", "12 导联均值", "D2 相对能量（31.25–62.5 Hz）", "同上"),
    ("wav_rel_D1", "ratio", "12 导联均值", "D1 相对能量（62.5–125 Hz）", "同上"),
    ("wav_v5_rel_A5", "ratio", "V5", "V5 A5 相对能量", "同上"),
    ("wav_v5_rel_D5", "ratio", "V5", "V5 D5 相对能量", "同上"),
    ("wav_v5_rel_D4", "ratio", "V5", "V5 D4 相对能量", "同上"),
    ("wav_v5_rel_D3", "ratio", "V5", "V5 D3 相对能量", "同上"),
    ("wav_v5_rel_D2", "ratio", "V5", "V5 D2 相对能量", "同上"),
    ("wav_v5_rel_D1", "ratio", "V5", "V5 D1 相对能量", "同上"),
    ("wav_entropy", "nats", "12 导联均值", "小波子带能量熵", "对 6 个子带相对能量求熵"),
    ("bp_8_15_v1v3_rel", "ratio", "V1–V3 均值", "V1–V3 的 8–15 Hz 相对功率", "Welch"),
    ("bp_8_15_v5v6_rel", "ratio", "V5–V6 均值", "V5–V6 的 8–15 Hz 相对功率", "Welch"),
    ("bp_8_15_ratio_v5v6_v1v3", "ratio", "-", "V5–V6 与 V1–V3 的 8–15 Hz 功率比", "空间对比（非空间 DFT）"),
]

FEATURE_PARAMS = {
    "welch": {"nperseg": 1000, "noverlap": 500, "window": "hann", "detrend": "constant"},
    "welch_bands": [[0.5, 4.0], [4.0, 8.0], [8.0, 15.0], [15.0, 30.0], [30.0, 45.0]],
    "wavelet": {"name": "db4", "level": 5, "mode": "symmetric"},
}


def names(spec) -> list[str]:
    return [row[0] for row in spec]
