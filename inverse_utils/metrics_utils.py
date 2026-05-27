import os

import mlflow
import math
from typing import Dict, Any

import numpy as np
import json

def flatten_dict(d, parent_key="", sep="."):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        elif isinstance(v, (list, tuple)):
            # list/tuple 也转成字符串存（MLflow param 只能是标量/字符串）
            items[new_key] = ",".join(map(str, v))
        else:
            items[new_key] = v
    return items


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        x = float(x)
    except Exception:
        return lo
    return max(lo, min(hi, x))


def _sat(x: float, half: float) -> float:
    """
    饱和函数：x/(x+half)，x>=0 -> [0,1)
    half 越大，饱和越慢。
    """
    x = max(0.0, float(x))
    half = max(1e-12, float(half))
    return x / (x + half)


def _forward_accuracy_score(predict_accuracy: dict) -> float:
    """
    你 _metrics2 输出：
    - 回归：{"MAE":..., "RMSE":..., "R2":...}
    - 分类：{"accuracy":..., "f1":..., "recall":...}

    这里我们用：
    - 回归：R2 映射到 [0,1]，负数会被压低
      s = clip((clip(R2, -1, 1) + 1)/2)
    - 分类：用 f1（更稳）
    """
    if not isinstance(predict_accuracy, dict) or len(predict_accuracy) == 0:
        return 0.0

    scores = []
    for _, m in predict_accuracy.items():
        if not isinstance(m, dict):
            continue

        if "R2" in m:
            r2 = float(m.get("R2", 0.0))
            r2 = max(-1.0, min(1.0, r2))
            scores.append((r2 + 1.0) / 2.0)  # [-1,1] -> [0,1]
        elif "f1" in m:
            scores.append(_clip(m.get("f1", 0.0)))
        elif "accuracy" in m:
            scores.append(_clip(m.get("accuracy", 0.0)))

    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def compute_total_score(
    hit_rate: dict,
    diversity_score: float,
    pareto_hv: float,
    res_topk: dict,
    dss: dict,
    stability: dict,
    *,
    K: int = 5,
    n_rounds: int = 5,

) -> dict:
    """
    返回：
    {
      "Total_Score": 0~100,
      "Score_Success": 0~1,
      "Score_Efficiency": 0~1,
      "Score_Explore": 0~1,
      "Score_Robust": 0~1,
      "Score_ForwardAcc": 0~1
    }
    """

    # ===== 1) 成功能力：用第 1 轮推荐的命中率（>=1 / >=2 / all） =====
    # 第1轮 all（全部目标同时满足）
    r1_all = 0.0
    hr_each = res_topk.get("hit_rate_n_rounds_each", {}) or {}
    if isinstance(hr_each, dict):
        r1_all = _clip(hr_each.get(1, 0.0))

    # 第1轮 >=1 / >=2
    r1_ge1 = 0.0
    r1_ge2 = 0.0
    ge1_each = res_topk.get("hit_rate_n_rounds_ge_1_each", {}) or {}
    ge2_each = res_topk.get("hit_rate_n_rounds_ge_2_each", {}) or {}

    if isinstance(ge1_each, dict):
        r1_ge1 = _clip(ge1_each.get(1, 0.0))
    if isinstance(ge2_each, dict):
        r1_ge2 = _clip(ge2_each.get(1, 0.0))

    # 兜底：如果 res_topk 没有这些字段，就用 metrics1 的结果兜一下
    if r1_all == 0.0:
        r1_all = _clip(hit_rate.get("hit_rate_overall", 0.0))
    if r1_ge1 == 0.0:
        r1_ge1 = _clip(hit_rate.get("hit_rate_at_least_1", 0.0))
    if r1_ge2 == 0.0:
        r1_ge2 = _clip(hit_rate.get("hit_rate_at_least_2", 0.0))

    # 尽量宽松一点，但仍然让“全满足”占更高权重
    score_success = _clip(
        0.20 * r1_ge1 +
        0.30 * r1_ge2 +
        0.50 * r1_all
    )

    # ===== 2) 效率：First success 越早越好 + 是否达到最小成功数量 + 前 n_rounds 总体命中率 =====
    fsr = int(res_topk.get("first_success_round", -1) or -1)
    if fsr <= 0:
        eff_first = 0.0
    else:
        # 指数衰减：第1轮=1.0
        tau = 2.5
        eff_first = math.exp(-(fsr - 1) / tau)
        eff_first = _clip(eff_first)

    reach_min = bool(res_topk.get("reach_min_success", False))
    eff_reach = 1.0 if reach_min else 0.0

    # 前 n_rounds 的总体命中率（更贴近真实迭代）
    hr_budget_ge1 = _clip(res_topk.get("hit_rate_n_rounds_ge_1", 0.0))
    hr_budget_ge2 = _clip(res_topk.get("hit_rate_n_rounds_ge_2", 0.0))
    hr_budget_all = _clip(res_topk.get("hit_rate_n_rounds", 0.0))

    eff_budget = _clip(
        0.20 * hr_budget_ge1 +
        0.30 * hr_budget_ge2 +
        0.50 * hr_budget_all
    )

    score_eff = _clip(
        0.45 * eff_first +
        0.20 * eff_reach +
        0.35 * eff_budget
    )

    # ===== 3) 探索质量 =====
    div = _clip(diversity_score)  # 你已经是 0~1
    hv = float(pareto_hv or 0.0)
    # HV 没上限：用饱和函数。half 的选择很关键：
    hv_score = _sat(hv, half=1000.0)

    score_explore = 0.50 * div + 0.50 * hv_score

    # ===== 4) 鲁棒性（小数据） =====
    size_weights = {
        10: 0.35,
        15: 0.25,
        30: 0.20,
        50: 0.12,
        100: 0.08,
    }

    hit_rate_by_size = dss.get("hit_rate_by_size", {}) or {}

    score_robust = 0.0
    robust_hr_detail = {}

    for size, w in size_weights.items():
        hr = _clip(hit_rate_by_size.get(size, hit_rate_by_size.get(f"n{size}", 0.0)))
        score_robust += w * hr
        robust_hr_detail[f"size_{size}"] = round(hr, 4)

    score_robust = _clip(score_robust)

    # ===== 5) Stability =====
    score_stability = 0.0
    stability_mean_hit_rate = 0.0
    stability_std_hit_rate = 0.0
    stability_n = 0
    stability_hit_rate_by_seed = {}

    if stability is not None:
        stability_hit_rate_by_seed = stability.get("Stability_HitRateBySeed", {}) or {}

        vals = []
        for _, v in stability_hit_rate_by_seed.items():
            vals.append(_clip(v))

        stability_n = len(vals)

        if stability_n > 0:
            stability_mean_hit_rate = float(np.mean(vals))
            stability_std_hit_rate = float(np.std(vals, ddof=0))

            # 既要求命中率高，又要求波动小
            score_stability = stability_mean_hit_rate * (1.0 - stability_std_hit_rate)
            score_stability = _clip(score_stability)

    # ===== 6) 总分加权 =====
    w_success           = 0.45
    w_efficiency        = 0.25
    w_robust            = 0.15
    w_explore           = 0.05
    w_stability         = 0.10
    total = (
        w_success       * score_success +
        w_efficiency    * score_eff +
        w_robust        * score_robust +
        w_explore       * score_explore +
        w_stability     * score_stability
    )

    # ===== 7) gate：如果第 1 轮完全命不中（all=0 且 >=2 也很低），别让 HV/多样性把分抬太高 =====
    if r1_all <= 0.0 and r1_ge2 <= 0.0:
        total = min(total, 0.30)

    total_score = round(100.0 * _clip(total), 2)

    # 额外返回一些中间量，方便调参/排查
    total_success = float(res_topk.get("total_success_within_budget", 0) or 0)
    max_success = float(K * n_rounds)
    success_count_score = _clip(total_success / max_success if max_success > 0 else 0.0)

    return {
        "Total_Score": total_score,
        "Score_Success": round(score_success, 2),
        "Score_Efficiency": round(score_eff, 2),
        "Score_Explore": round(score_explore, 2),
        "Score_Robust": round(score_robust, 2),
        "Score_Stability": round(score_stability, 2),

        "HV": round(hv_score, 2),
        "SuccessCount": round(success_count_score, 2),

        "Success_R1_ge1": round(r1_ge1, 2),
        "Success_R1_ge2": round(r1_ge2, 2),
        "Success_R1_all": round(r1_all, 2),

        "Eff_First": round(eff_first, 2),
        "Eff_ReachMin": float(eff_reach),
        "Eff_Budget": round(eff_budget, 2),
    }

def log_total_score_pack(score_pack: dict) -> None:
    keep = [
        "Total_Score",
        "Score_Success",
        "Score_Efficiency",
        "Score_Explore",
        "Score_Robust",
        "Score_Stability"
    ]

    metrics = {}
    for k in keep:
        if k not in score_pack:
            continue
        try:
            metrics[k] = float(score_pack[k])
        except Exception:
            pass

    if metrics:
        mlflow.log_metrics(metrics)



def save_result_json(config: dict, output_payload: dict) -> str | None:
    """
    按 config['output'] 配置保存结果到 JSON 文件。

    配置示例：
    output:
      save_json: true
      output_dir: "outputs"
      file_name_rule: "{algo_name}_{level}_{dataset}.json"
      overwrite: true
    """
    output_cfg = config.get("output", {}) or {}
    save_json = bool(output_cfg.get("save_json", True))

    if not save_json:
        return None

    output_dir = output_cfg.get("output_dir", "outputs")
    file_name_rule = output_cfg.get(
        "file_name_rule",
        "{algo_name}_{level}_{dataset}.json"
    )
    overwrite = bool(output_cfg.get("overwrite", True))

    algo_name = config["submission"]["algo_name"]
    level = config["task"]["level"]
    dataset = config["task"]["dataset"]

    file_name = file_name_rule.format(
        algo_name=algo_name,
        level=level,
        dataset=dataset,
    )

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, file_name)

    if (not overwrite) and os.path.exists(output_path):
        raise FileExistsError(f"Output file already exists: {output_path}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    return output_path