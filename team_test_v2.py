import argparse
import json
import os
from pathlib import Path
import pandas as pd
import yaml

from synthetic_data.oracle_0 import make_polymer_oracle, generate_and_export
from inverse_metrics.metrics import (
    _metrics1,
    _metrics2,
    _metrics3,
    _metrics4,
    _metrics5,
    _metrics6,
    _metrics7
)
from inverse_algorithms_v2.registry import get_algorithm_class
from inverse_utils.metrics_utils import flatten_dict, compute_total_score, log_total_score_pack, save_result_json


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_task_definition(task_registry_path: str, level: str, dataset: str) -> tuple[list, str]:
    with open(task_registry_path, "r", encoding="utf-8") as f:
        registry = json.load(f)

    if level not in registry:
        raise ValueError(f"Level '{level}' not found in task registry.")

    if dataset not in registry[level]:
        raise ValueError(f"Dataset '{dataset}' not found under level '{level}'.")

    task_def = registry[level][dataset]
    features = task_def["features"]
    targets = json.dumps(task_def["targets"], ensure_ascii=False, indent=2)
    return features, targets


def build_algorithm(config: dict, features: list, targets: str):
    optimizer_name = config["algorithm"]["optimizer"]["name"]
    optimizer_params = config["algorithm"]["optimizer"].get("params", {})

    # Standalone algorithms such as BO / GAN / VAE / Diffusion / LLM-prior
    # do not attach an external forward surrogate_model. For backward
    # compatibility, old GA/PSO/... cards can still provide ridge/gpr/svr here.
    surrogate_cfg = config["algorithm"].get("surrogate_model") or {"name": "none", "params": {}}
    surrogate_name = surrogate_cfg.get("name", "none") or "none"
    surrogate_params = surrogate_cfg.get("params", {}) or {}

    algo_cls = get_algorithm_class(optimizer_name, surrogate_name)

    algo = algo_cls(
        features=features,
        target=targets,
        surrogate_params=surrogate_params,
        **optimizer_params,
    )
    return algo


def main(config_path: str, task_registry_path: str):
    # print("Starting your inverse algorithm test...")

    config = load_yaml(config_path)

    # 1. 读取任务配置
    task_cfg = config["task"]
    level = task_cfg["level"]
    dataset = task_cfg["dataset"]
    split = task_cfg["split"]
    design = task_cfg["design"]
    seed = task_cfg["seed"]

    features, targets = load_task_definition(
        task_registry_path=task_registry_path,
        level=level,
        dataset=dataset,
    )

    # 2. 生成合成数据
    oracle, idx = make_polymer_oracle(dim=len(features), level=level)
    paths = generate_and_export(
        oracle,
        n=30,
        split=split,
        design=design,
        out_dir=f"synthetic_data/{oracle.cfg.level}",
        stem=dataset,
        targets=targets,
        seed=seed,
    )
    source_df = pd.read_csv(paths.get("csv"))
    # print(f"Source data shape: {source_df.shape}")
    # print(source_df)

    # 3. 构建逆向算法
    algo = build_algorithm(config, features, targets)

    optimizer_params = config["algorithm"]["optimizer"].get("params", {})
    surrogate_cfg = config["algorithm"].get("surrogate_model") or {"name": "none", "params": {}}
    surrogate_params = surrogate_cfg.get("params", {}) or {}

    algo_params = {
        "optimizer_name": config["algorithm"]["optimizer"]["name"],
        "optimizer_params": optimizer_params,
        "surrogate_model_name": surrogate_cfg.get("name", "none"),
        "surrogate_model_params": surrogate_params,
    }

    # 3.1 运行算法
    n_suggestions = config["evaluation"]["recommend"]["n_suggestions"]
    result_df = algo.run(train_data=source_df, n_suggestions=n_suggestions)
    # print(result_df)

    # 3.2 筛选样本
    n_choose = config["evaluation"]["recommend"]["n_choose"]
    select_df = algo.chosen_best(n_choose=n_choose)
    # print(select_df)

    # 3.3 获取真实值
    validate_df = oracle.validate(select_df, tag="clean")
    # print(validate_df)

    # 4. 逆向指标计算
    hit_rate = _metrics1(data=validate_df, targets=targets)
    # print(hit_rate)

    diversity_score = _metrics3(data=validate_df, feature_cols=features)
    # print(diversity_score)

    pareto_hv = _metrics4(source_data=source_df, new_data=validate_df, target=targets)
    # print(pareto_hv)

    topk_cfg = config["evaluation"]["topk"]
    res_topk = _metrics5(
        algo=algo,
        source_df=source_df,
        targets=targets,
        oracle=oracle,
        K=topk_cfg["K"],
        n_rounds=topk_cfg["n_rounds"],
        min_success=topk_cfg["min_success"],
    )
    # print(res_topk)

    dss_cfg = config["evaluation"]["dss"]
    dss = _metrics6(
        algo,
        targets,
        oracle,
        count=dss_cfg["count"],
    )
    # print(dss)

    stability = _metrics7(
        algo=algo,
        oracle=oracle,
        targets=targets,
        count=30,
        level=oracle.cfg.level,
        split="train",
        design="lhs",
        dataset_seeds=[11, 22, 33, 44, 55, 66, 77, 88, 99, 111],
        n_suggestions=100,
        n_choose=5,
    )
    # print(stability)

    score_pack = compute_total_score(
        hit_rate=hit_rate,
        diversity_score=diversity_score,
        pareto_hv=pareto_hv,
        res_topk=res_topk,
        dss=dss,
        stability=stability,
        K=topk_cfg["K"],
        n_rounds=topk_cfg["n_rounds"]
    )
    # print("Total score pack:", score_pack)

    # 保存结果至JSON文件
    output = {
        "submission": config.get("submission", {}),
        "task": config.get("task", {}),
        "algorithm": config.get("algorithm", {}),
        "evaluation": config.get("evaluation", {}),
        "mlflow": {
            "enabled": config.get("mlflow", {}).get("enabled", False),
            "experiment_name": config.get("mlflow", {}).get("experiment_name"),
            "run_name": config.get("mlflow", {}).get("run_name"),
            "tags": config.get("mlflow", {}).get("tags", {}),
        },
        "results": {
            "hit_rate": hit_rate,
            "diversity_score": diversity_score,
            "pareto_hv": pareto_hv,
            "topk": {
                "first_success_round": res_topk.get("first_success_round"),
                "total_success_within_budget": res_topk.get("total_success_within_budget"),
                "reach_min_success": res_topk.get("reach_min_success"),
                "n_rounds_budget": res_topk.get("n_rounds_budget"),
                "K": res_topk.get("K"),
                "min_success": res_topk.get("min_success"),
                "hit_rate_n_rounds": res_topk.get("hit_rate_n_rounds"),
                "hit_rate_n_rounds_each": res_topk.get("hit_rate_n_rounds_each"),
                "hit_rate_n_rounds_ge_1": res_topk.get("hit_rate_n_rounds_ge_1"),
                "hit_rate_n_rounds_ge_2": res_topk.get("hit_rate_n_rounds_ge_2"),
                "hit_rate_n_rounds_ge_1_each": res_topk.get("hit_rate_n_rounds_ge_1_each"),
                "hit_rate_n_rounds_ge_2_each": res_topk.get("hit_rate_n_rounds_ge_2_each"),
            },
            "dss": {
                "hit_rate_by_size": dss.get("hit_rate_by_size"),
                "hit_rate_ge_1_by_size": dss.get("hit_rate_ge_1_by_size"),
                "hit_rate_ge_2_by_size": dss.get("hit_rate_ge_2_by_size"),
                "dss_min_hit_rate": dss.get("dss_min_hit_rate"),
                "dss_ratio_small_to_large": dss.get("dss_ratio_small_to_large"),
                "size_order": dss.get("size_order"),
            },
            "stability": stability,
            "score_pack": score_pack,
        }
    }

    output_path = save_result_json(config, output)
    if output_path is not None:
        print(f"Result JSON saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--task-registry", type=str, required=True, help="Path to task registry JSON file")
    args = parser.parse_args()

    main(config_path=args.config, task_registry_path=args.task_registry)