import argparse
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


MODEL_NAME = "Diffusion_FlowMatching"
DEFAULT_CONFIG = "inverse_algo_card/algo_card_Diffusion_FlowMatching.yaml"
DEFAULT_LEVELS = ["L1", "L2", "L3", "L4", "L5"]
DEFAULT_DATASETS = ["Dataset-1", "Dataset-2", "Dataset-3", "Dataset-4", "Dataset-5", "Dataset-6"]


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def build_runtime_config(base_cfg: dict, level: str, dataset: str, output_root: Path) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("submission", {})
    cfg["submission"]["algo_name"] = MODEL_NAME
    cfg.setdefault("task", {})
    cfg["task"]["level"] = level
    cfg["task"]["dataset"] = dataset
    cfg["task"].setdefault("split", "train")
    cfg["task"].setdefault("design", "lhs")
    cfg["task"].setdefault("seed", 42)
    cfg.setdefault("output", {})
    cfg["output"]["save_json"] = True
    cfg["output"]["output_dir"] = str(output_root / level / dataset)
    cfg["output"]["file_name_rule"] = "{algo_name}_{level}_{dataset}.json"
    cfg["output"]["overwrite"] = True
    if "mlflow" in cfg and isinstance(cfg["mlflow"], dict):
        cfg["mlflow"]["run_name"] = f"{MODEL_NAME}_{level}_{dataset}"
    return cfg


def run_one(team_test_script: Path, task_registry: Path, runtime_cfg: dict, *, keep_temp_configs: bool, temp_config_dir: Path) -> int:
    if keep_temp_configs:
        temp_config_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = temp_config_dir / f"{MODEL_NAME}_{runtime_cfg['task']['level']}_{runtime_cfg['task']['dataset']}.yaml"
        write_yaml(cfg_path, runtime_cfg)
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.safe_dump(runtime_cfg, f, allow_unicode=True, sort_keys=False)
            cfg_path = Path(f.name)
    cmd = [sys.executable, str(team_test_script), "--config", str(cfg_path), "--task-registry", str(task_registry)]
    try:
        return subprocess.call(cmd)
    finally:
        if not keep_temp_configs:
            try:
                cfg_path.unlink(missing_ok=True)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description=f"Batch run {MODEL_NAME} on L1-L5 and Dataset-1-Dataset-6.")
    parser.add_argument("--project-root", type=str, default=".")
    parser.add_argument("--task-registry", type=str, default="task_registry.json")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--team-test-script", type=str, default="team_test_v2.py")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--levels", nargs="*", default=DEFAULT_LEVELS)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--keep-temp-configs", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    config_path = (project_root / args.config).resolve()
    task_registry = (project_root / args.task_registry).resolve()
    team_test_script = (project_root / args.team_test_script).resolve()
    output_root = (project_root / args.output_root).resolve()
    temp_config_dir = project_root / "temp_batch_configs" / MODEL_NAME

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not task_registry.exists():
        raise FileNotFoundError(f"Task registry not found: {task_registry}")
    if not team_test_script.exists():
        raise FileNotFoundError(f"Team test script not found: {team_test_script}")

    base_cfg = load_yaml(config_path)
    jobs = []
    for level in args.levels:
        for dataset in args.datasets:
            runtime_cfg = build_runtime_config(base_cfg, level, dataset, output_root)
            jobs.append((level, dataset, runtime_cfg))

    print("=" * 80)
    print(f"Batch model: {MODEL_NAME}")
    print(f"Config: {config_path}")
    print(f"Total jobs: {len(jobs)}")
    print("=" * 80)

    ok, fail = 0, 0
    failed_jobs = []
    for i, (level, dataset, runtime_cfg) in enumerate(jobs, start=1):
        print("=" * 80)
        print(f"[{i}/{len(jobs)}] Running {MODEL_NAME} | {level} | {dataset}")
        code = run_one(team_test_script, task_registry, runtime_cfg, keep_temp_configs=args.keep_temp_configs, temp_config_dir=temp_config_dir)
        if code == 0:
            ok += 1
            print(f"[OK] {MODEL_NAME} | {level} | {dataset}")
        else:
            fail += 1
            failed_jobs.append((level, dataset, code))
            print(f"[FAIL] {MODEL_NAME} | {level} | {dataset} | exit_code={code}")

    print("=" * 80)
    print(f"Finished {MODEL_NAME}. success={ok}, failed={fail}")
    if failed_jobs:
        print("Failed jobs:")
        for level, dataset, code in failed_jobs:
            print(f"  - {MODEL_NAME} | {level} | {dataset} | exit_code={code}")


if __name__ == "__main__":
    main()
