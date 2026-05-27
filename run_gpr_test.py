import argparse
import copy
import json
import sys
import subprocess
import tempfile
from pathlib import Path

import yaml


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_task_registry(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_algo_cards(algo_card_dir: Path):
    for p in sorted(algo_card_dir.glob("*.yaml")):
        name = p.stem

        if name.lower().startswith("readme"):
            continue
        if "_BO_" in name or name.startswith("algo_card_BO_"):
            continue

        yield p


def derive_algo_name_from_card(card_path: Path, cfg: dict) -> str:
    algo_name = cfg.get("submission", {}).get("algo_name")
    if algo_name:
        return str(algo_name)

    stem = card_path.stem
    if stem.startswith("algo_card_"):
        return stem[len("algo_card_"):]
    return stem


def build_runtime_config(
    base_cfg: dict,
    *,
    level: str,
    dataset: str,
    output_root: Path,
    algo_name: str,
) -> dict:
    cfg = copy.deepcopy(base_cfg)

    cfg.setdefault("task", {})
    cfg["task"]["level"] = level
    cfg["task"]["dataset"] = dataset

    cfg.setdefault("output", {})
    cfg["output"]["save_json"] = True
    cfg["output"]["output_dir"] = str(output_root / level / dataset)
    cfg["output"]["file_name_rule"] = "{algo_name}_{level}_{dataset}.json"
    cfg["output"]["overwrite"] = True

    cfg.setdefault("submission", {})
    cfg["submission"]["algo_name"] = algo_name

    if "mlflow" in cfg and isinstance(cfg["mlflow"], dict):
        cfg["mlflow"]["run_name"] = f"{algo_name}_{level}_{dataset}"

    return cfg


def run_one(
    team_test_script: Path,
    task_registry: Path,
    runtime_cfg: dict,
    *,
    keep_temp: bool = False,
) -> int:
    if keep_temp:
        temp_dir = Path("temp_batch_configs")
        temp_dir.mkdir(parents=True, exist_ok=True)

        cfg_name = (
            f"{runtime_cfg['submission']['algo_name']}_"
            f"{runtime_cfg['task']['level']}_"
            f"{runtime_cfg['task']['dataset']}.yaml"
        )
        cfg_path = temp_dir / cfg_name

        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(runtime_cfg, f, allow_unicode=True, sort_keys=False)

        cmd = [
            sys.executable,
            str(team_test_script),
            "--config",
            str(cfg_path),
            "--task-registry",
            str(task_registry),
        ]
        return subprocess.call(cmd)

    with tempfile.NamedTemporaryFile(
        "w",
        suffix=".yaml",
        delete=False,
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(runtime_cfg, f, allow_unicode=True, sort_keys=False)
        temp_cfg_path = Path(f.name)

    try:
        cmd = [
            sys.executable,
            str(team_test_script),
            "--config",
            str(temp_cfg_path),
            "--task-registry",
            str(task_registry),
        ]
        return subprocess.call(cmd)
    finally:
        try:
            temp_cfg_path.unlink(missing_ok=True)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=str,
        default=".",
        help="项目根目录（包含 team_test_v2.py 和 inverse_algo_card/）",
    )
    parser.add_argument(
        "--task-registry",
        type=str,
        required=True,
        help="task_registry.json 路径",
    )
    parser.add_argument(
        "--algo-card-dir",
        type=str,
        default="inverse_algo_card",
        help="算法卡目录",
    )
    parser.add_argument(
        "--team-test-script",
        type=str,
        default="team_test_v2.py",
        help="主运行脚本路径",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs",
        help="结果输出根目录",
    )
    parser.add_argument(
        "--levels",
        nargs="*",
        default=None,
        help="只跑指定 levels，例如 L1 L2",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="只跑指定 datasets，例如 Dataset-1 Dataset-2",
    )
    parser.add_argument(
        "--algos",
        nargs="*",
        default=None,
        help="只跑指定 GPR 算法名，例如 GA_GPR PSO_GPR",
    )
    parser.add_argument(
        "--keep-temp-configs",
        action="store_true",
        help="保留自动生成的临时 yaml 配置",
    )

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    task_registry_path = Path(args.task_registry).resolve()
    algo_card_dir = (project_root / args.algo_card_dir).resolve()
    team_test_script = (project_root / args.team_test_script).resolve()
    output_root = (project_root / args.output_root).resolve()

    registry = load_task_registry(task_registry_path)

    selected_levels = args.levels if args.levels else sorted(registry.keys())

    jobs = []

    for card_path in iter_algo_cards(algo_card_dir):
        base_cfg = load_yaml(card_path)
        algo_name = derive_algo_name_from_card(card_path, base_cfg)

        # 只跑 GPR 模型，自动跳过 SVR / Ridge / 其他模型
        if "GPR" not in algo_name.upper():
            continue

        # 如果用户额外指定 --algos，则只在 GPR 算法里继续筛选
        if args.algos and algo_name not in args.algos:
            continue

        for level in selected_levels:
            if level not in registry:
                print(f"[SKIP] level not found in task_registry: {level}")
                continue

            available_datasets = sorted(registry[level].keys())
            selected_datasets = args.datasets if args.datasets else available_datasets

            for dataset in selected_datasets:
                if dataset not in registry[level]:
                    print(
                        f"[SKIP] {algo_name} | {level} | {dataset} "
                        f"not found in task_registry"
                    )
                    continue

                runtime_cfg = build_runtime_config(
                    base_cfg,
                    level=level,
                    dataset=dataset,
                    output_root=output_root,
                    algo_name=algo_name,
                )

                jobs.append((algo_name, level, dataset, runtime_cfg))

    print(f"Total GPR jobs: {len(jobs)}")

    if not jobs:
        print("No GPR jobs to run.")
        return

    ok, fail = 0, 0
    failed_jobs = []

    for i, (algo_name, level, dataset, runtime_cfg) in enumerate(jobs, start=1):
        print("=" * 80)
        print(f"[{i}/{len(jobs)}] Running {algo_name} | {level} | {dataset}")

        code = run_one(
            team_test_script=team_test_script,
            task_registry=task_registry_path,
            runtime_cfg=runtime_cfg,
            keep_temp=args.keep_temp_configs,
        )

        if code == 0:
            ok += 1
            print(f"[OK] {algo_name} | {level} | {dataset}")
        else:
            fail += 1
            failed_jobs.append((algo_name, level, dataset, code))
            print(f"[FAIL] {algo_name} | {level} | {dataset} | exit_code={code}")

    print("=" * 80)
    print(f"Finished. success={ok}, failed={fail}")

    if failed_jobs:
        print("Failed jobs:")
        for algo_name, level, dataset, code in failed_jobs:
            print(f"  - {algo_name} | {level} | {dataset} | exit_code={code}")


if __name__ == "__main__":
    main()