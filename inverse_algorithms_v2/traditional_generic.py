import json
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    DotProduct,
    Matern,
    RBF,
    WhiteKernel,
)

@dataclass
class OptimizerResult:
    population: np.ndarray
    fitness: np.ndarray
    total_violation: np.ndarray
    pred: np.ndarray
    label_prob: Optional[np.ndarray] = None
    region_penalty: Optional[np.ndarray] = None


class BaseTraditionalInverseRecommender:
    """
    通用传统逆向推荐器：
    - 统一 forward surrogate 训练
    - 统一 target 解析 / fitness 定义
    - 可插拔 optimizer / surrogate model
    - 对外接口兼容现有 GA_Ridge: run(train_data, n_suggestions), chosen_best(n_choose)

    缺标签感知增强：
    - 训练正向模型前，自动删除目标标签缺失（NaN）的样本
    - 若训练数据同时包含“有标签区域”和“无标签区域”，额外训练一个 label-region classifier
    - 逆向优化时对“预测为无标签区域”的候选增加惩罚，避免优化器扎进无法验证的区域
    """

    def __init__(
        self,
        features: List[str],
        target: Union[str, List[Dict[str, Any]]],
        surrogate_model: str = "ridge",
        surrogate_params: Optional[Dict[str, Any]] = None,
        optimizer_name: str = "genetic_algorithm",
        optimizer_params: Optional[Dict[str, Any]] = None,
        objective_weights: Optional[Dict[str, float]] = None,
        random_state: int = 42,
    ):
        self.feature_cols = list(features)
        if isinstance(target, str):
            self.target_specs = json.loads(target)
        else:
            self.target_specs = target
        self.target_cols = [spec["header"] for spec in self.target_specs]

        self.surrogate_model = surrogate_model.lower()
        self.surrogate_params = surrogate_params or {}
        self.optimizer_name = optimizer_name.lower()
        self.optimizer_params = optimizer_params or {}
        self.random_state = int(random_state)
        self.rng = np.random.default_rng(self.random_state)

        self.objective_weights: Dict[str, float] = {header: 1.0 for header in self.target_cols}
        if objective_weights:
            for k, v in objective_weights.items():
                if k not in self.objective_weights:
                    raise KeyError(f"objective_weights 中包含未知目标: {k}")
                self.objective_weights[k] = float(v)

        self._X: Optional[np.ndarray] = None
        self._Y: Optional[np.ndarray] = None
        self._feature_bounds: Optional[np.ndarray] = None
        self._feature_range: Optional[np.ndarray] = None
        self._forward_model = None
        self._last_result_df: Optional[pd.DataFrame] = None

        # 缺标签感知相关状态
        self._all_X: Optional[np.ndarray] = None
        self._label_mask: Optional[np.ndarray] = None
        self._label_region_model = None
        self._default_label_prob: float = 1.0
        self._min_label_prob: float = float(self.optimizer_params.get("min_label_prob", 0.55))
        self._region_penalty_weight: float = float(self.optimizer_params.get("region_penalty_weight", 1.0))
        self._n_labeled: int = 0
        self._n_unlabeled: int = 0

    # ---------------- public API ----------------
    def run(self, train_data: pd.DataFrame, n_suggestions: int = 10) -> pd.DataFrame:
        self._prepare(train_data)
        result = self._run_optimizer()
        df_pop = pd.DataFrame(result.population, columns=self.feature_cols)
        for i, col in enumerate(self.target_cols):
            df_pop[f"pred_{col}"] = result.pred[:, i]
        df_pop["fitness"] = result.fitness
        df_pop["total_violation"] = result.total_violation
        if result.label_prob is not None:
            df_pop["label_prob"] = result.label_prob
        if result.region_penalty is not None:
            df_pop["region_penalty"] = result.region_penalty
        df_pop = df_pop.sort_values(["fitness", "total_violation"], ascending=[False, True])
        df_pop = df_pop.drop_duplicates(subset=self.feature_cols)
        self._last_result_df = df_pop.copy()
        return df_pop.head(n_suggestions).reset_index(drop=True)

    def chosen_best(self, n_choose: int = 10, tol: float = 1e-6) -> pd.DataFrame:
        if self._last_result_df is None:
            raise RuntimeError("尚未调用 run()，没有可供筛选的结果。请先运行 algo.run(...)")

        df = self._last_result_df.copy()
        sat_all = pd.Series(True, index=df.index, dtype=bool)

        for spec in self.target_specs:
            header = spec["header"]
            ttype = spec["type"]
            pred_col = f"pred_{header}"
            if pred_col not in df.columns:
                raise KeyError(f"缺少预测列: {pred_col}")
            y = df[pred_col]
            if ttype == "between":
                lo, hi = spec["min"], spec["max"]
                cond = (y >= lo - tol) & (y <= hi + tol)
            elif ttype == "less":
                cond = y <= spec["value"] + tol
            elif ttype == "greater":
                cond = y >= spec["value"] - tol
            elif ttype == "category":
                values = np.array(spec.get("values", [spec["value"]]), dtype=float)
                diff = np.abs(y.to_numpy()[:, None] - values[None, :])
                cond = pd.Series((diff.min(axis=1) <= tol), index=df.index)
            else:
                raise ValueError(f"未知目标类型: {ttype}")
            sat_all &= cond.fillna(False)

        hard_satisfy = df[sat_all].sort_values("fitness", ascending=False)
        if len(hard_satisfy) >= n_choose:
            chosen = hard_satisfy.head(n_choose)
        else:
            remain = df[~sat_all]
            remain = remain.sort_values(["total_violation", "region_penalty"] if "region_penalty" in remain.columns else ["total_violation"])
            near = remain.head(max(0, n_choose - len(hard_satisfy)))
            chosen = pd.concat([hard_satisfy, near], axis=0)
        return chosen.reset_index(drop=True)

    # ---------------- preparation ----------------
    def _prepare(self, df: pd.DataFrame):
        missing_f = [c for c in self.feature_cols if c not in df.columns]
        if missing_f:
            raise KeyError(f"训练数据中缺少特征列: {missing_f}")

        # 允许高难度下 target 列整体缺失，补成 NaN 后统一走缺标签逻辑
        work_df = df.copy()
        for c in self.target_cols:
            if c not in work_df.columns:
                work_df[c] = np.nan

        X_df = work_df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        Y_df = work_df[self.target_cols].apply(pd.to_numeric, errors="coerce")

        X_all = X_df.to_numpy(dtype=float)
        Y_all = Y_df.to_numpy(dtype=float)

        valid_feature_mask = np.isfinite(X_all).all(axis=1)
        label_mask = valid_feature_mask & np.isfinite(Y_all).all(axis=1)

        if not valid_feature_mask.any():
            raise ValueError("训练数据中没有可用的特征样本（全部包含 NaN/Inf）。")
        if not label_mask.any():
            raise ValueError(
                "训练数据中没有任何完整标签样本，无法训练正向代理模型。"
                "请检查该 level/dataset 是否至少包含部分带 y 的样本。"
            )

        X = X_all[label_mask]
        Y = Y_all[label_mask]
        self._X = X
        self._Y = Y
        self._all_X = X_all[valid_feature_mask]
        self._label_mask = label_mask[valid_feature_mask]
        self._n_labeled = int(label_mask.sum())
        self._n_unlabeled = int(valid_feature_mask.sum() - label_mask.sum())

        # 边界从全部可用特征样本估计，而不是只看有标签样本
        X_for_bounds = X_all[valid_feature_mask]
        lo = X_for_bounds.min(axis=0)
        hi = X_for_bounds.max(axis=0)
        self._feature_bounds = np.stack([lo, hi], axis=1)
        fr = hi - lo
        fr[fr == 0] = 1.0
        self._feature_range = fr

        self._forward_model = self._fit_surrogate_model(X, Y)
        self._label_region_model = self._build_label_region_model(self._all_X, self._label_mask)

    def _fit_surrogate_model(self, X: np.ndarray, Y: np.ndarray):
        model = self._build_surrogate_model()
        try:
            model.fit(X, Y)
            return model
        except Exception as exc:
            warnings.warn(
                f"surrogate_model={self.surrogate_model} 训练失败，回退到 Ridge。原始错误: {exc}",
                RuntimeWarning,
            )
            fallback = Pipeline([
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ])
            fallback.fit(X, Y)
            return fallback
    
    
    def _build_gpr_kernel(self, kernel):
        """
        将 YAML 里的 GPR kernel 字符串转换成 sklearn kernel 对象。

        支持：
        - trend_matern
        - trend_rbf
        - matern
        - rbf
        - dot_matern
        - dot_rbf
        """

        if kernel is None:
            return (
                ConstantKernel(1.0, (1e-3, 1e3))
                * (DotProduct(sigma_0=1.0) + Matern(length_scale=1.0, nu=2.5))
                + WhiteKernel(noise_level=1e-5)
            )

        # 如果已经是 sklearn kernel 对象，直接返回
        if not isinstance(kernel, str):
            return kernel

        name = kernel.lower()

        if name in {"trend_matern", "dot_matern", "linear_matern"}:
            return (
                ConstantKernel(1.0, (1e-3, 1e3))
                * (
                    DotProduct(sigma_0=1.0)
                    + Matern(length_scale=1.0, nu=2.5)
                )
                + WhiteKernel(noise_level=1e-5, 
                              noise_level_bounds=(1e-8, 1e1))
            )

        if name in {"trend_rbf", "dot_rbf", "linear_rbf"}:
            return (
                ConstantKernel(1.0, (1e-3, 1e3))
                * (
                    DotProduct(sigma_0=1.0)
                    + RBF(length_scale=1.0)
                )
                + WhiteKernel(noise_level=1e-5)
            )

        if name == "matern":
            return (
                ConstantKernel(1.0, (1e-3, 1e3))
                * Matern(length_scale=1.0, nu=2.5)
                + WhiteKernel(noise_level=1e-5)
            )

        if name == "rbf":
            return (
                ConstantKernel(1.0, (1e-3, 1e3))
                * RBF(length_scale=1.0)
                + WhiteKernel(noise_level=1e-5)
            )

        raise ValueError(f"未知 GPR kernel 配置: {kernel}")
    
    def _build_surrogate_model(self):
        name = self.surrogate_model
        params = dict(self.surrogate_params)

        if name == "ridge":
            alpha = params.pop("alpha", 1.0)
            estimator = Ridge(alpha=alpha, **params)
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", estimator),
            ])

        if name == "gpr":
            # YAML 里可以写：
            # kernel: trend_matern
            # kernel: trend_rbf
            # kernel: matern
            # kernel: rbf
            #
            # 注意：sklearn 的 GaussianProcessRegressor 不能直接接受字符串 kernel，
            # 所以这里必须把字符串转换成 sklearn kernel 对象。
            kernel = params.pop("kernel", "trend_matern")
            kernel = self._build_gpr_kernel(kernel)

            base = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=params.pop("normalize_y", True),
                random_state=params.pop("random_state", self.random_state),
                n_restarts_optimizer=params.pop("n_restarts_optimizer", 1),
                **params,
            )

            estimator = MultiOutputRegressor(base)

            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", estimator),
            ])

        if name == "svr":
            # 更适合外推的默认配置：linear kernel
            # 纯 RBF SVR 更偏插值；linear / poly 更适合保留全局趋势。
            kernel = params.pop("kernel", "linear")
            C = params.pop("C", 10.0)
            epsilon = params.pop("epsilon", 0.01)
            gamma = params.pop("gamma", "scale")

            estimator = MultiOutputRegressor(
                SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma, **params)
            )

            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", estimator),
            ])

        raise ValueError(f"未知 surrogate_model: {self.surrogate_model}")

    def _build_label_region_model(self, X_all: np.ndarray, label_mask: np.ndarray):
        if X_all is None or label_mask is None or len(X_all) == 0:
            self._default_label_prob = 1.0
            return None

        y_region = np.asarray(label_mask, dtype=int)
        unique = np.unique(y_region)
        if len(unique) < 2:
            self._default_label_prob = float(unique[0]) if len(unique) == 1 else 1.0
            return None

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state)),
        ])
        try:
            model.fit(X_all, y_region)
            self._default_label_prob = float(np.mean(y_region))
            return model
        except Exception as exc:
            warnings.warn(
                f"label region model 训练失败，将不对缺标签区域做显式分类惩罚。原始错误: {exc}",
                RuntimeWarning,
            )
            self._default_label_prob = float(np.mean(y_region))
            return None

    # ---------------- objective ----------------
    def _predict_with_region_awareness(self, pop: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_pred = self._forward_model.predict(pop)
        if y_pred.ndim == 1:
            y_pred = y_pred[:, None]

        total_violation = np.zeros(pop.shape[0], dtype=float)
        for i, spec in enumerate(self.target_specs):
            header = spec["header"]
            ttype = spec["type"]
            y = y_pred[:, i]
            if ttype == "between":
                lower_v = np.maximum(0.0, spec["min"] - y)
                upper_v = np.maximum(0.0, y - spec["max"])
                violation = lower_v + upper_v
            elif ttype == "less":
                violation = np.maximum(0.0, y - spec["value"])
            elif ttype == "greater":
                violation = np.maximum(0.0, spec["value"] - y)
            elif ttype == "category":
                values = np.array(spec.get("values", [spec["value"]]), dtype=float)
                diff = np.abs(y[:, None] - values[None, :])
                violation = diff.min(axis=1)
            else:
                raise ValueError(f"未知目标类型: {ttype}")
            total_violation += self.objective_weights.get(header, 1.0) * violation

        label_prob = np.full(pop.shape[0], self._default_label_prob, dtype=float)
        if self._label_region_model is not None:
            try:
                classes = list(self._label_region_model.named_steps["model"].classes_)
                pos_idx = classes.index(1)
                label_prob = self._label_region_model.predict_proba(pop)[:, pos_idx]
            except Exception:
                pass

        region_penalty = self._region_penalty_weight * np.maximum(0.0, self._min_label_prob - label_prob)
        fitness = -(total_violation + region_penalty)
        return fitness, total_violation, y_pred, label_prob, region_penalty

    def _evaluate_population(self, pop: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fitness, total_violation, y_pred, _, _ = self._predict_with_region_awareness(pop)
        return fitness, total_violation, y_pred

    def _sample_uniform(self, n_samples: int) -> np.ndarray:
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]
        return self.rng.uniform(lo, hi, size=(n_samples, len(self.feature_cols)))

    def _clip(self, X: np.ndarray) -> np.ndarray:
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]
        return np.clip(X, lo, hi)

    def _run_optimizer(self) -> OptimizerResult:
        name = self.optimizer_name
        if name == "genetic_algorithm":
            return self._run_ga()
        if name == "particle_swarm_optimization":
            return self._run_pso()
        if name == "monte_carlo":
            return self._run_monte_carlo()
        if name == "simulated_annealing":
            return self._run_simulated_annealing()
        if name == "wolf_pack":
            return self._run_wolf_pack()
        if name == "ant_colony_optimization":
            return self._run_aco()
        if name == "firefly_algorithm":
            return self._run_firefly()
        if name == "bayesian_optimization":
            return self._run_bayesian_optimization()
        raise ValueError(f"未知 optimizer_name: {self.optimizer_name}")

    def _finalize_result(self, pop: np.ndarray) -> OptimizerResult:
        fitness, total_violation, pred, label_prob, region_penalty = self._predict_with_region_awareness(pop)
        return OptimizerResult(
            population=pop,
            fitness=fitness,
            total_violation=total_violation,
            pred=pred,
            label_prob=label_prob,
            region_penalty=region_penalty,
        )

    def _run_ga(self) -> OptimizerResult:
        pop_size = int(self.optimizer_params.get("pop_size", 100))
        n_generations = int(self.optimizer_params.get("n_generations", 100))
        crossover_prob = float(self.optimizer_params.get("crossover_prob", 0.9))
        mutation_prob = float(self.optimizer_params.get("mutation_prob", 0.1))
        mutation_std = float(self.optimizer_params.get("mutation_std", 0.1))
        elitism = int(self.optimizer_params.get("elitism", max(1, pop_size // 20)))
        pop = self._sample_uniform(pop_size)

        def select_parents(curr_pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
            f = fitness - fitness.min()
            if f.sum() <= 0:
                idx = self.rng.integers(0, len(curr_pop), size=len(curr_pop))
            else:
                idx = self.rng.choice(len(curr_pop), size=len(curr_pop), p=f / f.sum())
            return curr_pop[idx]

        for _ in range(n_generations):
            fitness, _, _ = self._evaluate_population(pop)
            elite_idx = np.argsort(fitness)[-elitism:]
            elite = pop[elite_idx]
            parents = select_parents(pop, fitness)
            children = []
            for i in range(0, pop_size - elitism, 2):
                p1 = parents[i % len(parents)]
                p2 = parents[(i + 1) % len(parents)]
                if self.rng.random() < crossover_prob:
                    alpha = self.rng.random(size=p1.shape)
                    c1 = alpha * p1 + (1 - alpha) * p2
                    c2 = alpha * p2 + (1 - alpha) * p1
                else:
                    c1, c2 = p1.copy(), p2.copy()
                for child in (c1, c2):
                    mask = self.rng.random(size=child.shape) < mutation_prob
                    if mask.any():
                        noise = self.rng.normal(0.0, mutation_std, size=child.shape) * self._feature_range
                        child = child + mask * noise
                    children.append(self._clip(child))
            pop = np.vstack([elite, np.array(children[: max(0, pop_size - elitism)])])
        return self._finalize_result(pop)

    def _run_pso(self) -> OptimizerResult:
        n_particles = int(self.optimizer_params.get("n_particles", self.optimizer_params.get("pop_size", 80)))
        n_iterations = int(self.optimizer_params.get("n_iterations", self.optimizer_params.get("n_generations", 120)))
        w = float(self.optimizer_params.get("w", 0.7))
        c1 = float(self.optimizer_params.get("c1", 1.4))
        c2 = float(self.optimizer_params.get("c2", 1.4))
        X = self._sample_uniform(n_particles)
        V = self.rng.normal(0.0, 0.1, size=X.shape) * self._feature_range
        fitness, _, _ = self._evaluate_population(X)
        pbest = X.copy()
        pbest_fit = fitness.copy()
        gbest = X[np.argmax(fitness)].copy()
        gbest_fit = float(np.max(fitness))
        for _ in range(n_iterations):
            r1 = self.rng.random(size=X.shape)
            r2 = self.rng.random(size=X.shape)
            V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
            X = self._clip(X + V)
            fitness, _, _ = self._evaluate_population(X)
            improved = fitness > pbest_fit
            pbest[improved] = X[improved]
            pbest_fit[improved] = fitness[improved]
            if pbest_fit.max() > gbest_fit:
                gbest = pbest[np.argmax(pbest_fit)].copy()
                gbest_fit = float(np.max(pbest_fit))
        return self._finalize_result(pbest)

    def _run_monte_carlo(self) -> OptimizerResult:
        n_samples = int(self.optimizer_params.get("n_samples", self.optimizer_params.get("budget", 5000)))
        batch_size = int(self.optimizer_params.get("batch_size", 512))
        batches = []
        remaining = n_samples
        while remaining > 0:
            cur = min(batch_size, remaining)
            batches.append(self._sample_uniform(cur))
            remaining -= cur
        pop = np.vstack(batches)
        return self._finalize_result(pop)

    def _run_simulated_annealing(self) -> OptimizerResult:
        n_starts = int(self.optimizer_params.get("n_starts", 32))
        n_iterations = int(self.optimizer_params.get("n_iterations", 200))
        init_temp = float(self.optimizer_params.get("init_temp", 1.0))
        cooling_rate = float(self.optimizer_params.get("cooling_rate", 0.97))
        step_scale = float(self.optimizer_params.get("step_scale", 0.15))
        states = self._sample_uniform(n_starts)
        fitness, _, _ = self._evaluate_population(states)
        best = states.copy()
        best_fit = fitness.copy()
        temp = init_temp
        for _ in range(n_iterations):
            proposal = self._clip(states + self.rng.normal(0.0, step_scale, size=states.shape) * self._feature_range)
            prop_fit, _, _ = self._evaluate_population(proposal)
            delta = prop_fit - fitness
            accept = (delta >= 0) | (self.rng.random(size=len(delta)) < np.exp(np.clip(delta / max(temp, 1e-12), -50, 50)))
            states[accept] = proposal[accept]
            fitness[accept] = prop_fit[accept]
            improved = fitness > best_fit
            best[improved] = states[improved]
            best_fit[improved] = fitness[improved]
            temp *= cooling_rate
        return self._finalize_result(best)

    def _run_wolf_pack(self) -> OptimizerResult:
        pack_size = int(self.optimizer_params.get("pack_size", self.optimizer_params.get("pop_size", 80)))
        n_iterations = int(self.optimizer_params.get("n_iterations", self.optimizer_params.get("n_generations", 120)))
        scout_scale = float(self.optimizer_params.get("scout_scale", 0.25))
        siege_scale = float(self.optimizer_params.get("siege_scale", 0.08))
        wolves = self._sample_uniform(pack_size)
        for _ in range(n_iterations):
            fitness, _, _ = self._evaluate_population(wolves)
            alpha = wolves[np.argmax(fitness)].copy()
            new_wolves = []
            for wolf in wolves:
                direction = alpha - wolf
                scout = wolf + self.rng.normal(0.0, scout_scale, size=wolf.shape) * self._feature_range
                siege = wolf + 0.6 * direction + self.rng.normal(0.0, siege_scale, size=wolf.shape) * self._feature_range
                candidates = np.vstack([wolf, self._clip(scout), self._clip(siege), alpha])
                cand_fit, _, _ = self._evaluate_population(candidates)
                new_wolves.append(candidates[np.argmax(cand_fit)])
            wolves = np.array(new_wolves)
        return self._finalize_result(wolves)

    def _run_aco(self) -> OptimizerResult:
        colony_size = int(self.optimizer_params.get("colony_size", self.optimizer_params.get("pop_size", 80)))
        n_iterations = int(self.optimizer_params.get("n_iterations", self.optimizer_params.get("n_generations", 80)))
        elite_frac = float(self.optimizer_params.get("elite_frac", 0.2))
        evaporation = float(self.optimizer_params.get("evaporation", 0.7))
        pop = self._sample_uniform(colony_size)
        sigma = np.tile(self._feature_range, (colony_size, 1)) * 0.5
        for _ in range(n_iterations):
            fitness, _, _ = self._evaluate_population(pop)
            order = np.argsort(fitness)[::-1]
            pop = pop[order]
            sigma = sigma[order]
            n_elite = max(2, int(colony_size * elite_frac))
            elite = pop[:n_elite]
            elite_sigma = sigma[:n_elite]
            weights = np.linspace(n_elite, 1, n_elite)
            weights = weights / weights.sum()
            ants = []
            ants_sigma = []
            for _j in range(colony_size):
                idx = self.rng.choice(n_elite, p=weights)
                mean = elite[idx]
                std = np.maximum(elite_sigma[idx], 0.05 * self._feature_range)
                ant = self._clip(self.rng.normal(mean, std))
                ants.append(ant)
                ants_sigma.append(std * evaporation)
            pop = np.array(ants)
            sigma = np.array(ants_sigma)
        return self._finalize_result(pop)

    def _run_firefly(self) -> OptimizerResult:
        n_fireflies = int(self.optimizer_params.get("n_fireflies", self.optimizer_params.get("pop_size", 60)))
        n_iterations = int(self.optimizer_params.get("n_iterations", self.optimizer_params.get("n_generations", 100)))
        beta0 = float(self.optimizer_params.get("beta0", 1.0))
        gamma = float(self.optimizer_params.get("gamma", 1.0))
        alpha = float(self.optimizer_params.get("alpha", 0.2))
        pop = self._sample_uniform(n_fireflies)
        for _ in range(n_iterations):
            fitness, _, _ = self._evaluate_population(pop)
            for i in range(n_fireflies):
                for j in range(n_fireflies):
                    if fitness[j] > fitness[i]:
                        r2 = np.sum(((pop[i] - pop[j]) / self._feature_range) ** 2)
                        beta = beta0 * np.exp(-gamma * r2)
                        step = beta * (pop[j] - pop[i])
                        noise = alpha * self.rng.normal(0.0, 1.0, size=pop[i].shape) * self._feature_range
                        pop[i] = self._clip(pop[i] + step + noise)
            alpha *= 0.98
        return self._finalize_result(pop)

    def _run_bayesian_optimization(self) -> OptimizerResult:
        init_points = int(self.optimizer_params.get("init_points", 32))
        n_iterations = int(self.optimizer_params.get("n_iterations", 60))
        candidate_pool = int(self.optimizer_params.get("candidate_pool", 512))
        xi = float(self.optimizer_params.get("xi", 0.01))
        X_obs = self._sample_uniform(init_points)
        y_obs, _, _ = self._evaluate_population(X_obs)
        gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6),
            normalize_y=True,
            random_state=self.random_state,
        )
        for _ in range(n_iterations):
            gp.fit(X_obs, y_obs)
            X_cand = self._sample_uniform(candidate_pool)
            mu, std = gp.predict(X_cand, return_std=True)
            best = np.max(y_obs)
            acquisition = mu + xi * std + 1e-9 * self.rng.random(size=len(mu))
            x_next = X_cand[np.argmax(acquisition)][None, :]
            y_next, _, _ = self._evaluate_population(x_next)
            X_obs = np.vstack([X_obs, x_next])
            y_obs = np.concatenate([y_obs, y_next])
        return self._finalize_result(X_obs)


class TraditionalInverseRecommender(BaseTraditionalInverseRecommender):
    def __init__(
        self,
        features: List[str],
        target: Union[str, List[Dict[str, Any]]],
        optimizer_name: str,
        surrogate_model: str,
        optimizer_params: Optional[Dict[str, Any]] = None,
        surrogate_params: Optional[Dict[str, Any]] = None,
        objective_weights: Optional[Dict[str, float]] = None,
        random_state: int = 42,
        **kwargs: Any,
    ):
        merged_optimizer_params = dict(optimizer_params or {})
        merged_optimizer_params.update(kwargs)
        super().__init__(
            features=features,
            target=target,
            surrogate_model=surrogate_model,
            surrogate_params=surrogate_params,
            optimizer_name=optimizer_name,
            optimizer_params=merged_optimizer_params,
            objective_weights=objective_weights,
            random_state=random_state,
        )


OPTIMIZER_ALIASES = {
    "ga": "genetic_algorithm",
    "pso": "particle_swarm_optimization",
    "mc": "monte_carlo",
    "sa": "simulated_annealing",
    "wolf": "wolf_pack",
    "aco": "ant_colony_optimization",
    "firefly": "firefly_algorithm",
    "bo": "bayesian_optimization",
}

SURROGATE_ALIASES = {
    "ridge": "ridge",
    "gpr": "gpr",
    "svr": "svr",
}


def build_inverse_recommender(
    features: List[str],
    target: Union[str, List[Dict[str, Any]]],
    optimizer_name: str,
    surrogate_model: str,
    optimizer_params: Optional[Dict[str, Any]] = None,
    surrogate_params: Optional[Dict[str, Any]] = None,
    objective_weights: Optional[Dict[str, float]] = None,
    random_state: int = 42,
) -> TraditionalInverseRecommender:
    opt = OPTIMIZER_ALIASES.get(optimizer_name.lower(), optimizer_name.lower())
    sur = SURROGATE_ALIASES.get(surrogate_model.lower(), surrogate_model.lower())
    return TraditionalInverseRecommender(
        features=features,
        target=target,
        optimizer_name=opt,
        surrogate_model=sur,
        optimizer_params=optimizer_params,
        surrogate_params=surrogate_params,
        objective_weights=objective_weights,
        random_state=random_state,
    )
