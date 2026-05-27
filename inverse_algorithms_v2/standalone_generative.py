import inspect
import json
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class DirectResult:
    population: np.ndarray
    fitness: np.ndarray
    total_violation: np.ndarray
    pred: np.ndarray
    generator_score: Optional[np.ndarray] = None


class RidgeTabPFNEnsembleRegressor:
    """Ridge + TabPFN 打分器。

    - Ridge 一定启用，保证稳定。
    - TabPFN 如果环境已安装，则每个目标单独训练一个 TabPFNRegressor。
    - 如果 TabPFN 不可用或训练失败，会自动退化为 Ridge-only，并给 warning。
    """

    def __init__(
        self,
        *,
        random_state: int = 42,
        ridge_alpha: float = 1.0,
        ridge_weight: float = 0.5,
        tabpfn_weight: float = 0.5,
        use_tabpfn: bool = True,
        tabpfn_device: str = "cpu",
    ):
        self.random_state = int(random_state)
        self.ridge_alpha = float(ridge_alpha)
        self.ridge_weight = float(ridge_weight)
        self.tabpfn_weight = float(tabpfn_weight)
        self.use_tabpfn = bool(use_tabpfn)
        self.tabpfn_device = tabpfn_device
        self.ridge_model = None
        self.tabpfn_models: List[Any] = []
        self.has_tabpfn = False

    def fit(self, X: np.ndarray, Y: np.ndarray):
        if Y.ndim == 1:
            Y = Y[:, None]

        self.ridge_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=self.ridge_alpha)),
        ])
        self.ridge_model.fit(X, Y)

        self.tabpfn_models = []
        self.has_tabpfn = False
        if not self.use_tabpfn:
            return self

        try:
            from tabpfn import TabPFNRegressor  # type: ignore
        except Exception as exc:
            warnings.warn(
                f"TabPFNRegressor 不可用，Ridge+TabPFN scorer 退化为 Ridge-only。原始错误: {exc}",
                RuntimeWarning,
            )
            return self

        for j in range(Y.shape[1]):
            try:
                model = self._make_tabpfn_regressor(TabPFNRegressor)
                model.fit(X, Y[:, j])
                self.tabpfn_models.append(model)
            except Exception as exc:
                warnings.warn(
                    f"第 {j} 个目标的 TabPFNRegressor 训练失败，退化为 Ridge-only。原始错误: {exc}",
                    RuntimeWarning,
                )
                self.tabpfn_models = []
                self.has_tabpfn = False
                return self

        self.has_tabpfn = len(self.tabpfn_models) == Y.shape[1]
        return self

    def _make_tabpfn_regressor(self, cls):
        sig = inspect.signature(cls)
        kwargs = {}
        if "device" in sig.parameters:
            kwargs["device"] = self.tabpfn_device
        if "random_state" in sig.parameters:
            kwargs["random_state"] = self.random_state
        if "ignore_pretraining_limits" in sig.parameters:
            kwargs["ignore_pretraining_limits"] = True
        return cls(**kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        ridge_pred = self.ridge_model.predict(X)
        if ridge_pred.ndim == 1:
            ridge_pred = ridge_pred[:, None]

        if not self.has_tabpfn:
            return ridge_pred

        try:
            tab_preds = []
            for model in self.tabpfn_models:
                p = np.asarray(model.predict(X), dtype=float)
                tab_preds.append(p.reshape(-1))
            tab_pred = np.stack(tab_preds, axis=1)
            denom = max(1e-12, self.ridge_weight + self.tabpfn_weight)
            return (self.ridge_weight * ridge_pred + self.tabpfn_weight * tab_pred) / denom
        except Exception as exc:
            warnings.warn(
                f"TabPFN 预测失败，使用 Ridge-only。原始错误: {exc}",
                RuntimeWarning,
            )
            return ridge_pred


class BaseStandaloneInverseRecommender:
    """不依赖外部 forward surrogate_model 的独立逆向算法基类。

    BO / GAN / VAE / Diffusion / LLM-prior 均不挂 Ridge/GPR/SVR surrogate_model。
    对独立生成式模型，流程为：深度生成模型生成 n_generate 个候选点，
    再用 Ridge + TabPFN ensemble scorer 对候选点预测目标并按 target violation 排序。
    """

    def __init__(
        self,
        features: List[str],
        target: Union[str, List[Dict[str, Any]]],
        optimizer_params: Optional[Dict[str, Any]] = None,
        objective_weights: Optional[Dict[str, float]] = None,
        random_state: int = 42,
        **kwargs: Any,
    ):
        self.feature_cols = list(features)
        if isinstance(target, str):
            self.target_specs = json.loads(target)
        else:
            self.target_specs = target
        self.target_cols = [spec["header"] for spec in self.target_specs]

        self.optimizer_params = dict(optimizer_params or {})
        self.optimizer_params.update(kwargs)
        self.random_state = int(self.optimizer_params.pop("random_state", random_state))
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
        self._target_predictor = None
        self._last_result_df: Optional[pd.DataFrame] = None
        self._source_fitness: Optional[np.ndarray] = None
        self._target_vector: Optional[np.ndarray] = None
        self._target_mean: Optional[np.ndarray] = None
        self._target_std: Optional[np.ndarray] = None

    def run(self, train_data: pd.DataFrame, n_suggestions: int = 10) -> pd.DataFrame:
        self._prepare(train_data)
        result = self._run_direct_algorithm()

        df_pop = pd.DataFrame(result.population, columns=self.feature_cols)
        for i, col in enumerate(self.target_cols):
            df_pop[f"pred_{col}"] = result.pred[:, i]
        df_pop["fitness"] = result.fitness
        df_pop["total_violation"] = result.total_violation
        if result.generator_score is not None:
            df_pop["generator_score"] = result.generator_score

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
            y = df[pred_col]
            if ttype == "between":
                cond = (y >= spec["min"] - tol) & (y <= spec["max"] + tol)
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
            near = df[~sat_all].sort_values("total_violation").head(max(0, n_choose - len(hard_satisfy)))
            chosen = pd.concat([hard_satisfy, near], axis=0)
        return chosen.reset_index(drop=True)

    def _prepare(self, df: pd.DataFrame):
        missing_f = [c for c in self.feature_cols if c not in df.columns]
        if missing_f:
            raise KeyError(f"训练数据中缺少特征列: {missing_f}")

        work_df = df.copy()
        for c in self.target_cols:
            if c not in work_df.columns:
                work_df[c] = np.nan

        X_all = work_df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        Y_all = work_df[self.target_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        valid_feature_mask = np.isfinite(X_all).all(axis=1)
        label_mask = valid_feature_mask & np.isfinite(Y_all).all(axis=1)

        if not valid_feature_mask.any():
            raise ValueError("训练数据中没有可用的特征样本（全部包含 NaN/Inf）。")
        if not label_mask.any():
            raise ValueError("独立生成式/BO算法需要至少一部分完整标签样本来学习目标区域。")

        self._X = X_all[label_mask]
        self._Y = Y_all[label_mask]
        X_for_bounds = X_all[valid_feature_mask]
        lo = X_for_bounds.min(axis=0)
        hi = X_for_bounds.max(axis=0)
        self._feature_bounds = np.stack([lo, hi], axis=1)
        fr = hi - lo
        fr[fr == 0] = 1.0
        self._feature_range = fr
        self._source_fitness, _ = self._score_y(self._Y)
        self._target_vector = self._make_target_vector()
        self._target_mean = np.nanmean(self._Y, axis=0)
        self._target_std = np.nanstd(self._Y, axis=0)
        self._target_std[self._target_std == 0] = 1.0
        self._target_predictor = self._fit_target_predictor(self._X, self._Y)

    def _fit_target_predictor(self, X: np.ndarray, Y: np.ndarray):
        scorer = RidgeTabPFNEnsembleRegressor(
            random_state=self.random_state,
            ridge_alpha=float(self.optimizer_params.get("scorer_ridge_alpha", 1.0)),
            ridge_weight=float(self.optimizer_params.get("scorer_ridge_weight", 0.5)),
            tabpfn_weight=float(self.optimizer_params.get("scorer_tabpfn_weight", 0.5)),
            use_tabpfn=bool(self.optimizer_params.get("scorer_use_tabpfn", True)),
            tabpfn_device=str(self.optimizer_params.get("tabpfn_device", "cpu")),
        )
        return scorer.fit(X, Y)

    def _make_target_vector(self) -> np.ndarray:
        vals = []
        for spec in self.target_specs:
            ttype = spec["type"]
            if ttype == "between":
                vals.append(0.5 * (float(spec["min"]) + float(spec["max"])))
            elif ttype in {"less", "greater"}:
                vals.append(float(spec["value"]))
            elif ttype == "category":
                values = spec.get("values", [spec["value"]])
                vals.append(float(values[0]))
            else:
                raise ValueError(f"未知目标类型: {ttype}")
        return np.asarray(vals, dtype=float)

    def _condition_vector(self) -> np.ndarray:
        return (self._target_vector - self._target_mean) / self._target_std

    def _score_y(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if Y.ndim == 1:
            Y = Y[:, None]
        total_violation = np.zeros(Y.shape[0], dtype=float)
        for i, spec in enumerate(self.target_specs):
            header = spec["header"]
            ttype = spec["type"]
            y = Y[:, i]
            if ttype == "between":
                violation = np.maximum(0.0, spec["min"] - y) + np.maximum(0.0, y - spec["max"])
            elif ttype == "less":
                violation = np.maximum(0.0, y - spec["value"])
            elif ttype == "greater":
                violation = np.maximum(0.0, spec["value"] - y)
            elif ttype == "category":
                values = np.array(spec.get("values", [spec["value"]]), dtype=float)
                violation = np.abs(y[:, None] - values[None, :]).min(axis=1)
            else:
                raise ValueError(f"未知目标类型: {ttype}")
            total_violation += self.objective_weights.get(header, 1.0) * violation
        return -total_violation, total_violation

    def _predict_and_score_x(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = self._target_predictor.predict(X)
        if pred.ndim == 1:
            pred = pred[:, None]
        fitness, total_violation = self._score_y(pred)
        return fitness, total_violation, pred

    def _sample_uniform(self, n_samples: int) -> np.ndarray:
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]
        return self.rng.uniform(lo, hi, size=(n_samples, len(self.feature_cols)))

    def _clip(self, X: np.ndarray) -> np.ndarray:
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]
        return np.clip(X, lo, hi)

    def _elite_samples(self, elite_frac: Optional[float] = None, min_elite: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        frac = float(self.optimizer_params.get("elite_frac", 0.50 if elite_frac is None else elite_frac))
        n_elite = max(min_elite, int(np.ceil(len(self._X) * frac)))
        n_elite = min(len(self._X), n_elite)
        order = np.argsort(self._source_fitness)[::-1]
        idx = order[:n_elite]
        return self._X[idx], self._source_fitness[idx]

    def _finalize(self, X: np.ndarray, generator_score: Optional[np.ndarray] = None) -> DirectResult:
        X = self._clip(np.asarray(X, dtype=float))
        fitness, total_violation, pred = self._predict_and_score_x(X)
        if generator_score is not None and len(generator_score) != len(X):
            generator_score = None
        return DirectResult(X, fitness, total_violation, pred, generator_score)

    def _run_direct_algorithm(self) -> DirectResult:
        raise NotImplementedError


class BayesianOptimizationInverseRecommender(BaseStandaloneInverseRecommender):
    """独立 BO：用内部 GP 建模 source fitness，并通过 UCB 采集函数生成候选。"""

    def _run_direct_algorithm(self) -> DirectResult:
        init_points = int(self.optimizer_params.get("init_points", min(32, len(self._X))))
        n_iterations = int(self.optimizer_params.get("n_iterations", 30))
        candidate_pool = int(self.optimizer_params.get("candidate_pool", 512))
        beta = float(self.optimizer_params.get("beta", 2.0))
        keep_top = int(self.optimizer_params.get("keep_top", 256))

        order = np.argsort(self._source_fitness)[::-1]
        init_idx = order[: max(1, min(init_points, len(order)))]
        X_obs = self._X[init_idx].copy()
        y_obs = self._source_fitness[init_idx].copy()

        gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6),
            normalize_y=True,
            random_state=self.random_state,
            n_restarts_optimizer=int(self.optimizer_params.get("n_restarts_optimizer", 0)),
        )

        for _ in range(n_iterations):
            gp.fit(X_obs, y_obs)
            X_cand = self._sample_uniform(candidate_pool)
            mu, std = gp.predict(X_cand, return_std=True)
            acquisition = mu + beta * std + 1e-9 * self.rng.random(size=len(mu))
            batch_size = int(self.optimizer_params.get("batch_size", 1))
            batch_idx = np.argsort(acquisition)[-batch_size:]
            X_next = X_cand[batch_idx]
            y_next, _, _ = self._predict_and_score_x(X_next)
            X_obs = np.vstack([X_obs, X_next])
            y_obs = np.concatenate([y_obs, y_next])

        order = np.argsort(y_obs)[::-1][:keep_top]
        return self._finalize(X_obs[order], generator_score=y_obs[order])


class BaseDeepGenerativeInverseRecommender(BaseStandaloneInverseRecommender):
    """PyTorch 条件生成式逆向模型基类。"""

    def _ensure_torch(self):
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except Exception as exc:
            raise ImportError(
                "GAN/VAE/Diffusion 深度生成式逆向算法需要安装 PyTorch。"
                "请先安装 torch，例如：pip install torch"
            ) from exc
        return torch, nn, F

    def _torch_device(self, torch):
        device = str(self.optimizer_params.get("device", "cpu"))
        if device == "cuda" and not torch.cuda.is_available():
            warnings.warn("配置 device=cuda，但当前 CUDA 不可用，自动使用 CPU。", RuntimeWarning)
            device = "cpu"
        return torch.device(device)

    def _training_matrix(self, use_elite: bool = True) -> np.ndarray:
        if use_elite:
            X_train, _ = self._elite_samples(
                elite_frac=float(self.optimizer_params.get("elite_frac", 0.60)),
                min_elite=int(self.optimizer_params.get("min_elite", 10)),
            )
        else:
            X_train = self._X
        return np.asarray(X_train, dtype=float)

    def _scale_x(self, X: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        return Xs.astype(np.float32), scaler

    def _inverse_scale_and_clip(self, Xs: np.ndarray, scaler: StandardScaler) -> np.ndarray:
        X = scaler.inverse_transform(np.asarray(Xs, dtype=float))
        return self._clip(X)

    def _rank_generated(self, X_gen: np.ndarray, generator_score: Optional[np.ndarray] = None) -> DirectResult:
        n_generate = int(self.optimizer_params.get("n_generate", 1000))
        X_gen = self._clip(X_gen[:n_generate])
        fit, _, _ = self._predict_and_score_x(X_gen)
        keep_top = int(self.optimizer_params.get("keep_top", min(512, len(X_gen))))
        if generator_score is not None:
            score = fit + float(self.optimizer_params.get("generator_score_weight", 0.0)) * generator_score[:len(fit)]
        else:
            score = fit
        idx = np.argsort(score)[::-1][:keep_top]
        gs = generator_score[idx] if generator_score is not None else None
        return self._finalize(X_gen[idx], generator_score=gs)



class GANInverseRecommender(BaseDeepGenerativeInverseRecommender):
    """Conditional GAN family.

    optimizer.params.variant:
    - cgan / vanilla / original: BCE conditional GAN (Goodfellow et al., 2014; Mirza & Osindero, 2014)
    - wgan_gp: Wasserstein GAN with gradient penalty (Gulrajani et al., 2017)
    - pacgan: packed discriminator for mode-collapse mitigation (Lin et al., 2018)
    - ctgan: tabular-style WGAN-GP + PacGAN + residual generator, inspired by CTGAN (Xu et al., 2019)
    """

    def _run_direct_algorithm(self) -> DirectResult:
        torch, nn, F = self._ensure_torch()
        device = self._torch_device(torch)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        variant = str(self.optimizer_params.get("variant", "cgan")).lower()
        if variant == "original":
            variant = "cgan"
        if variant not in {"cgan", "vanilla", "wgan_gp", "pacgan", "ctgan"}:
            raise ValueError(f"Unsupported GAN variant: {variant}")

        X_train = self._training_matrix(use_elite=bool(self.optimizer_params.get("train_on_elite", True)))
        Xs, scaler = self._scale_x(X_train)
        x_dim = Xs.shape[1]
        c_np = self._condition_vector().astype(np.float32)
        c_dim = len(c_np)
        z_dim = int(self.optimizer_params.get("latent_dim", 16))
        hidden = int(self.optimizer_params.get("hidden_dim", 64))
        epochs = int(self.optimizer_params.get("epochs", 400))
        batch_size = int(self.optimizer_params.get("batch_size", min(32, len(Xs))))
        lr = float(self.optimizer_params.get("lr", 1e-3))
        n_generate = int(self.optimizer_params.get("n_generate", 1000))
        pack_size = int(self.optimizer_params.get("pack_size", 2 if variant in {"pacgan", "ctgan"} else 1))
        n_critic = int(self.optimizer_params.get("n_critic", 3 if variant in {"wgan_gp", "ctgan"} else 1))
        gp_weight = float(self.optimizer_params.get("gradient_penalty_weight", 10.0))
        wasserstein = variant in {"wgan_gp", "ctgan"}

        class ResidualBlock(nn.Module):
            def __init__(self, width):
                super().__init__()
                self.block = nn.Sequential(
                    nn.Linear(width, width), nn.LeakyReLU(0.2),
                    nn.Linear(width, width),
                )

            def forward(self, x):
                return F.leaky_relu(x + self.block(x), 0.2)

        class Generator(nn.Module):
            def __init__(self):
                super().__init__()
                if variant == "ctgan":
                    self.net = nn.Sequential(
                        nn.Linear(z_dim + c_dim, hidden), nn.LeakyReLU(0.2),
                        ResidualBlock(hidden),
                        ResidualBlock(hidden),
                        nn.Linear(hidden, x_dim),
                    )
                else:
                    self.net = nn.Sequential(
                        nn.Linear(z_dim + c_dim, hidden), nn.LeakyReLU(0.2),
                        nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                        nn.Linear(hidden, x_dim),
                    )

            def forward(self, z, c):
                return self.net(torch.cat([z, c], dim=1))

        class Discriminator(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(x_dim * pack_size + c_dim, hidden), nn.LeakyReLU(0.2),
                    nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
                    nn.Linear(hidden, 1),
                )

            def _pack(self, x, c):
                if pack_size <= 1:
                    return torch.cat([x, c], dim=1)
                usable = (x.shape[0] // pack_size) * pack_size
                x = x[:usable]
                c = c[:usable]
                xp = x.reshape(usable // pack_size, x_dim * pack_size)
                cp = c.reshape(usable // pack_size, pack_size, c_dim).mean(dim=1)
                return torch.cat([xp, cp], dim=1)

            def forward(self, x, c):
                return self.net(self._pack(x, c))

        def gradient_penalty(D, real, fake, c):
            if pack_size > 1:
                usable = min(real.shape[0], fake.shape[0])
                usable = (usable // pack_size) * pack_size
                real, fake, c = real[:usable], fake[:usable], c[:usable]
            alpha = torch.rand(real.shape[0], 1, device=device)
            inter = alpha * real + (1.0 - alpha) * fake
            inter.requires_grad_(True)
            d_inter = D(inter, c)
            grad = torch.autograd.grad(
                outputs=d_inter,
                inputs=inter,
                grad_outputs=torch.ones_like(d_inter),
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            if pack_size > 1:
                usable = (grad.shape[0] // pack_size) * pack_size
                grad = grad[:usable].reshape(usable // pack_size, -1)
            return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()

        G = Generator().to(device)
        D = Discriminator().to(device)
        opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
        data = torch.tensor(Xs, dtype=torch.float32, device=device)
        cond_full = torch.tensor(c_np[None, :], dtype=torch.float32, device=device)
        bce = nn.BCEWithLogitsLoss()
        n = data.shape[0]

        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for start_i in range(0, n, batch_size):
                idx = perm[start_i:start_i + batch_size]
                real = data[idx]
                b = real.shape[0]
                if pack_size > 1 and b < pack_size:
                    continue
                c = cond_full.repeat(b, 1)

                for _critic in range(n_critic):
                    z = torch.randn(b, z_dim, device=device)
                    fake = G(z, c).detach()
                    d_real = D(real, c)
                    d_fake = D(fake, c)
                    if wasserstein:
                        d_loss = d_fake.mean() - d_real.mean() + gp_weight * gradient_penalty(D, real, fake, c)
                    else:
                        d_loss = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))
                    opt_d.zero_grad()
                    d_loss.backward()
                    opt_d.step()

                z = torch.randn(b, z_dim, device=device)
                fake = G(z, c)
                d_fake_for_g = D(fake, c)
                if wasserstein:
                    g_adv = -d_fake_for_g.mean()
                else:
                    g_adv = bce(d_fake_for_g, torch.ones_like(d_fake_for_g))
                moment_loss = F.mse_loss(fake.mean(dim=0), data.mean(dim=0))
                g_loss = g_adv + float(self.optimizer_params.get("moment_weight", 0.05)) * moment_loss
                opt_g.zero_grad()
                g_loss.backward()
                opt_g.step()

        with torch.no_grad():
            c = cond_full.repeat(n_generate, 1)
            z = torch.randn(n_generate, z_dim, device=device)
            fake = G(z, c)
            raw_score = D(fake, c).detach().cpu().numpy().reshape(-1)
            if pack_size > 1 and len(raw_score) != n_generate:
                raw_score = np.repeat(raw_score, pack_size)[:n_generate]
            d_score = raw_score if wasserstein else 1.0 / (1.0 + np.exp(-raw_score))
            X_gen = fake.detach().cpu().numpy()

        X = self._inverse_scale_and_clip(X_gen, scaler)
        return self._rank_generated(X, generator_score=d_score)


class VAEInverseRecommender(BaseDeepGenerativeInverseRecommender):
    """Conditional VAE family.

    optimizer.params.variant:
    - cvae / vanilla / original: conditional VAE (Kingma & Welling, 2013; Sohn et al., 2015)
    - beta_vae: beta-weighted KL objective (Higgins et al., 2017)
    - iwae: importance-weighted bound with K samples (Burda et al., 2015)
    - vampprior: mixture-of-posteriors prior with learnable pseudo-inputs (Tomczak & Welling, 2018)
    """

    def _run_direct_algorithm(self) -> DirectResult:
        torch, nn, F = self._ensure_torch()
        device = self._torch_device(torch)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        variant = str(self.optimizer_params.get("variant", "cvae")).lower()
        if variant in {"original", "vae"}:
            variant = "cvae"
        if variant not in {"cvae", "vanilla", "beta_vae", "iwae", "vampprior"}:
            raise ValueError(f"Unsupported VAE variant: {variant}")

        X_train = self._training_matrix(use_elite=bool(self.optimizer_params.get("train_on_elite", True)))
        Xs, scaler = self._scale_x(X_train)
        x_dim = Xs.shape[1]
        c_np = self._condition_vector().astype(np.float32)
        c_dim = len(c_np)
        z_dim = int(self.optimizer_params.get("latent_dim", 8))
        hidden = int(self.optimizer_params.get("hidden_dim", 64))
        epochs = int(self.optimizer_params.get("epochs", 500))
        batch_size = int(self.optimizer_params.get("batch_size", min(32, len(Xs))))
        lr = float(self.optimizer_params.get("lr", 1e-3))
        beta = float(self.optimizer_params.get("kl_beta", 4.0 if variant == "beta_vae" else 0.05))
        iwae_samples = int(self.optimizer_params.get("iwae_samples", 5))
        n_pseudo = int(self.optimizer_params.get("n_pseudo_inputs", min(32, max(4, len(Xs)))))
        n_generate = int(self.optimizer_params.get("n_generate", 1000))

        class CVAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(x_dim + c_dim, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                )
                self.mu = nn.Linear(hidden, z_dim)
                self.logvar = nn.Linear(hidden, z_dim)
                self.decoder = nn.Sequential(
                    nn.Linear(z_dim + c_dim, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, x_dim),
                )
                if variant == "vampprior":
                    idx = np.random.choice(len(Xs), size=n_pseudo, replace=len(Xs) < n_pseudo)
                    init = torch.tensor(Xs[idx], dtype=torch.float32)
                    self.pseudo_x = nn.Parameter(init + 0.01 * torch.randn_like(init))

            def encode(self, x, c):
                h = self.encoder(torch.cat([x, c], dim=1))
                return self.mu(h), torch.clamp(self.logvar(h), -8.0, 8.0)

            def reparam(self, mu, logvar):
                eps = torch.randn_like(mu)
                return mu + eps * torch.exp(0.5 * logvar)

            def decode(self, z, c):
                return self.decoder(torch.cat([z, c], dim=1))

            def forward(self, x, c):
                mu, logvar = self.encode(x, c)
                z = self.reparam(mu, logvar)
                return self.decode(z, c), mu, logvar, z

        model = CVAE().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        data = torch.tensor(Xs, dtype=torch.float32, device=device)
        cond_full = torch.tensor(c_np[None, :], dtype=torch.float32, device=device)
        n = data.shape[0]

        def normal_logprob(z, mu, logvar):
            return -0.5 * (math.log(2.0 * math.pi) + logvar + (z - mu).pow(2) / torch.exp(logvar)).sum(dim=-1)

        def vampprior_logprob(z):
            pseudo_c = cond_full.repeat(model.pseudo_x.shape[0], 1)
            pmu, plogvar = model.encode(model.pseudo_x, pseudo_c)
            z_expand = z[:, None, :]
            comp = -0.5 * (
                math.log(2.0 * math.pi)
                + plogvar[None, :, :]
                + (z_expand - pmu[None, :, :]).pow(2) / torch.exp(plogvar[None, :, :])
            ).sum(dim=-1)
            return torch.logsumexp(comp, dim=1) - math.log(model.pseudo_x.shape[0])

        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for start_i in range(0, n, batch_size):
                idx = perm[start_i:start_i + batch_size]
                x = data[idx]
                c = cond_full.repeat(x.shape[0], 1)

                if variant == "iwae":
                    mu, logvar = model.encode(x, c)
                    log_ws = []
                    for _k in range(iwae_samples):
                        z = model.reparam(mu, logvar)
                        recon = model.decode(z, c)
                        log_pxz = -0.5 * ((recon - x) ** 2).sum(dim=1)
                        log_pz = -0.5 * (math.log(2.0 * math.pi) + z.pow(2)).sum(dim=1)
                        log_qzx = normal_logprob(z, mu, logvar)
                        log_ws.append(log_pxz + log_pz - log_qzx)
                    log_w = torch.stack(log_ws, dim=0)
                    loss = -(torch.logsumexp(log_w, dim=0) - math.log(iwae_samples)).mean()
                else:
                    recon, mu, logvar, z = model(x, c)
                    recon_loss = F.mse_loss(recon, x)
                    if variant == "vampprior":
                        kl = torch.mean(normal_logprob(z, mu, logvar) - vampprior_logprob(z))
                    else:
                        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                    loss = recon_loss + beta * kl

                opt.zero_grad()
                loss.backward()
                opt.step()

        with torch.no_grad():
            c = cond_full.repeat(n_generate, 1)
            if variant == "vampprior" and hasattr(model, "pseudo_x"):
                pseudo_c = cond_full.repeat(model.pseudo_x.shape[0], 1)
                pmu, plogvar = model.encode(model.pseudo_x, pseudo_c)
                comp_idx = torch.randint(0, model.pseudo_x.shape[0], (n_generate,), device=device)
                z = pmu[comp_idx] + torch.randn(n_generate, z_dim, device=device) * torch.exp(0.5 * plogvar[comp_idx])
            else:
                z_scale = float(self.optimizer_params.get("sample_scale", 1.0))
                z = z_scale * torch.randn(n_generate, z_dim, device=device)
            X_gen = model.decode(z, c).detach().cpu().numpy()
            gen_score = -np.linalg.norm(z.detach().cpu().numpy(), axis=1)

        X = self._inverse_scale_and_clip(X_gen, scaler)
        return self._rank_generated(X, generator_score=gen_score)


class DiffusionInverseRecommender(BaseDeepGenerativeInverseRecommender):
    """Conditional diffusion / flow family.

    optimizer.params.variant:
    - ddpm / original: epsilon-prediction DDPM (Ho et al., 2020)
    - ddim: DDIM deterministic sampler with same DDPM training objective (Song et al., 2020)
    - edm: EDM-style noise-conditioned denoising and sigma schedule (Karras et al., 2022)
    - flow_matching / rectified_flow: vector-field regression from noise to data (Lipman et al., 2022)
    """

    def _run_direct_algorithm(self) -> DirectResult:
        torch, nn, F = self._ensure_torch()
        device = self._torch_device(torch)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        variant = str(self.optimizer_params.get("variant", "ddpm")).lower()
        if variant == "original":
            variant = "ddpm"
        if variant == "rectified_flow":
            variant = "flow_matching"
        if variant not in {"ddpm", "ddim", "edm", "flow_matching"}:
            raise ValueError(f"Unsupported Diffusion variant: {variant}")

        X_train = self._training_matrix(use_elite=bool(self.optimizer_params.get("train_on_elite", True)))
        Xs, scaler = self._scale_x(X_train)
        x_dim = Xs.shape[1]
        c_np = self._condition_vector().astype(np.float32)
        c_dim = len(c_np)
        hidden = int(self.optimizer_params.get("hidden_dim", 96))
        epochs = int(self.optimizer_params.get("epochs", 600))
        batch_size = int(self.optimizer_params.get("batch_size", min(32, len(Xs))))
        lr = float(self.optimizer_params.get("lr", 1e-3))
        T = int(self.optimizer_params.get("diffusion_steps", 50))
        n_generate = int(self.optimizer_params.get("n_generate", 1000))

        class TimeConditionedMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.time = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                self.net = nn.Sequential(
                    nn.Linear(x_dim + c_dim + hidden, hidden), nn.SiLU(),
                    nn.Linear(hidden, hidden), nn.SiLU(),
                    nn.Linear(hidden, x_dim),
                )

            def forward(self, x, t, c):
                t_embed = self.time(t[:, None].float())
                return self.net(torch.cat([x, c, t_embed], dim=1))

        model = TimeConditionedMLP().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        data = torch.tensor(Xs, dtype=torch.float32, device=device)
        cond_full = torch.tensor(c_np[None, :], dtype=torch.float32, device=device)
        n = data.shape[0]

        if variant in {"ddpm", "ddim"}:
            betas = torch.linspace(
                float(self.optimizer_params.get("beta_start", 1e-4)),
                float(self.optimizer_params.get("beta_end", 0.02)),
                T,
                device=device,
            )
            alphas = 1.0 - betas
            alpha_bars = torch.cumprod(alphas, dim=0)

            for _ in range(epochs):
                perm = torch.randperm(n, device=device)
                for start_i in range(0, n, batch_size):
                    idx = perm[start_i:start_i + batch_size]
                    x0 = data[idx]
                    b = x0.shape[0]
                    c = cond_full.repeat(b, 1)
                    t = torch.randint(0, T, (b,), device=device)
                    noise = torch.randn_like(x0)
                    ab = alpha_bars[t].view(-1, 1)
                    xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
                    pred_noise = model(xt, t.float() / max(1, T - 1), c)
                    loss = F.mse_loss(pred_noise, noise)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                x = torch.randn(n_generate, x_dim, device=device)
                c = cond_full.repeat(n_generate, 1)
                if variant == "ddim":
                    sample_steps = int(self.optimizer_params.get("sample_steps", min(20, T)))
                    schedule = torch.linspace(T - 1, 0, sample_steps, device=device).long().unique_consecutive()
                    for i, ti_tensor in enumerate(schedule):
                        ti = int(ti_tensor.item())
                        eps = model(x, torch.full((n_generate,), ti / max(1, T - 1), device=device), c)
                        ab_t = alpha_bars[ti]
                        x0_pred = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
                        if i == len(schedule) - 1:
                            x = x0_pred
                        else:
                            tprev = int(schedule[i + 1].item())
                            ab_prev = alpha_bars[tprev]
                            x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps
                else:
                    for ti in reversed(range(T)):
                        eps = model(x, torch.full((n_generate,), ti / max(1, T - 1), device=device), c)
                        beta_t = betas[ti]
                        alpha_t = alphas[ti]
                        ab_t = alpha_bars[ti]
                        mean = (x - beta_t / torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(alpha_t)
                        x = mean + torch.sqrt(beta_t) * torch.randn_like(x) if ti > 0 else mean
                X_gen = x.detach().cpu().numpy()

        elif variant == "edm":
            sigma_min = float(self.optimizer_params.get("sigma_min", 0.002))
            sigma_max = float(self.optimizer_params.get("sigma_max", 1.0))
            for _ in range(epochs):
                perm = torch.randperm(n, device=device)
                for start_i in range(0, n, batch_size):
                    idx = perm[start_i:start_i + batch_size]
                    x0 = data[idx]
                    b = x0.shape[0]
                    c = cond_full.repeat(b, 1)
                    u = torch.rand(b, device=device)
                    sigma = sigma_min * (sigma_max / sigma_min) ** u
                    xt = x0 + sigma[:, None] * torch.randn_like(x0)
                    pred_x0 = model(xt, torch.log(sigma), c)
                    loss = F.mse_loss(pred_x0, x0)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                steps = int(self.optimizer_params.get("sample_steps", min(32, T)))
                sigmas = torch.exp(torch.linspace(math.log(sigma_max), math.log(sigma_min), steps, device=device))
                x = torch.randn(n_generate, x_dim, device=device) * sigmas[0]
                c = cond_full.repeat(n_generate, 1)
                for i, sigma in enumerate(sigmas):
                    pred_x0 = model(x, torch.full((n_generate,), torch.log(sigma).item(), device=device), c)
                    if i == len(sigmas) - 1:
                        x = pred_x0
                    else:
                        next_sigma = sigmas[i + 1]
                        direction = (x - pred_x0) / sigma
                        x = pred_x0 + next_sigma * direction
                X_gen = x.detach().cpu().numpy()

        else:  # flow_matching
            for _ in range(epochs):
                perm = torch.randperm(n, device=device)
                for start_i in range(0, n, batch_size):
                    idx = perm[start_i:start_i + batch_size]
                    x1 = data[idx]
                    b = x1.shape[0]
                    c = cond_full.repeat(b, 1)
                    x0 = torch.randn_like(x1)
                    t = torch.rand(b, device=device)
                    xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
                    target_v = x1 - x0
                    pred_v = model(xt, t, c)
                    loss = F.mse_loss(pred_v, target_v)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                steps = int(self.optimizer_params.get("sample_steps", min(32, T)))
                x = torch.randn(n_generate, x_dim, device=device)
                c = cond_full.repeat(n_generate, 1)
                dt = 1.0 / max(1, steps)
                for i in range(steps):
                    t = torch.full((n_generate,), i / max(1, steps - 1), device=device)
                    x = x + dt * model(x, t, c)
                X_gen = x.detach().cpu().numpy()

        center = Xs.mean(axis=0)
        gen_score = -np.linalg.norm(X_gen - center[None, :], axis=1)
        X = self._inverse_scale_and_clip(X_gen, scaler)
        return self._rank_generated(X, generator_score=gen_score)


class LLMPriorSearchInverseRecommender(BaseStandaloneInverseRecommender):
    """LLM-prior 占位实现：无需外部 API，用可解释规则/先验组合生成候选。"""

    def _run_direct_algorithm(self) -> DirectResult:
        n_samples = int(self.optimizer_params.get("n_samples", 2500))
        keep_top = int(self.optimizer_params.get("keep_top", 512))
        elite_X, _ = self._elite_samples(elite_frac=float(self.optimizer_params.get("elite_frac", 0.30)))
        center = elite_X.mean(axis=0)
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]

        candidates = [elite_X]
        n_interp = n_samples // 3
        a = elite_X[self.rng.integers(0, len(elite_X), size=n_interp)]
        b = elite_X[self.rng.integers(0, len(elite_X), size=n_interp)]
        w = self.rng.uniform(0.2, 0.8, size=(n_interp, 1))
        candidates.append(w * a + (1.0 - w) * b)

        n_edit = n_samples // 3
        edit = np.repeat(center[None, :], n_edit, axis=0)
        for j in range(edit.shape[1]):
            q = self.rng.choice([0.15, 0.35, 0.50, 0.65, 0.85], size=n_edit)
            mask = self.rng.random(n_edit) < 0.45
            edit[mask, j] = lo[j] + q[mask] * (hi[j] - lo[j])
        edit += self.rng.normal(0.0, 0.05, size=edit.shape) * self._feature_range
        candidates.append(edit)

        remaining = max(0, n_samples - sum(len(c) for c in candidates))
        base = elite_X[self.rng.integers(0, len(elite_X), size=remaining)]
        local = base + self.rng.normal(0.0, 0.10, size=base.shape) * self._feature_range
        candidates.append(local)

        X = self._clip(np.vstack(candidates))[:n_samples]
        fit, _, _ = self._predict_and_score_x(X)
        prior_score = -np.linalg.norm((X - center) / self._feature_range, axis=1)
        idx = np.argsort(fit + 0.03 * prior_score)[::-1][:keep_top]
        return self._finalize(X[idx], generator_score=prior_score[idx])
