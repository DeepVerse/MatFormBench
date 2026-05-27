"""DeepSeek API prior for inverse design.

This module implements the main LLM baseline:
DeepSeek generates a large candidate pool, then the existing Ridge+TabPFN
ensemble scorer ranks the candidates and returns the best designs.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .standalone_generative import BaseStandaloneInverseRecommender, DirectResult


class DeepSeekAPIInverseRecommender(BaseStandaloneInverseRecommender):
    """DeepSeek-generated candidate pool + Ridge/TabPFN filtering.

    Expected optimizer params in the algo card:
      - api_key_env: env var name, default DEEPSEEK_API_KEY
      - api_base_url: default https://api.deepseek.com/v1/chat/completions
      - model: default deepseek-chat
      - n_samples: total valid candidates desired, default 1000
      - batch_size: candidates requested per API call, default 100
      - max_batches: safety cap, default ceil(n_samples / batch_size) * 3
      - temperature: default 0.85
      - top_p: default 0.95
      - request_timeout: seconds, default 120
      - max_retries: retries per batch, default 3
      - keep_top: number kept after scorer ranking, default n_samples
      - include_elite_examples: top training examples included in prompt, default 15
      - allow_random_fallback: if True, fill missing candidates with uniform samples
    """

    def run(self, train_data, n_suggestions: int = 10):
        df = super().run(train_data=train_data, n_suggestions=n_suggestions)
        self._dump_dataframe(self._last_result_df, suffix="ranked_candidates")
        return df

    def chosen_best(self, n_choose: int = 10, tol: float = 1e-6):
        df = super().chosen_best(n_choose=n_choose, tol=tol)
        self._dump_dataframe(df, suffix=f"top_{n_choose}")
        return df

    def _dump_dataframe(self, df, *, suffix: str) -> None:
        dump_dir = self.optimizer_params.get("candidate_dump_dir")
        if not dump_dir or df is None:
            return
        from pathlib import Path
        out_dir = Path(str(dump_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"deepseek_{suffix}.csv", index=False)
        df.to_json(out_dir / f"deepseek_{suffix}.json", orient="records", force_ascii=False, indent=2)

    def _run_direct_algorithm(self) -> DirectResult:
        n_samples = int(self.optimizer_params.get("n_samples", 1000))
        batch_size = int(self.optimizer_params.get("batch_size", 100))
        keep_top = int(self.optimizer_params.get("keep_top", n_samples))
        allow_random_fallback = bool(self.optimizer_params.get("allow_random_fallback", False))

        X = self._generate_candidate_pool(n_samples=n_samples, batch_size=batch_size)
        if len(X) < n_samples:
            if allow_random_fallback:
                missing = n_samples - len(X)
                X = np.vstack([X, self._sample_uniform(missing)]) if len(X) else self._sample_uniform(missing)
            else:
                raise RuntimeError(
                    f"DeepSeek only returned {len(X)} valid unique candidates; "
                    f"expected {n_samples}. Increase max_batches/retries or set allow_random_fallback=true."
                )

        fit, _, _ = self._predict_and_score_x(X)
        order = np.argsort(fit)[::-1][:keep_top]
        return self._finalize(X[order], generator_score=fit[order])

    def _generate_candidate_pool(self, *, n_samples: int, batch_size: int) -> np.ndarray:
        candidates: List[List[float]] = []
        seen = set()
        max_batches_default = int(np.ceil(n_samples / max(1, batch_size)) * 3)
        max_batches = int(self.optimizer_params.get("max_batches", max_batches_default))

        for batch_id in range(max_batches):
            if len(candidates) >= n_samples:
                break
            need = min(batch_size, n_samples - len(candidates))
            prompt = self._build_prompt(batch_id=batch_id, n_candidates=need)
            parsed = self._call_deepseek_and_parse(prompt=prompt, n_candidates=need)
            for row in parsed:
                cleaned = self._clean_candidate(row)
                if cleaned is None:
                    continue
                key = tuple(np.round(cleaned, decimals=10).tolist())
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(cleaned.tolist())
                if len(candidates) >= n_samples:
                    break

        if not candidates:
            return np.empty((0, len(self.feature_cols)), dtype=float)
        return np.asarray(candidates[:n_samples], dtype=float)

    def _build_prompt(self, *, batch_id: int, n_candidates: int) -> str:
        bounds = []
        for i, name in enumerate(self.feature_cols):
            bounds.append({
                "name": name,
                "min": float(self._feature_bounds[i, 0]),
                "max": float(self._feature_bounds[i, 1]),
            })

        n_elite = int(self.optimizer_params.get("include_elite_examples", 15))
        elite_X, elite_fit = self._elite_samples(elite_frac=float(self.optimizer_params.get("elite_frac", 0.30)))
        n_elite = max(0, min(n_elite, len(elite_X)))
        examples = []
        for i in range(n_elite):
            examples.append({
                "x": [float(v) for v in elite_X[i]],
                "surrogate_fitness": float(elite_fit[i]),
            })

        payload: Dict[str, Any] = {
            "task": "inverse_design_candidate_generation",
            "batch_id": batch_id,
            "features": self.feature_cols,
            "feature_bounds": bounds,
            "targets": self.target_specs,
            "elite_examples": examples,
            "instructions": [
                f"Generate exactly {n_candidates} diverse candidate design vectors.",
                "Every vector must have the same order as features.",
                "Every value must be numeric and inside its feature bound.",
                "Prefer candidates likely to satisfy all targets, but preserve diversity.",
                "Do not repeat elite examples exactly.",
                "Return valid JSON only. No markdown, no comments, no explanation.",
            ],
            "required_output_schema": {
                "candidates": [
                    {"x": ["float values in feature order"]}
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    def _call_deepseek_and_parse(self, *, prompt: str, n_candidates: int) -> List[List[float]]:
        api_key_env = str(self.optimizer_params.get("api_key_env", "DEEPSEEK_API_KEY"))
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"DeepSeek API key not found. Set environment variable {api_key_env}, e.g.\n"
                f"export {api_key_env}=sk-..."
            )

        try:
            import requests
        except Exception as exc:
            raise RuntimeError("Package 'requests' is required for DeepSeek API calls.") from exc

        url = str(self.optimizer_params.get("api_base_url", "https://api.deepseek.com/v1/chat/completions"))
        model = str(self.optimizer_params.get("model", "deepseek-chat"))
        timeout = float(self.optimizer_params.get("request_timeout", 120))
        max_retries = int(self.optimizer_params.get("max_retries", 3))
        retry_sleep = float(self.optimizer_params.get("retry_sleep", 2.0))

        body = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a numerical inverse-design optimizer. "
                        "You must output strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": float(self.optimizer_params.get("temperature", 0.85)),
            "top_p": float(self.optimizer_params.get("top_p", 0.95)),
            "max_tokens": int(self.optimizer_params.get("max_tokens", 8192)),
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = self._parse_candidates(content)
                if parsed:
                    return parsed[:n_candidates]
                last_error = ValueError("DeepSeek response contained no parseable candidates.")
            except Exception as exc:
                last_error = exc
            if attempt < max_retries - 1:
                time.sleep(retry_sleep * (attempt + 1))

        raise RuntimeError(f"DeepSeek API call failed after {max_retries} attempts: {last_error}")

    def _parse_candidates(self, content: str) -> List[List[float]]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text).strip()
            text = re.sub(r"```$", "", text).strip()

        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if not match:
                return []
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []

        raw = obj.get("candidates", obj if isinstance(obj, list) else [])
        out: List[List[float]] = []
        if not isinstance(raw, list):
            return out
        for item in raw:
            if isinstance(item, dict):
                x = item.get("x") or item.get("candidate") or item.get("features")
            else:
                x = item
            if isinstance(x, list):
                out.append(x)
        return out

    def _clean_candidate(self, row: List[Any]) -> Optional[np.ndarray]:
        if len(row) != len(self.feature_cols):
            return None
        try:
            x = np.asarray([float(v) for v in row], dtype=float)
        except Exception:
            return None
        if not np.isfinite(x).all():
            return None
        lo = self._feature_bounds[:, 0]
        hi = self._feature_bounds[:, 1]
        tol = 1e-12
        if np.any(x < lo - tol) or np.any(x > hi + tol):
            return None
        return x


class DeepSeekDirect5InverseRecommender(DeepSeekAPIInverseRecommender):
    """Pure DeepSeek direct-answer baseline.

    DeepSeek directly recommends the final top-k inverse-design vectors.
    No Ridge, TabPFN, or other surrogate scorer is used for filtering/ranking.

    The DVBench standalone interface expects predicted target columns, fitness,
    and violation values. For this pure-LLM baseline, these are bookkeeping
    placeholders only: ranking comes from the LLM output order/confidence.
    """

    def _run_direct_algorithm(self) -> DirectResult:
        n_final = int(self.optimizer_params.get("n_final", 5))
        batch_size = int(self.optimizer_params.get("batch_size", n_final))

        # Keep asking DeepSeek until we have n_final valid unique recommendations.
        # In the YAML, max_batches <= 0 means unlimited refill. If max_batches > 0,
        # it is treated only as an optional safety cap.
        max_batches_raw = self.optimizer_params.get("max_batches", 0)
        max_batches = int(max_batches_raw) if max_batches_raw is not None else 0
        unlimited_refill = max_batches <= 0

        candidates: List[List[float]] = []
        seen = set()
        batch_id = 0
        while len(candidates) < n_final:
            if (not unlimited_refill) and batch_id >= max_batches:
                break

            remaining = n_final - len(candidates)
            need = max(batch_size, remaining)
            prompt = self._build_direct_prompt(
                batch_id=batch_id,
                n_candidates=need,
                n_final=n_final,
                existing_candidates=candidates,
            )
            parsed = self._call_deepseek_and_parse(prompt=prompt, n_candidates=need)

            before = len(candidates)
            for row in parsed:
                cleaned = self._clean_candidate(row)
                if cleaned is None:
                    continue
                key = tuple(np.round(cleaned, decimals=10).tolist())
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(cleaned.tolist())
                if len(candidates) >= n_final:
                    break

            added = len(candidates) - before
            print(
                f"[DeepSeekDirect5] batch={batch_id + 1} "
                f"parsed={len(parsed)} added_valid_unique={added} "
                f"total={len(candidates)}/{n_final}",
                flush=True,
            )
            batch_id += 1

        if len(candidates) < n_final:
            raise RuntimeError(
                f"DeepSeek direct mode returned {len(candidates)} valid unique recommendations; "
                f"expected {n_final}. Set max_batches: 0 for unlimited refill, "
                f"or increase batch_size/max_batches."
            )

        X = np.asarray(candidates[:n_final], dtype=float)
        # Preserve the LLM's own order as the final ranking. Higher is better.
        fitness = np.linspace(float(n_final), 1.0, num=n_final, dtype=float)
        total_violation = np.zeros(n_final, dtype=float)
        pred = self._make_placeholder_predictions(n_final)
        generator_score = fitness.copy()
        return DirectResult(X, fitness, total_violation, pred, generator_score)

    def _build_direct_prompt(
        self,
        *,
        batch_id: int,
        n_candidates: int,
        n_final: int,
        existing_candidates: Optional[List[List[float]]] = None,
    ) -> str:
        bounds = []
        for i, name in enumerate(self.feature_cols):
            bounds.append({
                "name": name,
                "min": float(self._feature_bounds[i, 0]),
                "max": float(self._feature_bounds[i, 1]),
            })

        n_elite = int(self.optimizer_params.get("include_elite_examples", 20))
        elite_X, elite_fit = self._elite_samples(elite_frac=float(self.optimizer_params.get("elite_frac", 0.30)))
        n_elite = max(0, min(n_elite, len(elite_X)))
        examples = []
        for i in range(n_elite):
            examples.append({
                "x": [float(v) for v in elite_X[i]],
                "observed_fitness": float(elite_fit[i]),
            })

        payload: Dict[str, Any] = {
            "task": "direct_inverse_design_recommendation",
            "batch_id": batch_id,
            "goal": f"Directly recommend the final best {n_final} design vectors. Do not create a large candidate pool.",
            "features": self.feature_cols,
            "feature_bounds": bounds,
            "targets": self.target_specs,
            "high_quality_historical_examples": examples,
            "already_accepted_recommendations": existing_candidates or [],
            "instructions": [
                f"Return exactly {n_candidates} final recommendations, ranked from best to worst.",
                "Every vector must follow the exact feature order.",
                "Every value must be numeric and strictly inside or equal to its feature bound.",
                "Use the high-quality historical examples to infer promising regions.",
                "Do not repeat any vector in already_accepted_recommendations.",
                "Keep the recommendations diverse enough to avoid five nearly identical points.",
                "Do not call or assume any external scorer; you are the optimizer.",
                "Return valid JSON only. No markdown, no comments, no explanation.",
            ],
            "required_output_schema": {
                "candidates": [
                    {
                        "x": ["float values in feature order"],
                        "confidence": "optional float in [0, 1]"
                    }
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    def _make_placeholder_predictions(self, n: int) -> np.ndarray:
        values = []
        for spec in self.target_specs:
            ttype = spec.get("type")
            if ttype == "between":
                values.append((float(spec["min"]) + float(spec["max"])) / 2.0)
            elif ttype in ("less", "greater"):
                values.append(float(spec["value"]))
            elif ttype == "category":
                vals = spec.get("values", [spec.get("value", 0.0)])
                values.append(float(vals[0]))
            else:
                values.append(0.0)
        return np.tile(np.asarray(values, dtype=float), (n, 1))
