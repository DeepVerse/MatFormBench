"""OpenAI-compatible LLM direct-answer baselines for inverse design.

This module implements pure LLM direct recommendation:
  LLM -> 5 final inverse-design candidates
No Ridge/TabPFN/surrogate scorer is used to filter or rank candidates.

Supported cards/classes included here:
  - DeepSeekDirect5InverseRecommender
  - KimiDirect5InverseRecommender
  - GLMDirect5InverseRecommender

The implementation is intentionally provider-agnostic and uses the common
chat/completions HTTP API shape. Each provider is configured only by env var,
endpoint URL, and model name in the YAML card.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .standalone_generative import BaseStandaloneInverseRecommender, DirectResult


class OpenAICompatibleDirect5InverseRecommender(BaseStandaloneInverseRecommender):
    """Pure LLM direct-answer recommender using chat/completions HTTP APIs.

    Expected optimizer params:
      api_key_env: environment variable containing API key
      api_base_url: full chat/completions endpoint URL
      model: provider model name
      provider_name: readable provider name for logs/files
      n_final: final number of recommendations, default 5
      batch_size: candidates requested on first call, default n_final
      max_batches: 0 means refill forever until n_final is reached;
                   positive value is an optional safety cap
      include_elite_examples: number of good historical examples in prompt
      elite_frac: fraction of source points treated as elite before truncation
      temperature, top_p, max_tokens, request_timeout, max_retries, retry_sleep
      use_response_format: whether to send response_format={"type":"json_object"}
      extra_body: optional dict merged into the request body
      candidate_dump_dir: directory for csv/json dumps
    """

    default_provider_name = "llm"
    default_api_key_env = "LLM_API_KEY"
    default_api_base_url = ""
    default_model = ""
    default_use_response_format = True

    def run(self, train_data, n_suggestions: int = 5):
        df = super().run(train_data=train_data, n_suggestions=n_suggestions)
        self._dump_dataframe(self._last_result_df, suffix="ranked_candidates")
        return df

    def chosen_best(self, n_choose: int = 5, tol: float = 1e-6):
        df = super().chosen_best(n_choose=n_choose, tol=tol)
        self._dump_dataframe(df, suffix=f"top_{n_choose}")
        return df

    def _provider_name(self) -> str:
        return str(self.optimizer_params.get("provider_name", self.default_provider_name)).strip() or self.default_provider_name

    def _dump_dataframe(self, df, *, suffix: str) -> None:
        dump_dir = self.optimizer_params.get("candidate_dump_dir")
        if not dump_dir or df is None:
            return
        from pathlib import Path

        provider = self._provider_name().lower().replace(" ", "_")
        out_dir = Path(str(dump_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"{provider}_{suffix}.csv", index=False)
        df.to_json(out_dir / f"{provider}_{suffix}.json", orient="records", force_ascii=False, indent=2)

    def _run_direct_algorithm(self) -> DirectResult:
        n_final = int(self.optimizer_params.get("n_final", 5))
        batch_size = int(self.optimizer_params.get("batch_size", n_final))
        batch_size = max(1, batch_size)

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
            # User requested: first ask exactly 5. If fewer than 5 survive
            # validation, ask only for the missing count on later refill calls.
            request_n = batch_size if batch_id == 0 else remaining

            prompt = self._build_direct_prompt(
                batch_id=batch_id,
                n_candidates=request_n,
                n_final=n_final,
                existing_candidates=candidates,
            )
            parsed = self._call_llm_and_parse(prompt=prompt, n_candidates=request_n)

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
                f"[{self._provider_name()}Direct5] batch={batch_id + 1} "
                f"requested={request_n} parsed={len(parsed)} "
                f"added_valid_unique={added} total={len(candidates)}/{n_final}",
                flush=True,
            )
            batch_id += 1

        if len(candidates) < n_final:
            raise RuntimeError(
                f"{self._provider_name()} direct mode returned {len(candidates)} valid unique recommendations; "
                f"expected {n_final}. Set max_batches: 0 for unlimited refill, "
                f"or increase batch_size/max_batches."
            )

        X = np.asarray(candidates[:n_final], dtype=float)
        # Preserve the LLM's own order as ranking. Higher fitness is better.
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
            bounds.append(
                {
                    "name": name,
                    "min": float(self._feature_bounds[i, 0]),
                    "max": float(self._feature_bounds[i, 1]),
                }
            )

        n_elite = int(self.optimizer_params.get("include_elite_examples", 20))
        elite_X, elite_fit = self._elite_samples(elite_frac=float(self.optimizer_params.get("elite_frac", 0.30)))
        n_elite = max(0, min(n_elite, len(elite_X)))
        examples = []
        for i in range(n_elite):
            examples.append(
                {
                    "x": [float(v) for v in elite_X[i]],
                    "observed_fitness": float(elite_fit[i]),
                }
            )

        existing_candidates = existing_candidates or []
        if batch_id == 0:
            goal = f"Directly recommend the final best {n_final} design vectors."
        else:
            goal = (
                f"We already accepted {len(existing_candidates)} valid recommendations. "
                f"Generate {n_candidates} additional valid, non-duplicate recommendations to complete {n_final}."
            )

        payload: Dict[str, Any] = {
            "task": "direct_inverse_design_recommendation",
            "batch_id": batch_id,
            "goal": goal,
            "features": self.feature_cols,
            "feature_bounds": bounds,
            "targets": self.target_specs,
            "high_quality_historical_examples": examples,
            "already_accepted_recommendations": existing_candidates,
            "instructions": [
                f"Return exactly {n_candidates} candidate design vectors, ranked from best to worst.",
                "Do not create a large candidate pool; these are final recommendations.",
                "Every vector must follow the exact feature order in the features list.",
                "Every value must be numeric and inside or equal to its feature bound.",
                "Use the high-quality historical examples to infer promising regions.",
                "Do not repeat any vector in already_accepted_recommendations.",
                "Keep candidates reasonably diverse; avoid near-identical duplicates.",
                "Do not call or assume any external scorer; you are the optimizer.",
                "Return valid JSON only. No markdown, no comments, no explanation.",
            ],
            "required_output_schema": {
                "candidates": [
                    {
                        "x": ["float values in feature order"],
                        "confidence": "optional float in [0, 1]",
                    }
                ]
            },
        }
        return json.dumps(payload, ensure_ascii=False)

    def _call_llm_and_parse(self, *, prompt: str, n_candidates: int) -> List[List[float]]:
        api_key_env = str(self.optimizer_params.get("api_key_env", self.default_api_key_env))
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{self._provider_name()} API key not found. Set environment variable {api_key_env}, e.g.\n"
                f"export {api_key_env}=sk-..."
            )

        try:
            import requests
        except Exception as exc:
            raise RuntimeError("Package 'requests' is required for LLM API calls.") from exc

        url = str(self.optimizer_params.get("api_base_url", self.default_api_base_url)).strip()
        if not url:
            raise RuntimeError(f"api_base_url is empty for provider {self._provider_name()}.")

        model = str(self.optimizer_params.get("model", self.default_model)).strip()
        if not model:
            raise RuntimeError(f"model is empty for provider {self._provider_name()}.")

        timeout = float(self.optimizer_params.get("request_timeout", 120))
        max_retries = int(self.optimizer_params.get("max_retries", 2))
        retry_sleep = float(self.optimizer_params.get("retry_sleep", 2.0))

        body: Dict[str, Any] = {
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
            "temperature": float(self.optimizer_params.get("temperature", 0.60)),
            "top_p": float(self.optimizer_params.get("top_p", 0.90)),
            "max_tokens": int(self.optimizer_params.get("max_tokens", 4096)),
        }

        use_response_format = bool(self.optimizer_params.get("use_response_format", self.default_use_response_format))
        if use_response_format:
            body["response_format"] = {"type": "json_object"}

        extra_body = self.optimizer_params.get("extra_body")
        if isinstance(extra_body, dict):
            body.update(extra_body)

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=timeout)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:1000]}")
                data = resp.json()
                content = data["choices"][0]["message"].get("content", "")
                parsed = self._parse_candidates(content)
                if parsed:
                    return parsed[:n_candidates]
                last_error = ValueError(f"Response contained no parseable candidates. Raw: {content[:1000]}")
            except Exception as exc:
                last_error = exc
            if attempt < max_retries - 1:
                time.sleep(retry_sleep * (attempt + 1))

        raise RuntimeError(f"{self._provider_name()} API call failed after {max_retries} attempts: {last_error}")

    def _parse_candidates(self, content: str) -> List[List[float]]:
        text = (content or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?", "", text).strip()
            text = re.sub(r"```$", "", text).strip()

        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            # Fallback: find first JSON object or array in the response.
            match = re.search(r"\{.*\}", text, flags=re.S) or re.search(r"\[.*\]", text, flags=re.S)
            if not match:
                return []
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []

        if isinstance(obj, dict):
            raw = obj.get("candidates", [])
        elif isinstance(obj, list):
            raw = obj
        else:
            raw = []

        out: List[List[float]] = []
        if not isinstance(raw, list):
            return out
        for item in raw:
            if isinstance(item, dict):
                x = item.get("x") or item.get("candidate") or item.get("features") or item.get("design")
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


class DeepSeekDirect5InverseRecommender(OpenAICompatibleDirect5InverseRecommender):
    default_provider_name = "DeepSeek"
    default_api_key_env = "DEEPSEEK_API_KEY"
    default_api_base_url = "https://api.deepseek.com/v1/chat/completions"
    default_model = "deepseek-reasoner"
    default_use_response_format = True


class KimiDirect5InverseRecommender(OpenAICompatibleDirect5InverseRecommender):
    default_provider_name = "Kimi"
    default_api_key_env = "MOONSHOT_API_KEY"
    default_api_base_url = "https://api.moonshot.cn/v1/chat/completions"
    default_model = "kimi-k2.5"
    default_use_response_format = True


class GLMDirect5InverseRecommender(OpenAICompatibleDirect5InverseRecommender):
    default_provider_name = "GLM"
    default_api_key_env = "ZAI_API_KEY"
    default_api_base_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    default_model = "glm-5.1"
    # GLM API can often parse JSON from prompt alone. Keep response_format optional.
    default_use_response_format = False
