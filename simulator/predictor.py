"""Predict execution times from local profiling measurements.

The operation breakdown and batch feature calculations are adapted from
Vidur, Copyright (c) Microsoft Corporation, under the MIT license. See
reference/vidur/LICENSE for the original notice.
"""

import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .models import Batch, RequestPhase


class RandomForestPredictor:
    """Estimate batch duration for Llama 2 7B on one A100, in seconds."""

    COMPUTE_OPERATIONS = (
        "attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj",
        "mlp_act", "input_layernorm", "post_attention_layernorm", "attn_rope", "add",
    )
    NUM_LAYERS = 32
    CACHE_GRANULARITY = 64

    def __init__(self, profiling_dir: Path) -> None:
        profiling_dir = Path(profiling_dir)
        try:
            compute = pd.read_csv(profiling_dir / "mlp.csv").drop_duplicates()
            attention = pd.read_csv(profiling_dir / "attention.csv").drop_duplicates()
        except (OSError, pd.errors.ParserError) as exc:
            raise ValueError(f"Could not load profiling data from {profiling_dir}: {exc}") from exc

        try:
            compute = compute.loc[
                (compute["n_head"] == 32)
                & (compute["n_kv_head"] == 32)
                & (compute["n_embd"] == 4096)
                & (compute["n_expanded_embd"] == 11008)
                & (compute["vocab_size"] == 32768)
                & (compute["use_gated_mlp"] == True)  # noqa: E712
                & (compute["num_tensor_parallel_workers"] == 1)
            ].copy()
            attention = attention.loc[
                (attention["n_q_head"] == 32)
                & (attention["n_kv_head"] == 32)
                & (attention["n_embd"] == 4096)
                & (attention["block_size"] == 16)
                & (attention["num_tensor_parallel_workers"] == 1)
            ].copy()
        except KeyError as exc:
            raise ValueError(f"Profiling data is missing a required column: {exc}") from exc
        if compute.empty or attention.empty:
            raise ValueError("No profiling data matches Llama 2 7B, TP=1, block size 16")

        # Vidur treats missing normalization/add measurements as zero.
        for name in ("input_layernorm", "post_attention_layernorm", "add"):
            column = f"time_stats.{name}.median"
            if column not in compute:
                compute[column] = 0.0
            else:
                compute[column] = compute[column].fillna(0.0)

        self.models = {}
        for name in self.COMPUTE_OPERATIONS:
            self.models[name] = self._train(
                compute, ["num_tokens"], f"time_stats.{name}.median"
            )

        attention["prefill_chunk_size_squared"] = attention["prefill_chunk_size"] ** 2
        prefill = attention.loc[attention["prefill_chunk_size"] > 0]
        decode = attention.loc[attention["prefill_chunk_size"] == 0]
        self.models["attn_prefill"] = self._train(
            prefill, ["kv_cache_size", "prefill_chunk_size_squared"],
            "time_stats.attn_prefill.median",
        )
        self.models["attn_decode"] = self._train(
            decode, ["batch_size", "kv_cache_size"], "time_stats.attn_decode.median"
        )

        # Older Vidur profiling files omit this measurement entirely.
        kv_column = "time_stats.attn_kv_cache_save.median"
        if kv_column in attention:
            attention[kv_column] = attention[kv_column].fillna(0.0)
            attention["num_tokens"] = attention[["prefill_chunk_size", "batch_size"]].max(axis=1)
            self.models["attn_kv_cache_save"] = self._train(attention, ["num_tokens"], kv_column)

    @staticmethod
    def _train(data: pd.DataFrame, features: list[str], target: str):
        columns = features + [target]
        missing = [column for column in columns if column not in data]
        if missing:
            raise ValueError(f"Profiling data is missing required columns: {missing}")
        usable = data.dropna(subset=columns)
        if usable.empty:
            raise ValueError(f"No usable profiling data for {target}")
        model = RandomForestRegressor(
            n_estimators=64, max_depth=16, n_jobs=1, random_state=42
        )
        model.fit(usable[features], usable[target])
        return model

    @staticmethod
    def _round_up(value: int, multiple: int) -> int:
        return ((value + multiple - 1) // multiple) * multiple

    def _predict(self, name: str, features: dict[str, int]) -> float:
        return float(self.models[name].predict(pd.DataFrame([features]))[0])

    def estimate_seconds(self, batch: Batch) -> float:
        """Estimate one batch using request state before that batch runs."""
        if not batch.requests or len(batch.requests) != len(batch.num_tokens):
            raise ValueError("A batch must contain matching requests and token counts")
        if any(tokens <= 0 for tokens in batch.num_tokens):
            raise ValueError("Each scheduled token count must be positive")

        total_tokens = sum(batch.num_tokens)
        rounded_tokens = self._round_up(total_tokens, 8)
        layer_ms = sum(
            self._predict(name, {"num_tokens": rounded_tokens})
            for name in self.COMPUTE_OPERATIONS
        )
        if "attn_kv_cache_save" in self.models:
            layer_ms += self._predict("attn_kv_cache_save", {"num_tokens": total_tokens})

        prefill_sizes = []
        prefill_contexts = []
        decode_contexts = []
        for request, tokens in zip(batch.requests, batch.num_tokens):
            if request.phase in (RequestPhase.WAITING, RequestPhase.PREFILL):
                prefill_sizes.append(tokens)
                prefill_contexts.append(
                    self._round_up(request.prefill_processed, self.CACHE_GRANULARITY)
                )
            elif request.phase == RequestPhase.DECODE:
                # Vidur counts the first generated token at prefill completion.
                decode_contexts.append(request.prefill_processed + request.decode_generated)
            else:
                raise ValueError("A completed request cannot be scheduled")

        if prefill_sizes:
            aggregate_size = round(math.sqrt(sum(size * size for size in prefill_sizes)))
            layer_ms += self._predict(
                "attn_prefill",
                {"kv_cache_size": sum(prefill_contexts),
                 "prefill_chunk_size_squared": aggregate_size**2},
            )
        if decode_contexts:
            average_context = int(sum(decode_contexts) / len(decode_contexts))
            layer_ms += self._predict(
                "attn_decode",
                {"batch_size": len(decode_contexts),
                 "kv_cache_size": self._round_up(average_context, self.CACHE_GRANULARITY)},
            )

        duration = layer_ms * self.NUM_LAYERS / 1000.0
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Predictor returned invalid batch duration: {duration}")
        return duration
