"""Predict execution times from local profiling measurements.

The operation breakdown and batch feature calculations are adapted from
Vidur, Copyright (c) Microsoft Corporation, under the MIT license. See
reference/vidur/LICENSE for the original notice.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .models import Batch, RequestPhase, V1Batch


@dataclass(frozen=True)
class V1RequestWork:
    request_id: int
    operation: str
    scheduled_tokens: int
    prior_context: int
    output_before: int


@dataclass(frozen=True)
class V1TimingFeatures:
    requests: tuple[V1RequestWork, ...]
    total_scheduled_tokens: int
    operator_inputs: dict[str, dict[str, int]]


class RandomForestPredictor:
    """Estimate batch duration for Llama 2 7B on one A100, in seconds."""

    COMPUTE_OPERATIONS = (
        "attn_pre_proj", "attn_post_proj", "mlp_up_proj", "mlp_down_proj",
        "mlp_act", "input_layernorm", "post_attention_layernorm", "attn_rope", "add",
    )
    NUM_LAYERS = 32
    CACHE_GRANULARITY = 64

    def __init__(self, profiling_dir: Path) -> None:
        self.models = {}
        for name, rows in self.training_rows(profiling_dir).items():
            model = RandomForestRegressor(
                n_estimators=64, max_depth=16, n_jobs=1, random_state=42
            )
            model.fit(rows.iloc[:, :-1], rows.iloc[:, -1])
            self.models[name] = model

    @classmethod
    def training_rows(cls, profiling_dir: Path) -> dict[str, pd.DataFrame]:
        """Return the actual per-operator fit tables, with the target last."""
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

        rows = {}
        for name in cls.COMPUTE_OPERATIONS:
            rows[name] = cls._usable_rows(
                compute, ["num_tokens"], f"time_stats.{name}.median"
            )

        attention["prefill_chunk_size_squared"] = attention["prefill_chunk_size"] ** 2
        prefill = attention.loc[attention["prefill_chunk_size"] > 0]
        decode = attention.loc[attention["prefill_chunk_size"] == 0]
        rows["attn_prefill"] = cls._usable_rows(
            prefill, ["kv_cache_size", "prefill_chunk_size_squared"],
            "time_stats.attn_prefill.median",
        )
        rows["attn_decode"] = cls._usable_rows(
            decode, ["batch_size", "kv_cache_size"], "time_stats.attn_decode.median"
        )

        # Older Vidur profiling files omit this measurement entirely.
        kv_column = "time_stats.attn_kv_cache_save.median"
        if kv_column in attention:
            attention[kv_column] = attention[kv_column].fillna(0.0)
            attention["num_tokens"] = attention[["prefill_chunk_size", "batch_size"]].max(axis=1)
            rows["attn_kv_cache_save"] = cls._usable_rows(attention, ["num_tokens"], kv_column)
        return rows

    @staticmethod
    def _usable_rows(data: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
        columns = features + [target]
        missing = [column for column in columns if column not in data]
        if missing:
            raise ValueError(f"Profiling data is missing required columns: {missing}")
        usable = data[columns].dropna()
        if usable.empty:
            raise ValueError(f"No usable profiling data for {target}")
        return usable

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

        prefill = []
        decode_contexts = []
        for request, tokens in zip(batch.requests, batch.num_tokens):
            if request.phase in (RequestPhase.WAITING, RequestPhase.PREFILL):
                prefill.append((tokens, request.prefill_processed))
            elif request.phase == RequestPhase.DECODE:
                # Vidur counts the first generated token at prefill completion.
                decode_contexts.append(request.prefill_processed + request.decode_generated)
            else:
                raise ValueError("A completed request cannot be scheduled")

        return self.estimate_from_inputs(self._operator_inputs(
            sum(batch.num_tokens), prefill, decode_contexts, self.models,
        ))

    @classmethod
    def v1_features(cls, batch: V1Batch, operators=()) -> V1TimingFeatures:
        """Use the dispatch snapshot before scheduled work advances each request."""
        if not batch.requests or not (
            len(batch.requests) == len(batch.num_tokens) == len(batch.computed_before)
            == len(batch.output_before)
        ):
            raise ValueError("V1 batch must contain matching dispatch counts")
        work, prefill, decode_contexts = [], [], []
        for request, tokens, context, outputs in zip(
            batch.requests, batch.num_tokens, batch.computed_before, batch.output_before,
            strict=True,
        ):
            known_tokens = request.prompt_tokens + outputs
            if tokens <= 0 or context < 0 or outputs < 0 or context + tokens > known_tokens:
                raise ValueError(f"Invalid V1 dispatch counts for request {request.request_id}")
            decode = outputs > 0 and tokens == 1 and context == known_tokens - 1
            work.append(V1RequestWork(request.request_id, "decode" if decode else "prefill",
                                      tokens, context, outputs))
            if decode:
                # Raw context excludes the query. Vidur's decode input includes it.
                decode_contexts.append(context + 1)
            else:
                prefill.append((tokens, context))
        total_tokens = sum(batch.num_tokens)
        inputs = cls._operator_inputs(total_tokens, prefill, decode_contexts, operators)
        return V1TimingFeatures(tuple(work), total_tokens, inputs)

    def estimate_v1_seconds(self, batch: V1Batch) -> float:
        """Estimate V1 batch time using the uncorrected operator model."""
        return self.estimate_from_inputs(self.v1_features(batch, self.models).operator_inputs)

    @classmethod
    def _operator_inputs(cls, total_tokens, prefill, decode_contexts, operators):
        rounded_tokens = cls._round_up(total_tokens, 8)
        inputs = {name: {"num_tokens": rounded_tokens} for name in cls.COMPUTE_OPERATIONS}
        if "attn_kv_cache_save" in operators:
            inputs["attn_kv_cache_save"] = {"num_tokens": total_tokens}
        if prefill:
            aggregate_size = round(math.sqrt(sum(size * size for size, _ in prefill)))
            inputs["attn_prefill"] = dict(
                kv_cache_size=sum(cls._round_up(context, cls.CACHE_GRANULARITY)
                                  for _, context in prefill),
                prefill_chunk_size_squared=aggregate_size**2,
            )
        if decode_contexts:
            average_context = int(sum(decode_contexts) / len(decode_contexts))
            inputs["attn_decode"] = dict(
                batch_size=len(decode_contexts),
                kv_cache_size=cls._round_up(average_context, cls.CACHE_GRANULARITY),
            )
        return inputs

    def estimate_from_inputs(self, operator_inputs: dict[str, dict[str, int]]) -> float:
        layer_ms = sum(self._predict(name, operator_inputs[name]) for name in self.COMPUTE_OPERATIONS)
        for name in ("attn_kv_cache_save", "attn_prefill", "attn_decode"):
            if name in operator_inputs:
                layer_ms += self._predict(name, operator_inputs[name])
        duration = layer_ms * self.NUM_LAYERS / 1000.0
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Predictor returned invalid batch duration: {duration}")
        return duration
