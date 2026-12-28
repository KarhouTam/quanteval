"""JSON Schema export utilities for agent-driven DSL authoring and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quanteval.dsl.spec import IndicatorSpec, StrategySpec
from quanteval.types import ExecutionConfig, OptionOverlayConfig


def export_json_schemas(output_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Return JSON Schemas for QuantEval's core spec models and optionally write them to disk."""
    schemas: dict[str, dict[str, Any]] = {
        'indicator_spec': IndicatorSpec.model_json_schema(),
        'strategy_spec': StrategySpec.model_json_schema(),
        'execution_config': ExecutionConfig.model_json_schema(),
        'option_overlay_config': OptionOverlayConfig.model_json_schema(),
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, schema in schemas.items():
            (out / f'{name}.schema.json').write_text(
                json.dumps(schema, indent=2, sort_keys=True) + '\n', encoding='utf-8'
            )
    return schemas
