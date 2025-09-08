#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import argparse

# =========================
# 可编辑的默认路径（顶部变量）
# =========================
BASE_DIR = Path("/home/ubuntu/trade2rich/models/autogluon_btc_pipeline_v9_wql_low_log_ret/models/DeepAR_ab_1024")
OUT_PATH  = Path("/home/ubuntu/trade2rich/models/autogluon_btc_pipeline_v9_wql_low_log_ret/deepar_w3_hparams.json")

def extract_hparams(predictor: Dict[str, Any]) -> Dict[str, Optional[float]]:
    kw = predictor.get("kwargs", {}) if isinstance(predictor, dict) else {}
    batch_size = kw.get("batch_size")
    pnet = (kw.get("prediction_net") or {})
    pnet_kw = pnet.get("kwargs", {}) if isinstance(pnet, dict) else {}
    lr = pnet_kw.get("lr")
    model_kwargs = pnet_kw.get("model_kwargs", {}) if isinstance(pnet_kw.get("model_kwargs"), dict) else pnet_kw.get("model_kwargs", {})
    hidden_size = model_kwargs.get("hidden_size")
    num_layers = model_kwargs.get("num_layers")
    dropout_rate = model_kwargs.get("dropout_rate")
    return {
        "batch_size": batch_size,
        "lr": lr,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout_rate": dropout_rate,
    }

def derive_model_name(predictor_json_path: Path) -> str:
    parts = predictor_json_path.parts
    try:
        idx = parts.index("W3_FULL")
        if idx >= 2:
            return f"{parts[idx-2]}/{parts[idx-1]}"
        elif idx >= 1:
            return parts[idx-1]
    except ValueError:
        pass
    return predictor_json_path.parent.parent.name

def scan_predictors(base_dir: Path) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for p in base_dir.rglob("W3_FULL/gluon_ts/predictor.json"):
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            hps = extract_hparams(data)
            results.append({
                "model": derive_model_name(p),
                "predictor_json": str(p),
                **hps,
            })
        except Exception as e:
            results.append({
                "model": derive_model_name(p),
                "predictor_json": str(p),
                "error": f"{type(e).__name__}: {e}",
            })
    seen, uniq = set(), []
    for it in results:
        key = it.get("predictor_json")
        if key in seen:
            continue
        seen.add(key)
        uniq.append(it)
    uniq.sort(key=lambda x: x.get("model", ""))
    return uniq

def main():
    parser = argparse.ArgumentParser(
        description="Collect DeepAR W3_FULL predictor hyperparameters."
    )
    # 若未提供命令行参数，则使用顶部的 BASE_DIR / OUT_PATH
    parser.add_argument("--base", type=Path, default=BASE_DIR, help="根目录（默认来自顶部常量 BASE_DIR）")
    parser.add_argument("--out",  type=Path, default=OUT_PATH,  help="输出 JSON（默认来自顶部常量 OUT_PATH）")
    args = parser.parse_args()

    base_dir: Path = args.base
    out_path: Path = args.out
    if not base_dir.exists():
        raise SystemExit(f"[ERROR] Base dir not found: {base_dir}")

    items = scan_predictors(base_dir)
    payload = {"base_dir": str(base_dir), "count": len(items), "models": items}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote {len(items)} records to: {out_path}")

if __name__ == "__main__":
    main()
