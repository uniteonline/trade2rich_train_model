from __future__ import annotations

from pathlib import Path
from typing import Any, Generator, Optional

import pandas as pd
import datasets
from datasets import Features, Sequence, Value

from uni2ts.data.dataset import TimeSeriesDataset
from uni2ts.data.indexer import HuggingFaceDatasetIndexer
from uni2ts.transform import Transformation  # 基础或推理 transform
from uni2ts.common.typing import GenFunc


# ----------------------------------------------------------------------
# 1) 把 CSV → HuggingFace Dataset（单条多变量——wide_multivariate）
# ----------------------------------------------------------------------
def _from_wide_dataframe_multivariate(
    df: pd.DataFrame, freq: str = "T"
) -> tuple[GenFunc, Features]:
    """返回 (生成器函数, features) 二元组。"""
    def example_gen() -> Generator[dict[str, Any], None, None]:
        yield {
            "item_id": "item_0",
            "start": df.index[0],
            "freq": freq,
            "target": df.to_numpy().T,  # shape=(n_vars, n_timesteps)
        }

    features = Features(
        {
            "item_id": Value("string"),
            "start": Value("timestamp[s]"),
            "freq": Value("string"),
            "target": Sequence(
                Sequence(Value("float32")), length=len(df.columns)
            ),
        }
    )
    return example_gen, features


def csv_to_hf_dataset(
    file_path: str | Path,
    freq: str = "T",
    offset: Optional[int] = None,
    date_offset: Optional[pd.Timestamp] = None,
) -> datasets.Dataset:
    """读取 CSV → 内存中的 Hugging Face Dataset。"""
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)

    # 可选裁剪
    if offset is not None:
        df = df.iloc[:offset]
    elif date_offset is not None:
        df = df[df.index <= date_offset]

    gen, feats = _from_wide_dataframe_multivariate(df, freq=freq)
    return datasets.Dataset.from_generator(gen, features=feats)


# ----------------------------------------------------------------------
# 2) 面向“单次推理 / 简易验证”的包装器
# ----------------------------------------------------------------------
def build_inference_timeseries_dataset(
    hf_ds: datasets.Dataset,
    transform: Transformation,
) -> TimeSeriesDataset:
    """
    把 HuggingFace Dataset → TimeSeriesDataset
    （不做 window 切分，供 predict()/validate() 直接使用）
    """
    indexer = HuggingFaceDatasetIndexer(hf_ds)
    return TimeSeriesDataset(
        indexer=indexer,
        transform=transform,
        sample_time_series=None,   # 不重采样
        dataset_weight=1.0,
    )


# ----------------------------------------------------------------------
# 3) 端到端便捷函数
# ----------------------------------------------------------------------
def load_csv_as_inference_dataset(
    file_path: str | Path,
    transform: Transformation,
    freq: str = "T",
    offset: Optional[int] = None,
    date_offset: Optional[pd.Timestamp] = None,
) -> TimeSeriesDataset:
    """
    一行搞定：CSV → HF Dataset → TimeSeriesDataset（推理）
    """
    hf_ds = csv_to_hf_dataset(
        file_path=file_path,
        freq=freq,
        offset=offset,
        date_offset=date_offset,
    )
    return build_inference_timeseries_dataset(hf_ds, transform)
