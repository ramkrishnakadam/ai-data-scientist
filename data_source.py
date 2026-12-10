"""DataSource interface; local files now, Delta/Unity Catalog later."""
from __future__ import annotations
from pathlib import Path
import pandas as pd


class DataSource:
    def load(self) -> pd.DataFrame:
        raise NotImplementedError


class LocalFileSource(DataSource):
    def __init__(self, path: str):
        self.path = Path(path)
    def load(self) -> pd.DataFrame:
        if self.path.suffix.lower() in (".parquet", ".pq"):
            return pd.read_parquet(self.path)
        return pd.read_csv(self.path)


# class DeltaTableSource(DataSource): spark.read.table("catalog.schema.table").toPandas()
