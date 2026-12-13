"""Đọc trực tiếp từ PostgreSQL bằng pandas.read_sql (câu truy vấn trong configs/data.yaml)."""
from __future__ import annotations

import os

import pandas as pd

from .. import schema as S


def load_postgres(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sqlalchemy import create_engine  # phụ thuộc tùy chọn

    pcfg = cfg["data"]["postgres"]
    url = os.environ[pcfg["url_env"]]
    eng = create_engine(url)
    params = {"rule_version": cfg["data"]["rule_version"]}
    tel = pd.read_sql(pcfg["telemetry_query"], eng, params=params)
    irr = pd.read_sql(pcfg["irrigations_query"], eng)
    tel[S.TIMESTAMP] = pd.to_datetime(tel[S.TIMESTAMP], utc=True)
    irr[S.TIMESTAMP] = pd.to_datetime(irr[S.TIMESTAMP], utc=True)
    return tel, irr
