"""Análisis exploratorio de los precios."""
import numpy as np
import pandas as pd


def resumen(df_crudo: pd.DataFrame, precios_crudos: pd.DataFrame) -> dict:
    r = precios_crudos.pct_change(fill_method=None).stack()
    sesiones = precios_crudos.notna().sum()
    return {
        "filas": int(len(df_crudo)),
        "tickers": int(df_crudo["Name"].nunique()),
        "sesiones": int(df_crudo["date"].nunique()),
        "fecha_inicio": str(df_crudo["date"].min().date()),
        "fecha_fin": str(df_crudo["date"].max().date()),
        "faltantes_pct": float(precios_crudos.isna().mean().mean() * 100),
        "tickers_incompletos": int((sesiones < len(precios_crudos)).sum()),
        "rend_media_pct": float(r.mean() * 100),
        "rend_desv_pct": float(r.std() * 100),
        "rend_p1_pct": float(r.quantile(0.01) * 100),
        "rend_p99_pct": float(r.quantile(0.99) * 100),
        "dias_mas_10pct": int((r.abs() > 0.10).sum()),
    }


def composicion_grupos(grupos: pd.Series) -> pd.DataFrame:
    return grupos.value_counts().sort_index().rename_axis("grupo").reset_index(name="acciones")
