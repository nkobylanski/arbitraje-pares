"""Selección de pares: k-means sobre rendimientos, correlación dentro de cada
grupo, regresión entre precios normalizados, cointegración y vida media."""
import itertools

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from statsmodels.tsa.stattools import coint

from . import config as C


def rendimientos_estandarizados(precios: pd.DataFrame) -> pd.DataFrame:
    """Rendimientos diarios de cada ticker estandarizados (media 0, desv. 1).
    Los días sin dato quedan a 0, que es la media tras estandarizar."""
    r = precios.pct_change(fill_method=None).iloc[1:]
    z = (r - r.mean()) / r.std()
    return z.fillna(0.0)


def agrupar(precios_formacion: pd.DataFrame, k: int, semilla=C.SEMILLA) -> pd.Series:
    """k-means con cada acción como un punto de R^T (T = sesiones). Con series
    estandarizadas ||x_i - x_j||^2 = 2T(1 - rho_ij): agrupa por correlación."""
    z = rendimientos_estandarizados(precios_formacion)
    km = KMeans(n_clusters=k, n_init=10, random_state=semilla)
    etiquetas = km.fit_predict(z.T.values)
    return pd.Series(etiquetas, index=z.columns, name="grupo")


def ajustar_par(pa: pd.Series, pb: pd.Series):
    """Regresión MCO P^A = alpha + beta P^B con precios normalizados
    (divididos por el primer precio de la ventana). Devuelve alpha, beta y la
    base de normalización de cada acción."""
    datos = pd.concat([pa, pb], axis=1).dropna()
    base_a, base_b = datos.iloc[0, 0], datos.iloc[0, 1]
    ya, xb = datos.iloc[:, 0] / base_a, datos.iloc[:, 1] / base_b
    beta, alpha = np.polyfit(xb.values, ya.values, 1)
    return float(alpha), float(beta), float(base_a), float(base_b)


def vida_media(diferencial: pd.Series) -> float:
    """Vida media (en sesiones) de un AR(1) ajustado al diferencial:
    Delta s_t = c + lambda s_{t-1} + e_t,  vida media = -ln 2 / lambda."""
    s = diferencial.dropna()
    ds = s.diff().iloc[1:]
    lag = s.shift(1).iloc[1:]
    lam = np.polyfit(lag.values, ds.values, 1)[0]
    return float(-np.log(2) / lam) if lam < 0 else float("inf")


def candidatos(precios_formacion: pd.DataFrame, grupos: pd.Series,
               n_pares: int, max_por_grupo: int) -> pd.DataFrame:
    """Pares de mayor correlación dentro de cada grupo de k-means."""
    r = precios_formacion.pct_change(fill_method=None).iloc[1:]
    filas = []
    for g, miembros in grupos.groupby(grupos):
        tick = sorted(miembros.index)
        if len(tick) < 2:
            continue
        corr = r[tick].corr()
        for a, b in itertools.combinations(tick, 2):
            filas.append({"a": a, "b": b, "grupo": int(g), "corr": corr.loc[a, b]})
    df = pd.DataFrame(filas).sort_values("corr", ascending=False)
    df = df.groupby("grupo", group_keys=False).head(max_por_grupo)
    return df.sort_values("corr", ascending=False).head(n_pares).reset_index(drop=True)


def describir_pares(pares: pd.DataFrame, precios_ventana: pd.DataFrame) -> pd.DataFrame:
    """Añade alpha, beta, p-valor de Engle-Granger y vida media estimados en
    la ventana dada (nunca con datos posteriores)."""
    filas = []
    for _, p in pares.iterrows():
        pa, pb = precios_ventana[p.a], precios_ventana[p.b]
        alpha, beta, ba, bb = ajustar_par(pa, pb)
        datos = pd.concat([pa / ba, pb / bb], axis=1).dropna()
        s = datos.iloc[:, 0] - (alpha + beta * datos.iloc[:, 1])
        pval = coint(datos.iloc[:, 0], datos.iloc[:, 1])[1]
        filas.append({**p.to_dict(), "alpha": alpha, "beta": beta, "base_a": ba,
                      "base_b": bb, "p_coint": float(pval), "vida_media": vida_media(s)})
    return pd.DataFrame(filas)


def seleccionar_pares(precios: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.Series]:
    """Selección completa con los datos de formación (2013-2015)."""
    form = precios.loc[C.INICIO_FORMACION:C.FIN_FORMACION]
    grupos = agrupar(form, cfg.k_clusters)
    cand = candidatos(form, grupos, cfg.n_pares, cfg.max_pares_por_grupo)
    pares = describir_pares(cand, form)
    if cfg.filtro_pares == "reversion":
        ok = (pares["vida_media"] < cfg.horizonte) | (pares["p_coint"] < 0.10)
        pares = pares[ok].reset_index(drop=True)
    return pares, grupos


def reestimar(pares: pd.DataFrame, precios: pd.DataFrame, fin: str, anos: int = 3) -> pd.DataFrame:
    """Reestima alpha y beta con los `anos` años anteriores a `fin` (ventana
    móvil). Se usa para el periodo de prueba en la prueba de robustez."""
    ini = (pd.Timestamp(fin) - pd.DateOffset(years=anos)).strftime("%Y-%m-%d")
    return describir_pares(pares[["a", "b", "grupo", "corr"]], precios.loc[ini:fin])
