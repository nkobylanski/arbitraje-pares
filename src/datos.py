"""Carga y limpieza de los precios del S&P 500."""
import numpy as np
import pandas as pd

from . import config as C


def cargar_csv(ruta=C.RUTA_DATOS) -> pd.DataFrame:
    """Lee all_stocks_5yr.csv, convierte tipos y elimina filas no válidas."""
    df = pd.read_csv(ruta)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close", "Name"])
    df = df[df["close"] > 0]
    df = df.drop_duplicates(subset=["date", "Name"], keep="first")
    return df


def matriz_cierres(df: pd.DataFrame) -> pd.DataFrame:
    """Matriz fecha x ticker con el precio de cierre (sin interpolar)."""
    return df.pivot(index="date", columns="Name", values="close").sort_index()


def errores_un_dia(precios: pd.DataFrame, umbral=C.UMBRAL_ERROR_DIA) -> pd.DataFrame:
    """Marca los cierres erróneos de un solo día: el precio se mueve más de
    `umbral` respecto al día anterior y al día siguiente vuelve a un valor
    cercano al de antes (diferencia menor que umbral / 4)."""
    prev = precios.shift(1)
    sig = precios.shift(-1)
    salto = (precios / prev - 1).abs() > umbral
    vuelve = (sig / prev - 1).abs() < umbral / 4
    return salto & vuelve


def tickers_con_saltos(precios: pd.DataFrame, umbral=C.UMBRAL_SALTO_EXCLUSION) -> list:
    """Tickers con algún rendimiento diario de más del `umbral` en valor absoluto."""
    r = precios.pct_change(fill_method=None)
    return sorted(r.columns[(r.abs() > umbral).any()].tolist())


def preparar_precios(df: pd.DataFrame, excluir_saltos: bool = True):
    """Aplica el preprocesado completo. Devuelve la matriz de precios limpia
    y un diccionario con lo que se ha hecho en cada paso."""
    precios = matriz_cierres(df)
    info = {"tickers_iniciales": precios.shape[1], "sesiones": precios.shape[0],
            "faltantes_pct": float(precios.isna().mean().mean() * 100)}

    errores = errores_un_dia(precios)
    lista_err = [(t, d.strftime("%Y-%m-%d")) for d, t in zip(*np.where(errores.values))
                 for d, t in [(precios.index[d], precios.columns[t])]]
    info["errores_un_dia"] = sorted(lista_err)
    precios = precios.mask(errores)

    formacion = precios.loc[C.INICIO_FORMACION:C.FIN_FORMACION]
    cobertura = formacion.notna().mean()
    precios = precios.loc[:, cobertura >= C.COBERTURA_MINIMA]
    info["tickers_cobertura"] = precios.shape[1]

    saltos = tickers_con_saltos(precios)
    info["tickers_saltos"] = saltos
    if excluir_saltos:
        precios = precios.drop(columns=saltos)
    info["tickers_finales"] = precios.shape[1]
    return precios, info


def cargar_precios(excluir_saltos: bool = True, ruta=C.RUTA_DATOS):
    return preparar_precios(cargar_csv(ruta), excluir_saltos=excluir_saltos)
