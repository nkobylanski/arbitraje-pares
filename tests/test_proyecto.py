"""Pruebas automáticas (pytest). Usan datos sintéticos, así que no necesitan
el CSV y tardan pocos segundos:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.datos import errores_un_dia, preparar_precios, tickers_con_saltos
from src.modelos import bootstrap, metricas, pliegues_walk_forward
from src.pares import agrupar, vida_media
from src.variables import generar_eventos, recalcular_costes, series_par


# ----------------------------------------------------------------- utilidades
def fechas(n, inicio="2015-06-01"):
    return pd.bdate_range(inicio, periods=n)


def par_sintetico(n=500, semilla=0):
    """Dos precios cointegrados: B es un paseo aleatorio y A = B + ruido AR(1)."""
    rng = np.random.default_rng(semilla)
    b = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.85 * e[t - 1] + rng.normal(0, 0.8)
    a = b + e
    return pd.DataFrame({"A": a, "B": b}, index=fechas(n))


FILA_PAR = {"a": "A", "b": "B", "alpha": 0.0, "beta": 1.0, "base_a": 1.0,
            "base_b": 1.0, "vida_media": 4.3}


def eventos_sinteticos(precios, inicio="2016-01-01", fin="2016-12-31", cfg=C.CONFIG_INICIAL):
    return generar_eventos(pd.DataFrame([FILA_PAR]), precios, inicio, fin, cfg)


# ------------------------------------------------------------------- datos
def test_detecta_error_de_un_dia_pero_no_un_cambio_permanente():
    p = pd.DataFrame({"X": [10, 10, 13, 10, 10], "Y": [10, 10, 13, 13, 13]},
                     index=fechas(5), dtype=float)
    err = errores_un_dia(p)
    assert err["X"].tolist() == [False, False, True, False, False]
    assert not err["Y"].any()


def test_excluye_tickers_con_saltos_grandes():
    p = pd.DataFrame({"X": [10, 10.1, 15, 15], "Y": [10, 10.1, 10.2, 10.3]},
                     index=fechas(4), dtype=float)
    assert tickers_con_saltos(p) == ["X"]


def test_preprocesado_completo_sobre_csv_sintetico():
    idx = pd.bdate_range("2013-02-08", "2018-02-07")
    filas = []
    for t, mult in [("AAA", 1.0), ("BBB", 1.0), ("CCC", 1.0)]:
        precio = np.full(len(idx), 50.0)
        if t == "CCC":
            precio[400:] *= 0.5          # salto de -50 %: se excluye
        filas += [{"date": d, "close": c, "Name": t} for d, c in zip(idx, precio)]
    df = pd.DataFrame(filas)
    precios, info = preparar_precios(df)
    assert list(precios.columns) == ["AAA", "BBB"]
    assert info["tickers_saltos"] == ["CCC"]


# ------------------------------------------------------------------- pares
def test_kmeans_agrupa_series_correlacionadas():
    rng = np.random.default_rng(1)
    n = 400
    f1, f2 = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    r = {f"g1_{i}": f1 + rng.normal(0, 0.003, n) for i in range(4)}
    r.update({f"g2_{i}": f2 + rng.normal(0, 0.003, n) for i in range(4)})
    precios = pd.DataFrame({k: 100 * np.exp(np.cumsum(v)) for k, v in r.items()}, index=fechas(n))
    g = agrupar(precios, k=2)
    assert g[[f"g1_{i}" for i in range(4)]].nunique() == 1
    assert g[[f"g2_{i}" for i in range(4)]].nunique() == 1
    assert g["g1_0"] != g["g2_0"]


def test_vida_media_de_un_ar1():
    rng = np.random.default_rng(2)
    s = np.zeros(20000)
    for t in range(1, len(s)):
        s[t] = 0.9 * s[t - 1] + rng.normal()
    # lambda = phi - 1 = -0.1  ->  vida media = ln 2 / 0.1 = 6,93
    assert vida_media(pd.Series(s)) == pytest.approx(np.log(2) / 0.1, rel=0.1)


# ------------------------------------------------------ variables y etiquetas
def test_zscore_no_usa_datos_futuros():
    p = par_sintetico()
    s1 = series_par(FILA_PAR, p, C.CONFIG_INICIAL)
    p2 = p.copy()
    p2.iloc[300:, 0] *= 1.5                     # se cambian precios a partir de t=300
    s2 = series_par(FILA_PAR, p2, C.CONFIG_INICIAL)
    pd.testing.assert_frame_equal(s1.iloc[:300], s2.iloc[:300])


def test_cambiar_precios_posteriores_no_altera_etiquetas_de_entrenamiento():
    p = par_sintetico()
    e1 = eventos_sinteticos(p)
    p2 = p.copy()
    p2.loc["2017-01-01":] *= np.random.default_rng(3).uniform(0.5, 1.5, p2.loc["2017-01-01":].shape)
    e2 = eventos_sinteticos(p2)
    assert len(e1) > 5
    pd.testing.assert_frame_equal(e1, e2)
    # y el horizonte completo de cada operación cabe dentro del periodo
    assert (e1["fecha_limite"] <= pd.Timestamp("2016-12-31")).all()


def test_no_hay_operaciones_solapadas_en_un_par():
    e = eventos_sinteticos(par_sintetico(), cfg=C.con(C.CONFIG_INICIAL, horizonte=30))
    for _, g in e.groupby("par"):
        g = g.sort_values("fecha")
        assert (g["fecha"].values[1:] > g["fecha_salida"].values[:-1]).all()


def test_direccion_y_etiqueta_de_una_reversion():
    idx = fechas(120)
    b = 100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.005, 120)))
    a = b + np.sin(np.arange(120)) * 0.2          # diferencial casi constante...
    a[100] += 5                                   # ...que se separa hacia arriba
    #                                               y vuelve al día siguiente
    p = pd.DataFrame({"A": a, "B": b}, index=idx)
    e = generar_eventos(pd.DataFrame([FILA_PAR]), p, idx[90], idx[-1], C.CONFIG_INICIAL)
    ev = e[e["fecha"] == idx[100]].iloc[0]
    assert ev["direccion"] == -1                  # z > 0: vender A y comprar B
    assert ev["revierte"] == 1 and ev["bruto"] > 0 and ev["etiqueta"] == 1


def test_costes_se_restan_del_rendimiento():
    e = pd.DataFrame({"bruto": [0.003, 0.001, -0.002], "revierte": [1, 1, 0]})
    r = recalcular_costes(e, 20)
    assert r["neto"].tolist() == pytest.approx([0.001, -0.001, -0.004])
    assert r["etiqueta"].tolist() == [1, 0, 0]   # revierte pero no cubre el coste -> 0


# ------------------------------------------------------------------- modelos
def test_mejora_en_puntos_porcentuales():
    e = pd.DataFrame({"etiqueta": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                      "neto": [.01, -.01, -.01, -.01, .01, -.01, -.01, -.01, -.01, -.01],
                      "revierte": [1, 0, 0, 0, 1, 0, 0, 0, 0, 0]})
    acepta = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 0], bool)
    m = metricas(e, acepta)
    assert m["p_ref"] == pytest.approx(0.2)
    assert m["p_m"] == pytest.approx(0.5)
    assert m["mejora_pp"] == pytest.approx(30.0)
    b = bootstrap(e, acepta, n=300)
    lo, hi = b["ic_mejora_pp"]
    assert lo <= m["mejora_pp"] <= hi


def test_walk_forward_solo_entrena_con_operaciones_cerradas():
    fechas_ev = pd.date_range("2016-01-05", "2016-12-20", freq="5D")
    e = pd.DataFrame({"fecha": fechas_ev, "fecha_salida": fechas_ev + pd.Timedelta(days=14)})
    n = 0
    for ent, val in pliegues_walk_forward(e):
        n += 1
        assert (ent["fecha_salida"] < val["fecha"].min()).all()
        assert ent.index.intersection(val.index).empty
    assert n == 3
