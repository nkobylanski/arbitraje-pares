"""Clasificadores, métricas del objetivo y validación walk-forward."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .variables import CONJUNTOS_VARIABLES


def crear_modelo(tipo: str, params: dict):
    if tipo == "logistica":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=params.get("C", 1.0), class_weight="balanced", max_iter=2000))
    if tipo == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 3),
            class_weight="balanced", random_state=C.SEMILLA, n_jobs=-1)
    raise ValueError(tipo)


def probabilidades(modelo, entrenamiento: pd.DataFrame, objetivo: pd.DataFrame,
                   variables="inicial") -> np.ndarray:
    """Entrena con `entrenamiento` y devuelve P(etiqueta=1) en `objetivo`.
    Si el entrenamiento tiene una sola clase, devuelve esa proporción."""
    cols = CONJUNTOS_VARIABLES[variables]
    y = entrenamiento["etiqueta"].values
    if len(np.unique(y)) < 2:
        return np.full(len(objetivo), float(y.mean()) if len(y) else 0.0)
    modelo.fit(entrenamiento[cols].values, y)
    return modelo.predict_proba(objetivo[cols].values)[:, 1]


# ---------------------------------------------------------------------------
# Métricas del objetivo cuantificado
# ---------------------------------------------------------------------------
def metricas(eventos: pd.DataFrame, aceptar: np.ndarray) -> dict:
    """p_ref: proporción de etiquetas 1 entre todas las desviaciones (operar todas).
    p_m: precisión del modelo (proporción de etiquetas 1 entre las aceptadas).
    mejora_pp = 100 (p_m - p_ref). Rendimientos netos medios en %."""
    aceptar = np.asarray(aceptar, bool)
    y, neto = eventos["etiqueta"].values, eventos["neto"].values
    n_ac = int(aceptar.sum())
    p_ref = float(y.mean()) if len(y) else np.nan
    p_m = float(y[aceptar].mean()) if n_ac else np.nan
    return {
        "eventos": len(y), "aceptadas": n_ac,
        "p_ref": p_ref, "p_m": p_m,
        "mejora_pp": 100 * (p_m - p_ref) if n_ac else np.nan,
        "neto_medio_ref": float(neto.mean() * 100) if len(y) else np.nan,
        "neto_medio_m": float(neto[aceptar].mean() * 100) if n_ac else np.nan,
        "neto_total_ref": float(neto.sum() * 100),
        "neto_total_m": float(neto[aceptar].sum() * 100),
        "reversion_natural": float(eventos["revierte"].mean()) if len(y) else np.nan,
    }


def cumple_objetivo(m: dict) -> bool:
    return bool(m["aceptadas"] > 0 and m["mejora_pp"] >= C.OBJETIVO_PP and m["neto_medio_m"] > 0)


def bootstrap(eventos: pd.DataFrame, aceptar: np.ndarray, n=C.N_BOOTSTRAP,
              semilla=C.SEMILLA) -> dict:
    """Intervalos bootstrap al 95 % (remuestreo de eventos) de la mejora en
    puntos porcentuales y del rendimiento neto medio de las aceptadas."""
    rng = np.random.default_rng(semilla)
    y, neto, ac = eventos["etiqueta"].values, eventos["neto"].values, np.asarray(aceptar, bool)
    mejoras, netos = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a = ac[i]
        if a.sum() == 0:
            continue
        mejoras.append(100 * (y[i][a].mean() - y[i].mean()))
        netos.append(neto[i][a].mean() * 100)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)
    return {"ic_mejora_pp": q(mejoras), "ic_neto_medio": q(netos)}


# ---------------------------------------------------------------------------
# Validación walk-forward dentro del periodo de entrenamiento (2016)
# ---------------------------------------------------------------------------
INICIOS_VALIDACION = ["2016-04-01", "2016-07-01", "2016-10-01"]


def pliegues_walk_forward(eventos: pd.DataFrame, inicios=INICIOS_VALIDACION):
    """Ventana creciente: se valida en cada trimestre de 2016 (desde el segundo)
    entrenando solo con operaciones ya CERRADAS antes de que empiece."""
    limites = [pd.Timestamp(d) for d in inicios] + [pd.Timestamp("2100-01-01")]
    for ini, fin in zip(limites[:-1], limites[1:]):
        ent = eventos[eventos["fecha_salida"] < ini]
        val = eventos[(eventos["fecha"] >= ini) & (eventos["fecha"] < fin)]
        yield ent, val


def validar(eventos: pd.DataFrame, tipo: str, params: dict, variables="inicial") -> pd.DataFrame:
    """Probabilidades fuera de muestra de cada evento de validación."""
    salida = []
    for ent, val in pliegues_walk_forward(eventos):
        if len(val) == 0:
            continue
        prob = probabilidades(crear_modelo(tipo, params), ent, val, variables)
        salida.append(val.assign(prob=prob))
    return pd.concat(salida) if salida else eventos.iloc[0:0].assign(prob=[])


# ---------------------------------------------------------------------------
# Isolation Forest como detector alternativo de desviaciones
# ---------------------------------------------------------------------------
def senal_isolation_forest(series_entrenamiento: dict, series_objetivo: dict,
                           contaminacion: float):
    """Ajusta un Isolation Forest con (z, Delta z, vol relativa) de todos los
    pares en el periodo de entrenamiento y devuelve, para cada par, una serie
    booleana con los días anómalos del periodo objetivo."""
    def matriz(df):
        X = pd.DataFrame({"z": df["z"], "dz": df["z"].diff(),
                          "volrel": df["vol"] / df["vol"].rolling(60).mean()})
        return X.dropna()
    Xtr = pd.concat([matriz(d) for d in series_entrenamiento.values()])
    iso = IsolationForest(n_estimators=300, contamination=contaminacion,
                          random_state=C.SEMILLA).fit(Xtr.values)
    senales = {}
    for k, d in series_objetivo.items():
        X = matriz(d)
        senales[k] = pd.Series(iso.predict(X.values) == -1, index=X.index)
    return senales
