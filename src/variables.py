"""Diferencial, variables, detección de desviaciones, simulación de cada
operación y etiquetado con costes.

Regla anti-fuga: todas las series se calculan con ventanas que terminan el
día t, y un periodo [inicio, fin] solo ve precios hasta `fin`. Un evento solo
se admite si su horizonte completo cabe dentro del periodo, así la etiqueta
nunca depende de precios posteriores a `fin`.
"""
import numpy as np
import pandas as pd

# Conjuntos de variables: las tres de la entrega 2 y el conjunto ampliado
CONJUNTOS_VARIABLES = {
    "inicial": ["z", "corr", "vol"],
    "ampliado": ["z", "corr", "vol", "abs_z_prev", "desviacion", "vida_media"],
}
VARIABLES = ["z", "abs_z", "abs_z_prev", "corr", "vol", "desviacion", "vida_media"]


def series_par(par, precios: pd.DataFrame, cfg, alpha=None, beta=None) -> pd.DataFrame:
    """Series diarias de un par: diferencial, z-score y variables."""
    alpha = par["alpha"] if alpha is None else alpha
    beta = par["beta"] if beta is None else beta
    A = precios[par["a"]] / par["base_a"]
    B = precios[par["b"]] / par["base_b"]
    s = A - (alpha + beta * B)
    media = s.rolling(cfg.ventana_z).mean()
    desv = s.rolling(cfg.ventana_z).std()
    z = (s - media) / desv
    rA, rB = A.pct_change(fill_method=None), B.pct_change(fill_method=None)
    df = pd.DataFrame({
        "A": A, "B": B, "s": s, "media": media, "z": z,
        "abs_z": z.abs(), "abs_z_prev": z.abs().shift(1),
        "corr": rA.rolling(cfg.ventana_corr).corr(rB),
        "vol": s.diff().rolling(cfg.ventana_vol).std(),
    })
    df["exposicion"] = A.abs() + abs(beta) * B.abs()
    df["desviacion"] = (s - media).abs() / df["exposicion"] * 100   # en %
    df["vida_media"] = min(par["vida_media"], 500.0)
    df["beta"] = beta
    return df


def simular_par(df: pd.DataFrame, inicio, fin, cfg, nombre="", senal=None) -> list:
    """Recorre el periodo y abre una operación cada vez que hay una desviación
    (|z| >= umbral, o la señal dada) y no hay otra abierta en el par.

    - z > 0: se vende A y se compra beta de B (se apuesta a que s baja); z < 0, al revés.
    - Cierre: salida="media" cuando s cruza la media que había en la entrada;
      salida="z05" cuando |z| < 0,5; o, como mucho, a las `horizonte` sesiones.
    - Rendimiento sobre la exposición bruta |A| + |beta B| de la entrada,
      menos `coste_pb` puntos básicos por operación completa.
    - Etiqueta = 1 si revierte dentro del horizonte y el neto es positivo.
    """
    df = df.loc[:fin]
    fechas = df.index
    pos_ini = fechas.searchsorted(pd.Timestamp(inicio))
    ultimo = len(fechas) - 1
    H = cfg.horizonte
    s, z, media = df["s"].values, df["z"].values, df["media"].values
    feats = df[VARIABLES].values
    expo = df["exposicion"].values
    if senal is None:
        senal = np.abs(z) >= cfg.umbral_z
    else:
        senal = senal.reindex(fechas).fillna(False).values

    eventos, t = [], pos_ini
    while t <= ultimo - H:          # el horizonte completo debe caber en el periodo
        if not senal[t] or np.isnan(feats[t]).any() or np.isnan(s[t]):
            t += 1
            continue
        direccion = -np.sign(z[t])
        s_e, m_e = s[t], media[t]
        revierte, salida, u_ultimo_valido = False, None, t
        for u in range(t + 1, t + H + 1):
            if np.isnan(s[u]):
                continue
            u_ultimo_valido = u
            if cfg.salida == "media":
                cruza = direccion * (s[u] - m_e) >= 0
            else:
                cruza = (not np.isnan(z[u])) and abs(z[u]) < 0.5
            if cruza:
                revierte, salida = True, u
                break
        if salida is None:
            salida = u_ultimo_valido
        bruto = direccion * (s[salida] - s_e) / expo[t]
        neto = bruto - cfg.coste_pb / 1e4
        eventos.append({
            "par": nombre, "fecha": fechas[t], "fecha_salida": fechas[salida],
            "fecha_limite": fechas[t + H], "direccion": int(direccion),
            "duracion": int(salida - t), "revierte": int(revierte),
            "bruto": bruto, "neto": neto, "etiqueta": int(revierte and neto > 0),
            **dict(zip(VARIABLES, feats[t])),
        })
        t = salida + 1             # no se solapan operaciones en un mismo par
    return eventos


def generar_eventos(pares: pd.DataFrame, precios: pd.DataFrame, inicio, fin, cfg,
                    params=None) -> pd.DataFrame:
    """Eventos de todos los pares en [inicio, fin]. `params` permite pasar
    alpha y beta reestimados (DataFrame con las mismas filas que `pares`)."""
    precios = precios.loc[:fin]
    todos = []
    for i, par in pares.iterrows():
        p = par if params is None else params.iloc[i]
        df = series_par(p, precios, cfg)
        todos += simular_par(df, inicio, fin, cfg, nombre=f"{par['a']}-{par['b']}")
    cols = ["par", "fecha", "fecha_salida", "fecha_limite", "direccion", "duracion",
            "revierte", "bruto", "neto", "etiqueta"] + VARIABLES
    return pd.DataFrame(todos, columns=cols).sort_values("fecha").reset_index(drop=True)


def recalcular_costes(eventos: pd.DataFrame, coste_pb: float) -> pd.DataFrame:
    """Mismas operaciones con otro coste (la salida no depende del coste)."""
    e = eventos.copy()
    e["neto"] = e["bruto"] - coste_pb / 1e4
    e["etiqueta"] = ((e["revierte"] == 1) & (e["neto"] > 0)).astype(int)
    return e
