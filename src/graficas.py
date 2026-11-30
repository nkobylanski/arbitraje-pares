"""Gráficas que se guardan en reports/figuras y se usan en la memoria."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL, NARANJA, GRIS, VERDE, ROJO = "#2b6cb0", "#dd6b20", "#718096", "#2f855a", "#c53030"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def histograma_rendimientos(precios: pd.DataFrame, ruta):
    r = precios.pct_change(fill_method=None).stack() * 100
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.hist(r.clip(-10, 10), bins=120, color=AZUL, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xlabel("Rendimiento diario (%) (recortado a ±10 %)")
    ax.set_ylabel("Frecuencia (escala log.)")
    fig.savefig(ruta)
    plt.close(fig)


def ejemplo_par(serie: pd.DataFrame, eventos: pd.DataFrame, titulo: str, umbral, ruta):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(serie.index, serie["z"], color=GRIS, lw=0.8)
    for u in (umbral, -umbral):
        ax.axhline(u, color=ROJO, lw=0.7, ls="--")
    ax.axhline(0, color="black", lw=0.5)
    for _, e in eventos.iterrows():
        c = VERDE if e["etiqueta"] == 1 else NARANJA
        ax.axvspan(e["fecha"], e["fecha_salida"], color=c, alpha=0.25, lw=0)
    ax.set_ylabel("$z_t$")
    ax.set_title(titulo, fontsize=9)
    fig.savefig(ruta)
    plt.close(fig)


def validacion_horizontes(tabla_ref: pd.DataFrame, ruta):
    """Tasa de reversión rentable de la referencia en 2016 por horizonte y salida."""
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    t = tabla_ref[(tabla_ref["umbral_z"] == 2.0)]
    for (sal, pares), g in t.groupby(["salida", "pares"]):
        g = g.sort_values("horizonte")
        ax.plot(g["horizonte"], 100 * g["p_ref"], marker="o",
                ls="-" if sal == "media" else "--",
                color=AZUL if pares == "inicial" else NARANJA,
                label=f"{'cruce media' if sal == 'media' else '|z|<0,5'}, pares {pares}")
    ax.set_xlabel("Horizonte (sesiones)")
    ax.set_ylabel("$p_{ref}$ en 2016 (%)")
    ax.set_xticks([10, 20, 30])
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.savefig(ruta)
    plt.close(fig)


def sensibilidad_costes(tabla: pd.DataFrame, ruta):
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for est, g in tabla.groupby("estrategia", sort=False):
        ax.plot(g["coste_pb"], g["neto_medio"], marker="o", label=est)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Coste por operación completa (pb)")
    ax.set_ylabel("Rend. neto medio (%)")
    ax.set_xticks(sorted(tabla["coste_pb"].unique()))
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(ruta)
    plt.close(fig)


def acumulado(eventos: pd.DataFrame, aceptar: dict, ruta):
    """Rendimiento neto acumulado (suma de rendimientos por operación) en la prueba."""
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    e = eventos.sort_values("fecha_salida")
    ax.plot(e["fecha_salida"], e["neto"].cumsum() * 100, color=GRIS, label="Referencia (todas)")
    colores = [AZUL, NARANJA, VERDE]
    for (nombre, mask), c in zip(aceptar.items(), colores):
        m = pd.Series(mask, index=eventos.index).loc[e.index].values
        ax.plot(e["fecha_salida"][m], e["neto"][m].cumsum() * 100, color=c, label=nombre)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Suma de rend. netos (%)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(ruta)
    plt.close(fig)
