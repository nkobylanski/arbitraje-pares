"""Ejecuta el proyecto completo de principio a fin:

    python -m src.pipeline

1. Datos y análisis exploratorio.
2. Configuración inicial (la de la entrega 2).
3. Validación walk-forward dentro de 2016 de la operación, los pares, las
   variables y los modelos (sin tocar el periodo de prueba).
4. Evaluación final, una sola vez, en enero de 2017 - febrero de 2018.
5. Pruebas de robustez: costes, beta móvil, sin excluir saltos e Isolation Forest.

Todo se guarda en reports/.
"""
import itertools
import json
import time

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import graficas as G
from .datos import cargar_csv, matriz_cierres, preparar_precios
from .eda import composicion_grupos, resumen
from .modelos import (bootstrap, crear_modelo, cumple_objetivo, metricas,
                      probabilidades, senal_isolation_forest, validar)
from .pares import reestimar, seleccionar_pares
from .variables import generar_eventos, recalcular_costes, series_par, simular_par

DIR_TAB = C.RUTA_REPORTES / "tablas"
DIR_FIG = C.RUTA_REPORTES / "figuras"
DIR_MOD = C.RUTA_REPORTES / "modelos"


def _log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f} s] {msg}", flush=True)


def _redondear(d):
    if isinstance(d, dict):
        return {k: _redondear(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_redondear(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return None if np.isnan(d) else round(float(d), 5)
    if isinstance(d, (np.integer,)):
        return int(d)
    return d


def cfg_desde(fila) -> C.ConfigExperimento:
    """Configuración de operación a partir de una fila de la rejilla."""
    extra = C.PARES_AMPLIADO if fila["pares"] == "ampliado" else {}
    return C.con(C.CONFIG_INICIAL, horizonte=int(fila["horizonte"]), salida=fila["salida"],
                 umbral_z=float(fila["umbral_z"]), variables=fila.get("variables", "inicial"),
                 **extra)


class Cache:
    """Evita repetir la selección de pares y la simulación de eventos."""
    def __init__(self, precios):
        self.precios, self.pares, self.ev = precios, {}, {}

    def obtener_pares(self, cfg):
        k = (cfg.n_pares, cfg.max_pares_por_grupo, cfg.filtro_pares, cfg.horizonte)
        if k not in self.pares:
            self.pares[k] = seleccionar_pares(self.precios, cfg)[0]
        return self.pares[k]

    def eventos(self, cfg, inicio, fin):
        k = (cfg.n_pares, cfg.max_pares_por_grupo, cfg.filtro_pares, cfg.horizonte,
             cfg.salida, cfg.umbral_z, inicio, fin)
        if k not in self.ev:
            self.ev[k] = generar_eventos(self.obtener_pares(cfg), self.precios, inicio, fin, cfg)
        return self.ev[k]


# ---------------------------------------------------------------------------
def fase_validacion(cache: Cache):
    """Rejilla de configuraciones evaluada con walk-forward dentro de 2016."""
    filas_ref, filas_mod = [], []
    g = C.REJILLA_OPERACION
    combinaciones = list(itertools.product(g["horizonte"], g["salida"], g["pares"], g["umbral_z"]))
    for i, (H, sal, pares, uz) in enumerate(combinaciones, 1):
        base = {"horizonte": H, "salida": sal, "pares": pares, "umbral_z": uz}
        cfg = cfg_desde(base)
        ev = cache.eventos(cfg, C.INICIO_ENTRENAMIENTO, C.FIN_ENTRENAMIENTO)
        n_pares = len(cache.obtener_pares(cfg))
        filas_ref.append({**base, "n_pares": n_pares, **metricas(ev, np.ones(len(ev), bool))})
        if len(ev) < 30 or ev["etiqueta"].sum() < 5:
            continue
        for var in g["variables"]:
            for tipo, lista in C.REJILLA_MODELOS.items():
                for params in lista:
                    val = validar(ev, tipo, params, var)
                    for u in C.UMBRALES_PROBABILIDAD:
                        m = metricas(val, val["prob"].values >= u)
                        filas_mod.append({**base, "variables": var, "modelo": tipo,
                                          "params": json.dumps(params), "umbral_prob": u,
                                          "n_pares": n_pares, **m})
        _log(f"validación {i}/{len(combinaciones)}: H={H} salida={sal} pares={pares} |z|>={uz}")
    return pd.DataFrame(filas_ref), pd.DataFrame(filas_mod)


def elegir(tabla_mod: pd.DataFrame) -> pd.Series:
    """Criterio de selección (fijado antes de ver la prueba): mayor rendimiento
    neto medio de las operaciones aceptadas en validación, con al menos
    MIN_ACEPTADAS_VALIDACION aceptadas; desempate por mejora en pp."""
    t = tabla_mod[tabla_mod["aceptadas"] >= C.MIN_ACEPTADAS_VALIDACION]
    return t.sort_values(["neto_medio_m", "mejora_pp"], ascending=False).iloc[0]


def referencia(nombre, ev_te):
    """Operar todas las desviaciones, con su intervalo bootstrap del neto medio."""
    todas = np.ones(len(ev_te), bool)
    return {"estrategia": nombre, **metricas(ev_te, todas),
            "ic_neto_medio": bootstrap(ev_te, todas)["ic_neto_medio"]}


def evaluar(nombre, ev_tr, ev_te, tipo, params, variables, umbral, guardar=None):
    modelo = crear_modelo(tipo, params)
    prob = probabilidades(modelo, ev_tr, ev_te, variables)
    acepta = prob >= umbral
    if guardar:
        joblib.dump(modelo, DIR_MOD / guardar)
    m = metricas(ev_te, acepta)
    b = bootstrap(ev_te, acepta)
    return {"estrategia": nombre, **m, **b, "cumple_objetivo": cumple_objetivo(m)}, acepta


# ---------------------------------------------------------------------------
def main():
    for d in (DIR_TAB, DIR_FIG, DIR_MOD):
        d.mkdir(parents=True, exist_ok=True)
    salida = {}

    # 1. Datos ---------------------------------------------------------------
    df = cargar_csv()
    crudos = matriz_cierres(df)
    salida["eda"] = resumen(df, crudos)
    precios, info = preparar_precios(df, excluir_saltos=True)
    salida["preprocesado"] = info
    G.histograma_rendimientos(precios, DIR_FIG / "rendimientos.png")
    _log(f"datos: {info['tickers_finales']} empresas tras el preprocesado")

    cache = Cache(precios)

    # 2. Configuración inicial (entrega 2) -----------------------------------
    cfg0 = C.CONFIG_INICIAL
    pares0, grupos = seleccionar_pares(precios, cfg0)
    pares0.to_csv(DIR_TAB / "pares_inicial.csv", index=False)
    composicion_grupos(grupos).to_csv(DIR_TAB / "grupos_kmeans.csv", index=False)
    grupos.rename("grupo").to_csv(DIR_TAB / "asignacion_grupos.csv")
    salida["pares_inicial"] = {
        "n": len(pares0), "corr_min": pares0["corr"].min(),
        "coint_5": int((pares0["p_coint"] < 0.05).sum()),
        "vida_media_mediana": pares0["vida_media"].median(),
        "por_grupo": pares0["grupo"].value_counts().to_dict()}
    _log("pares de la configuración inicial seleccionados")

    # 3. Validación dentro de 2016 -------------------------------------------
    tabla_ref, tabla_mod = fase_validacion(cache)
    tabla_ref.to_csv(DIR_TAB / "validacion_referencia.csv", index=False)
    tabla_mod.to_csv(DIR_TAB / "validacion_modelos.csv", index=False)
    G.validacion_horizontes(tabla_ref, DIR_FIG / "validacion_horizontes.png")
    mejor = elegir(tabla_mod)
    cfg = cfg_desde(mejor)
    params = json.loads(mejor["params"])
    salida["seleccion"] = {"config": {k: mejor[k] for k in
                                      ["horizonte", "salida", "pares", "umbral_z", "variables",
                                       "modelo", "params", "umbral_prob"]},
                           "validacion": {k: mejor[k] for k in
                                          ["eventos", "aceptadas", "p_ref", "p_m", "mejora_pp",
                                           "neto_medio_ref", "neto_medio_m"]},
                           "combinaciones_probadas": len(tabla_mod)}
    # el mejor del otro tipo de modelo con la misma operación, para comparar
    misma = tabla_mod[(tabla_mod[["horizonte", "salida", "pares", "umbral_z", "variables"]]
                       == mejor[["horizonte", "salida", "pares", "umbral_z", "variables"]].values).all(axis=1)]
    otro_tipo = "random_forest" if mejor["modelo"] == "logistica" else "logistica"
    otro = elegir(misma[misma["modelo"] == otro_tipo])
    _log(f"configuración elegida: {salida['seleccion']['config']}")

    # 4. Evaluación final (una sola vez) -------------------------------------
    ini_tr, fin_tr, ini_te, fin_te = (C.INICIO_ENTRENAMIENTO, C.FIN_ENTRENAMIENTO,
                                      C.INICIO_PRUEBA, C.FIN_PRUEBA)
    pares_f = cache.obtener_pares(cfg)
    pares_f.to_csv(DIR_TAB / "pares_final.csv", index=False)
    ev_tr = cache.eventos(cfg, ini_tr, fin_tr)
    ev_te = cache.eventos(cfg, ini_te, fin_te)
    ev_tr.to_csv(DIR_TAB / "eventos_entrenamiento.csv", index=False)
    ev_te.to_csv(DIR_TAB / "eventos_prueba.csv", index=False)
    salida["pares_final"] = {"n": len(pares_f), "coint_10": int((pares_f["p_coint"] < 0.10).sum()),
                             "vida_media_menor_H": int((pares_f["vida_media"] < cfg.horizonte).sum())}

    nombres = {"logistica": "Regresión logística", "random_forest": "Random forest"}
    filas = []
    # configuración inicial, como en la entrega 2
    ev0_tr = cache.eventos(cfg0, ini_tr, fin_tr)
    ev0_te = cache.eventos(cfg0, ini_te, fin_te)
    filas.append(referencia("Inicial: referencia (todas)", ev0_te))
    for tipo, p in [("logistica", {"C": 1.0}), ("random_forest", {"max_depth": None, "min_samples_leaf": 3})]:
        filas.append(evaluar(f"Inicial: {nombres[tipo]}", ev0_tr, ev0_te, tipo, p, "inicial", 0.5)[0])
    # configuración final
    filas.append(referencia("Final: referencia (todas)", ev_te))
    fila_m, acepta_m = evaluar(f"Final: {nombres[mejor['modelo']]}", ev_tr, ev_te, mejor["modelo"],
                               params, cfg.variables, mejor["umbral_prob"], guardar="modelo_final.joblib")
    fila_o, acepta_o = evaluar(f"Final: {nombres[otro_tipo]}", ev_tr, ev_te, otro_tipo,
                               json.loads(otro["params"]), cfg.variables, otro["umbral_prob"],
                               guardar=f"modelo_{otro_tipo}.joblib")
    filas += [fila_m, fila_o]
    resultados = pd.DataFrame(filas)
    resultados.to_csv(DIR_TAB / "resultados_prueba.csv", index=False)
    salida["prueba"] = resultados.to_dict(orient="records")
    salida["eventos"] = {
        "entrenamiento": {"n": len(ev_tr), "positivos": int(ev_tr["etiqueta"].sum())},
        "prueba": {"n": len(ev_te), "positivos": int(ev_te["etiqueta"].sum()),
                   "duracion_media": ev_te["duracion"].mean(),
                   "bruto_revierten": ev_te.loc[ev_te.revierte == 1, "bruto"].mean() * 100,
                   "bruto_no_revierten": ev_te.loc[ev_te.revierte == 0, "bruto"].mean() * 100},
        "inicial_entrenamiento": {"n": len(ev0_tr), "positivos": int(ev0_tr["etiqueta"].sum())},
        "inicial_prueba": {"n": len(ev0_te), "positivos": int(ev0_te["etiqueta"].sum())}}
    G.acumulado(ev_te, {nombres[mejor["modelo"]]: acepta_m, nombres[otro_tipo]: acepta_o},
                DIR_FIG / "acumulado_prueba.png")
    par_ej = ev_te["par"].value_counts().index[0]
    fila_par = pares_f[(pares_f["a"] + "-" + pares_f["b"]) == par_ej].iloc[0]
    serie = series_par(fila_par, precios.loc[:fin_te], cfg).loc[ini_te:fin_te]
    G.ejemplo_par(serie, ev_te[ev_te["par"] == par_ej],
                  f"{par_ej}: z-score en la prueba (verde: etiqueta 1, naranja: etiqueta 0)",
                  cfg.umbral_z, DIR_FIG / "ejemplo_par.png")
    _log("evaluación final en el periodo de prueba hecha")

    # 5. Robustez -------------------------------------------------------------
    rob = []
    # 5a. costes: se recalculan etiquetas de entrenamiento y prueba y se reentrena
    filas_c = []
    for coste in C.COSTES_SENSIBILIDAD:
        tr_c, te_c = recalcular_costes(ev_tr, coste), recalcular_costes(ev_te, coste)
        f, _ = evaluar("", tr_c, te_c, mejor["modelo"], params, cfg.variables, mejor["umbral_prob"])
        filas_c.append({"coste_pb": coste, "estrategia": "Referencia (todas)",
                        "p_ref": f["p_ref"], "neto_medio": f["neto_medio_ref"]})
        filas_c.append({"coste_pb": coste, "estrategia": nombres[mejor["modelo"]],
                        "aceptadas": f["aceptadas"], "p_m": f["p_m"], "mejora_pp": f["mejora_pp"],
                        "neto_medio": f["neto_medio_m"]})
    costes = pd.DataFrame(filas_c)
    costes.to_csv(DIR_TAB / "sensibilidad_costes.csv", index=False)
    G.sensibilidad_costes(costes, DIR_FIG / "sensibilidad_costes.png")

    # 5b. beta móvil: alpha, beta de la prueba reestimados con 2014-2016
    params_te = reestimar(pares_f, precios, C.FIN_ENTRENAMIENTO)
    ev_te_b = generar_eventos(pares_f, precios, ini_te, fin_te, cfg, params=params_te)
    f, _ = evaluar("Beta móvil (2014-2016)", ev_tr, ev_te_b, mejor["modelo"], params,
                   cfg.variables, mejor["umbral_prob"])
    f["ic_neto_medio_ref"] = bootstrap(ev_te_b, np.ones(len(ev_te_b), bool))["ic_neto_medio"]
    rob.append(f)

    # 5c. sin excluir los tickers con saltos > 40 %
    precios_s, _ = preparar_precios(df, excluir_saltos=False)
    cache_s = Cache(precios_s)
    f, _ = evaluar("Sin excluir saltos > 40 %", cache_s.eventos(cfg, ini_tr, fin_tr),
                   cache_s.eventos(cfg, ini_te, fin_te), mejor["modelo"], params,
                   cfg.variables, mejor["umbral_prob"])
    f["pares_distintos"] = int(len(set(cache_s.obtener_pares(cfg)[["a", "b"]].agg("-".join, axis=1))
                                   ^ set(pares_f[["a", "b"]].agg("-".join, axis=1))))
    rob.append(f)

    # 5d. Isolation Forest frente a |z| >= umbral como detector de desviaciones
    ser_tr = {f"{p.a}-{p.b}": series_par(p, precios.loc[:fin_tr], cfg) for _, p in pares_f.iterrows()}
    ser_te = {f"{p.a}-{p.b}": series_par(p, precios.loc[:fin_te], cfg) for _, p in pares_f.iterrows()}
    z16 = pd.concat([s.loc[ini_tr:fin_tr, "z"] for s in ser_tr.values()]).dropna()
    contaminacion = float((z16.abs() >= cfg.umbral_z).mean())
    senales = senal_isolation_forest({k: v.loc[:fin_tr] for k, v in ser_tr.items()}, ser_te, contaminacion)
    ev_if = pd.DataFrame([e for k, s in ser_te.items()
                          for e in simular_par(s, ini_te, fin_te, cfg, nombre=k, senal=senales[k])])
    rob.append({**referencia("Isolation Forest (operar todas)", ev_if),
                "contaminacion": contaminacion,
                "coinciden_con_z": int(ev_if.merge(ev_te, on=["par", "fecha"]).shape[0])})
    robustez = pd.DataFrame(rob)
    robustez.to_csv(DIR_TAB / "robustez.csv", index=False)
    salida["robustez"] = robustez.to_dict(orient="records")
    salida["costes"] = costes.to_dict(orient="records")
    _log("pruebas de robustez hechas")

    with open(C.RUTA_REPORTES / "metricas.json", "w", encoding="utf-8") as fh:
        json.dump(_redondear(salida), fh, ensure_ascii=False, indent=2, default=str)
    _log("resultados guardados en reports/")
    print(resultados[["estrategia", "eventos", "aceptadas", "p_ref", "p_m", "mejora_pp",
                      "neto_medio_ref", "neto_medio_m", "cumple_objetivo"]].round(4).to_string())


if __name__ == "__main__":
    main()
