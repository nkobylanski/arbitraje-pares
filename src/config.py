"""Configuración centralizada del proyecto.

Todas las fechas, umbrales e hiperparámetros están aquí para que el
experimento sea reproducible y fácil de modificar.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DATOS = RAIZ / "data" / "all_stocks_5yr.csv"
RUTA_REPORTES = RAIZ / "reports"

SEMILLA = 42

# --- Periodos (sin mezclar fechas entre ellos) ------------------------------
INICIO_FORMACION = "2013-02-08"   # selección de pares y estimación de alpha, beta
FIN_FORMACION = "2015-12-31"
INICIO_ENTRENAMIENTO = "2016-01-01"  # eventos para entrenar los clasificadores
FIN_ENTRENAMIENTO = "2016-12-31"
INICIO_PRUEBA = "2017-01-01"         # evaluación final (se usa una sola vez)
FIN_PRUEBA = "2018-02-07"

# --- Limpieza --------------------------------------------------------------
UMBRAL_ERROR_DIA = 0.20      # salto de un día que se deshace al siguiente
UMBRAL_SALTO_EXCLUSION = 0.40  # saltos que indican escisiones no ajustadas
COBERTURA_MINIMA = 0.85      # fracción mínima de sesiones en 2013-2015


@dataclass(frozen=True)
class ConfigExperimento:
    """Parámetros que definen pares, operación y etiquetas."""
    # Selección de pares
    k_clusters: int = 8
    n_pares: int = 30              # pares candidatos (por correlación)
    max_pares_por_grupo: int = 30  # 30 = sin límite efectivo
    filtro_pares: str = "ninguno"  # "ninguno" | "reversion" (vida media < horizonte o coint. al 10 %)
    beta_movil: bool = False       # reestimar alpha, beta con los 3 años previos a cada periodo
    excluir_saltos: bool = True    # excluir tickers con saltos > 40 %

    # Variables
    variables: str = "inicial"     # "inicial" (z, corr, vol) | "ampliado"
    ventana_z: int = 60
    ventana_corr: int = 60
    ventana_vol: int = 20

    # Operación
    umbral_z: float = 2.0
    horizonte: int = 10            # sesiones máximas de una operación
    salida: str = "media"          # "media": cruza la media de entrada | "z05": |z| < 0,5
    coste_pb: float = 20.0         # puntos básicos por operación completa


CONFIG_INICIAL = ConfigExperimento()

# Rejilla de configuraciones de operación que se comparan con validación
# walk-forward dentro de 2016 (fases 1 y 2 del plan de la entrega 2).
REJILLA_OPERACION = {
    "horizonte": [10, 20, 30],
    "salida": ["media", "z05"],
    "pares": ["inicial", "ampliado"],   # 30 pares / hasta 100 filtrados
    "umbral_z": [2.0, 2.5],
    "variables": ["inicial", "ampliado"],
}
PARES_AMPLIADO = dict(n_pares=100, max_pares_por_grupo=20, filtro_pares="reversion")

# Rejilla de modelos (fase 3)
REJILLA_MODELOS = {
    "logistica": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "random_forest": [{"max_depth": d, "min_samples_leaf": h}
                      for d in (3, None) for h in (3, 10)],
}
UMBRALES_PROBABILIDAD = [0.5, 0.6]
MIN_ACEPTADAS_VALIDACION = 15   # una configuración que acepta menos no se elige

# Evaluación
OBJETIVO_PP = 5.0     # mejora mínima de precisión (puntos porcentuales)
N_BOOTSTRAP = 2000
COSTES_SENSIBILIDAD = [10.0, 20.0, 30.0]


def con(config: ConfigExperimento, **cambios) -> ConfigExperimento:
    """Devuelve una copia de la configuración con algunos campos cambiados."""
    return replace(config, **cambios)
