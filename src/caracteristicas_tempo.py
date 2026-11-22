"""Características no domínio do tempo, por janela (requisito 3.2).

Todas calculadas sobre o SINAL BRUTO da janela (sem remover a média), x[n], n = 0..N-1,
na unidade do sinal (u.a. no piezo, cuja calibração não é informada; m/s² na IMU, premissa):

    média            μ    = (1/N) Σ x[n]                         [u]
    potência média   P    = (1/N) Σ x[n]²                        [u²]
    RMS                   = √P                                   [u]
    desvio padrão    σ    = √((1/N) Σ (x[n] − μ)²)  (divisor N)  [u]
    pico absoluto         = max |x[n]|                           [u]
    pico a pico           = max x[n] − min x[n]                  [u]
    fator de crista  FC   = pico absoluto / RMS                  [adimensional]

Identidades verificadas numericamente: P = RMS²  e  RMS² = σ² + μ².

Características OPCIONAIS (adimensionais):
    curtose          K    = (1/N) Σ (x[n] − μ)⁴ / σ⁴                              [–]
                            (= 3 para sinal gaussiano; > 3 indica picos impulsivos raros e fortes)
    pico da autocorrelação  ρ_max = maior máximo local de r[k] = Σ x̃[n]·x̃[n+k] / Σ x̃[n]²
                            para atrasos k/fs entre config.AUTOCORR_ATRASOS_S (3–50 ms), x̃ = x − μ   [–]
                            (próximo de 1: o sinal se repete com aquele atraso; 0: sem repetição)

Uso:  python -m src.caracteristicas_tempo
Saídas: results/tables/caract_tempo_janelas.csv, caract_tempo_resumo.csv,
        identidades_tempo.csv; figuras etapa5_* em results/figures/.

u = unidade do sinal: u.a. no piezo (calibração não informada); m/s² na IMU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import correlate, find_peaks

from . import config
from .janelamento import iterar_janelas

CARACTERISTICAS = ["media", "rms", "potencia", "desvio", "pico_abs", "pico_a_pico", "fator_crista"]
OPCIONAIS = ["curtose", "pico_autocorr"]
# Unidades na IMU; no piezo, plots.unidade_caracteristica troca m/s² por u.a.
UNIDADES = {"media": "m/s²", "rms": "m/s²", "potencia": "(m/s²)²", "desvio": "m/s²",
            "pico_abs": "m/s²", "pico_a_pico": "m/s²", "fator_crista": "–",
            "curtose": "–", "pico_autocorr": "–"}
NOMES = {"media": "Média μ", "rms": "RMS", "potencia": "Potência média P", "desvio": "Desvio padrão σ",
         "pico_abs": "Pico absoluto", "pico_a_pico": "Pico a pico", "fator_crista": "Fator de crista",
         "curtose": "Curtose", "pico_autocorr": "Pico da autocorrelação (3–50 ms)"}


def curtose(x: np.ndarray) -> float:
    """Curtose (não excesso) de x: m4/σ⁴, momentos populacionais. Adimensional."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    return float(np.mean(d**4) / np.mean(d**2) ** 2)


def pico_autocorrelacao(x: np.ndarray, fs: float, atrasos_s: tuple | None = None) -> float:
    """Maior máximo local da autocorrelação normalizada (r[0] = 1) para atrasos em atrasos_s [s].

    Retorna 0 se não houver máximo local na faixa. Adimensional."""
    lo_s, hi_s = atrasos_s or config.AUTOCORR_ATRASOS_S
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    e = float(np.dot(x, x))
    if e <= 0:
        return 0.0
    lo, hi = max(1, int(round(lo_s * fs))), min(len(x) - 1, int(round(hi_s * fs)))
    r = correlate(x, x, mode="full", method="fft")[len(x) - 1:] / e
    seg = r[lo:hi + 1]
    p, _ = find_peaks(seg)
    return float(max(0.0, seg[p].max())) if len(p) else 0.0


def caracteristicas_opcionais(x: np.ndarray, fs: float) -> dict:
    return {"curtose": curtose(x), "pico_autocorr": pico_autocorrelacao(x, fs)}


def caracteristicas_tempo(x: np.ndarray) -> dict:
    """As 7 características temporais de uma janela x [u] (ver docstring do módulo)."""
    x = np.asarray(x, dtype=float)
    media = x.mean()
    potencia = np.mean(x**2)
    rms = np.sqrt(potencia)
    pico_abs = np.max(np.abs(x))
    return {
        "media": media,
        "rms": rms,
        "potencia": potencia,
        "desvio": x.std(ddof=0),
        "pico_abs": pico_abs,
        "pico_a_pico": x.max() - x.min(),
        "fator_crista": pico_abs / rms,
    }


def tabela_por_janela(indice: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por janela (registro × sensor × eixo × janela) com as 7 características."""
    meta = ["registro_id", "papel", "classe", "F", "SV", "SP", "C", "R", "sessao",
            "sensor", "eixo", "janela_id", "inicio_s", "fim_s", "fs_Hz"]
    linhas = [{**linha[meta].to_dict(), **caracteristicas_tempo(x), **caracteristicas_opcionais(x, linha["fs_Hz"])}
              for linha, x in iterar_janelas(indice)]
    return pd.DataFrame(linhas)


def resumo_por_registro(tab: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio padrão (entre as janelas) de cada característica, por registro/sensor/eixo."""
    chaves = ["registro_id", "papel", "classe", "F", "SV", "sessao", "sensor", "eixo"]
    g = tab.groupby(chaves, sort=False)[CARACTERISTICAS + OPCIONAIS].agg(["mean", "std"])
    g.columns = [f"{c}_{'media_jan' if s == 'mean' else 'dp_jan'}" for c, s in g.columns]
    return g.reset_index()


def verificar_identidades(tab: pd.DataFrame) -> pd.DataFrame:
    """Erro relativo máximo de P = RMS² e RMS² = σ² + μ², por sensor/eixo."""
    e1 = np.abs(tab["potencia"] - tab["rms"] ** 2) / tab["potencia"]
    e2 = np.abs(tab["rms"] ** 2 - (tab["desvio"] ** 2 + tab["media"] ** 2)) / tab["rms"] ** 2
    frac_media = tab["media"] ** 2 / tab["rms"] ** 2
    d = tab.assign(erro_P_RMS2=e1, erro_RMS2_sigma2_mu2=e2, frac_media_na_potencia=frac_media)
    return (d.groupby(["sensor", "eixo"])
            .agg(n_janelas=("janela_id", "size"), erro_rel_max_P_RMS2=("erro_P_RMS2", "max"),
                 erro_rel_max_RMS2_sigma2_mu2=("erro_RMS2_sigma2_mu2", "max"),
                 frac_media_na_potencia_min=("frac_media_na_potencia", "min"),
                 frac_media_na_potencia_max=("frac_media_na_potencia", "max"))
            .reset_index())


def main() -> None:
    from . import plots

    indice = pd.read_csv(config.TABLES_DIR / "janelas.csv")
    tab = tabela_por_janela(indice)
    tab.to_csv(config.TABLES_DIR / "caract_tempo_janelas.csv", index=False)
    resumo = resumo_por_registro(tab)
    resumo.to_csv(config.TABLES_DIR / "caract_tempo_resumo.csv", index=False)
    ident = verificar_identidades(tab)
    ident.to_csv(config.TABLES_DIR / "identidades_tempo.csv", index=False)

    plots.fig_tempo_comparacao_acc(indice)
    plots.fig_tempo_imu_media(indice)
    plots.fig_boxplots_tempo(tab, "AccData", ("único",), "etapa5_boxplots_acc")
    plots.fig_boxplots_tempo(tab, "IMU", config.EIXOS_IMU, "etapa5_boxplots_imu")
    plots.fig_boxplots_tempo(tab, "AccData", ("único",), "etapa5_boxplots_acc_opcionais", caracs=OPCIONAIS)
    plots.fig_boxplots_tempo(tab, "IMU", config.EIXOS_IMU, "etapa5_boxplots_imu_opcionais", caracs=OPCIONAIS)

    print(ident.to_string(index=False))


if __name__ == "__main__":
    main()
