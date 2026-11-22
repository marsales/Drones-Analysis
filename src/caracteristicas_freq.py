"""Características no domínio da frequência, por janela (requisito 3.3.3).

Calculadas sobre o espectro de cada janela (média removida, Hann; ver src/espectro.py), na faixa
F = config.FAIXA_ESPECTRAL_* (espectro inteiro: piezo 0–5000 Hz, IMU 0–500 Hz):

    frequência dominante   f_dom = f_k que maximiza A[k] em F                       [Hz]
    magnitude do pico      A_dom = A[k] em f_dom (amplitude, ganho coerente)         [u]
    potência na banda Bi   P_Bi  = Σ_{f_k ∈ Bi} S[k]·Δf                              [u²]
    potência relativa      p_Bi  = P_Bi / Σ_{f_k ∈ F} S[k]·Δf                        [–]
    centroide espectral    f_c   = Σ f_k·S[k] / Σ S[k]          (soma em F)          [Hz]
    entropia espectral     H     = −Σ q_k·log2(q_k) / log2(K),  q_k = S[k]/Σ S[k]    [–], 0 ≤ H ≤ 1
                                   (K = nº de bins em F; H = 1: potência espalhada igualmente;
                                    H → 0: potência concentrada num único bin)

Uso:  python -m src.caracteristicas_freq
Saídas: results/tables/caract_freq_janelas.csv, caract_freq_resumo.csv; figuras etapa6b_*.

u = unidade do sinal: u.a. no piezo (calibração não informada); m/s² na IMU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .espectro import espectro_magnitude, psd
from .janelamento import iterar_janelas


def _mascara(f, lo, hi, fs):
    """Bins em [lo, hi); se hi é Nyquist, inclui o último bin."""
    return (f >= lo) & ((f < hi) | (hi >= fs / 2) & (f <= hi))


def caracteristicas_freq(x: np.ndarray, fs: float, bandas: dict, faixa: tuple) -> dict:
    """Características espectrais de uma janela x (unidade do sinal) amostrada a fs [Hz]."""
    f, A = espectro_magnitude(x, fs)
    _, S = psd(x, fs)
    df = f[1] - f[0]
    mF = _mascara(f, *faixa, fs) & (f > 0)
    k = np.argmax(A[mF])
    SF = S[mF]
    total = SF.sum() * df
    q = SF / SF.sum()
    q = q[q > 0]
    out = {
        "f_dom": float(f[mF][k]),
        "mag_pico": float(A[mF][k]),
        "centroide": float(np.sum(f[mF] * SF) / SF.sum()),
        "entropia": float(-np.sum(q * np.log2(q)) / np.log2(mF.sum())),
        "potencia_total_espectral": float(total),
    }
    for nome, (lo, hi) in bandas.items():
        p = float(S[_mascara(f, lo, hi, fs)].sum() * df)
        out[f"P_{nome}"] = p
        out[f"p_{nome}"] = p / total
    return out


def tabela_por_janela(indice: pd.DataFrame) -> pd.DataFrame:
    meta = ["registro_id", "papel", "classe", "F", "SV", "SP", "C", "R", "sessao",
            "sensor", "eixo", "janela_id", "inicio_s", "fim_s", "fs_Hz"]
    linhas = []
    for linha, x in iterar_janelas(indice):
        if linha["sensor"] == "AccData":
            bandas, faixa = config.BANDAS_ACC, config.FAIXA_ESPECTRAL_ACC
        else:
            bandas, faixa = config.BANDAS_IMU, config.FAIXA_ESPECTRAL_IMU
        linhas.append({**linha[meta].to_dict(), **caracteristicas_freq(x, linha["fs_Hz"], bandas, faixa)})
    return pd.DataFrame(linhas)


def resumo_por_registro(tab: pd.DataFrame) -> pd.DataFrame:
    chaves = ["registro_id", "papel", "classe", "F", "SV", "sessao", "sensor", "eixo"]
    cols = [c for c in tab.columns if c in ("f_dom", "mag_pico", "centroide", "entropia")
            or c.startswith(("P_", "p_"))]
    g = tab.groupby(chaves, sort=False)[cols].agg(["mean", "std"])
    g.columns = [f"{c}_{'media_jan' if s == 'mean' else 'dp_jan'}" for c, s in g.columns]
    return g.reset_index()


def verificar_coerencia_tempo(tab: pd.DataFrame) -> pd.DataFrame:
    """Σ das potências das bandas (cobrem o espectro inteiro) × σ² do domínio do tempo."""
    tempo = pd.read_csv(config.TABLES_DIR / "caract_tempo_janelas.csv")
    m = tab.merge(tempo[["registro_id", "sensor", "eixo", "janela_id", "desvio"]],
                  on=["registro_id", "sensor", "eixo", "janela_id"])
    soma = m[[c for c in m.columns if c.startswith("P_")]].sum(axis=1)
    m["razao_soma_bandas_sigma2"] = soma / m["desvio"] ** 2
    return m.groupby(["sensor", "eixo"])["razao_soma_bandas_sigma2"].describe()[["50%", "min", "max"]]


def main() -> None:
    from . import plots_frequencia as pf

    indice = pd.read_csv(config.TABLES_DIR / "janelas.csv")
    tab = tabela_por_janela(indice)
    tab.to_csv(config.TABLES_DIR / "caract_freq_janelas.csv", index=False)
    resumo = resumo_por_registro(tab)
    resumo.to_csv(config.TABLES_DIR / "caract_freq_resumo.csv", index=False)
    coer = verificar_coerencia_tempo(tab)
    coer.to_csv(config.TABLES_DIR / "coerencia_bandas_tempo.csv")

    pf.fig_boxplots_freq(tab, "AccData", ("único",), ["f_dom", "mag_pico", "centroide", "entropia"],
                         "etapa6b_boxplots_acc_gerais")
    pf.fig_boxplots_freq(tab, "AccData", ("único",), [f"P_{b}" for b in config.BANDAS_ACC],
                         "etapa6b_boxplots_acc_bandas_abs")
    pf.fig_boxplots_freq(tab, "AccData", ("único",), [f"p_{b}" for b in config.BANDAS_ACC],
                         "etapa6b_boxplots_acc_bandas_rel")
    pf.fig_boxplots_freq(tab, "IMU", config.EIXOS_IMU,
                         ["mag_pico", "centroide", "entropia"] + [f"p_{b}" for b in config.BANDAS_IMU],
                         "etapa6b_boxplots_imu")
    print(coer.round(4).to_string())


if __name__ == "__main__":
    main()
