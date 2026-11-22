"""Investigação adicional (requisito 3.6):

    "A velocidade de operação (SP1 → SP2 → SP3) altera as frequências e a intensidade da vibração,
     e altera a diferença entre hélices saudáveis e defeituosas?"

Dados: piezo (AccData), grupo config.RECORTE_C (C1): R1 + 9 defeituosos (sessão principal) em SP1, SP2 e
SP3; R2 e R3 (outra sessão) de cada SP como controles. Mesmo processamento da análise principal (recorte do AccData,
janelas de 2 s, Hann, média removida).

Como a frequência principal f1 muda com a velocidade, as bandas são definidas em MÚLTIPLOS de f1
(bandas de "ordem"), equivalentes às bandas B1–B4 usadas em SP2 (f1 ≈ 100 Hz):
    O1: 0 – 1,5·f1   O2: 1,5·f1 – 4,5·f1   O3: 4,5·f1 – 7,5·f1   O4: 7,5·f1 – 5000 Hz
f1 de cada registro = maior pico do espectro médio na faixa de busca do respectivo SP.

Uso:  python -m src.investigacao_velocidade
Saídas: results/tables/velocidade_janelas.csv, velocidade_registros.csv, velocidade_resumo.csv;
        figuras etapa8_*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .caracteristicas_tempo import caracteristicas_opcionais, caracteristicas_tempo
from .espectro import espectro_magnitude, potencia_banda, psd
from .janelamento import limites_janelas
from .leitura import carregar_mat, parse_nome

GRUPO = config.RECORTE_C
SPS = (1, 2, 3)
# Busca de f1 em cada SP: (faixa [Hz], ordem do harmônico procurado). Em SP1 o pico em f1 (~56 Hz) é fraco e
# fica ao lado de uma linha fixa em 60 Hz (que não acompanha a rotação); por isso f1 = (pico em 100–120 Hz)/2.
BUSCA_F1_HZ = {1: ((88.0, 118.0), 2), 2: ((85.0, 115.0), 1), 3: ((120.0, 150.0), 1)}
ORDENS = {"O1": (0.0, 1.5), "O2": (1.5, 4.5), "O3": (4.5, 7.5), "O4": (7.5, None)}


def registros(sp: int) -> dict:
    return {"principal": [f"F0_SV0_SP{sp}_C{GRUPO}_R1"] + [f"F{f}_SV{s}_SP{sp}_C{GRUPO}" for f in (1, 2, 3) for s in (1, 2, 3)],
            "controle": [f"F0_SV0_SP{sp}_C{GRUPO}_R2", f"F0_SV0_SP{sp}_C{GRUPO}_R3"]}


def janelas_acc(rid: str):
    d = carregar_mat(config.DATASET_DIR / f"{rid}.mat")
    a = np.ravel(d["AccData"]["Vib_Data"]).astype(float)
    t = np.ravel(d["AccData"]["t"])
    for k, (i0, i1, ok) in enumerate(limites_janelas(t, config.FS_ACC, config.RECORTE_ACC_S,
                                                     config.JANELA_S, config.SOBREPOSICAO), start=1):
        if ok:
            yield k, a[i0:i1]


def analisar() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv").set_index("registro_id")
    jan, reg, espectros = [], [], {}
    fs = config.FS_ACC
    for sp in SPS:
        for papel, ids in registros(sp).items():
            for rid in ids:
                X = list(janelas_acc(rid))
                f, _ = espectro_magnitude(X[0][1], fs)
                A = np.mean([espectro_magnitude(x, fs)[1] for _, x in X], axis=0)
                espectros[rid] = (f, A)
                (lo, hi), ordem = BUSCA_F1_HZ[sp]
                m = (f >= lo) & (f <= hi)
                f1 = float(f[m][np.argmax(A[m])]) / ordem
                cod = parse_nome(rid)
                for k, x in X:
                    _, S = psd(x, fs)
                    tot = potencia_banda(f, S, 0, fs / 2 + 1)
                    row = {"registro_id": rid, "SP": sp, "papel": papel, "F": cod["F"], "SV": cod["SV"],
                           "janela_id": k, "f1_Hz": f1, "rms": caracteristicas_tempo(x)["rms"],
                           "fator_crista": caracteristicas_tempo(x)["fator_crista"],
                           "pico_autocorr": caracteristicas_opcionais(x, fs)["pico_autocorr"]}
                    for nome, (a_, b_) in ORDENS.items():
                        f_hi = fs / 2 + 1 if b_ is None else b_ * f1
                        p = potencia_banda(f, S, a_ * f1, f_hi)
                        row[f"P_{nome}"] = p
                        row[f"p_{nome}"] = p / tot
                    jan.append(row)
                reg.append({"registro_id": rid, "SP": sp, "papel": papel, "F": cod["F"], "SV": cod["SV"],
                            "sessao": inv.loc[rid, "acc_DATE"], "bateria_V": inv.loc[rid, "bat_media"], "f1_Hz": f1})
    jan = pd.DataFrame(jan)
    reg = pd.DataFrame(reg)
    medias = jan.groupby("registro_id")[["rms", "fator_crista", "pico_autocorr"]
                                        + [c for c in jan.columns if c.startswith(("P_", "p_"))]].mean()
    reg = reg.join(medias, on="registro_id")
    return jan, reg, espectros


def resumo(reg: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for sp, g in reg.groupby("SP"):
        saud = g[g.F == 0]
        dfe = g[(g.F > 0)]
        p = g[g.papel == "principal"]
        r_bat = np.corrcoef(p.f1_Hz, p.bateria_V)[0, 1]
        for c in ["rms", "fator_crista", "pico_autocorr", "P_O1", "P_O2", "P_O3", "P_O4", "p_O3"]:
            linhas.append({"SP": sp, "f1_mediana_Hz": float(g.f1_Hz.median()),
                           "f1_min_Hz": float(g.f1_Hz.min()), "f1_max_Hz": float(g.f1_Hz.max()),
                           "r_f1_bateria_principais": r_bat, "caracteristica": c,
                           "saudaveis_min": saud[c].min(), "saudaveis_max": saud[c].max(),
                           "defeituosos_min": dfe[c].min(), "defeituosos_max": dfe[c].max(),
                           "n_def_acima_de_todos_saudaveis": int((dfe[c] > saud[c].max()).sum()),
                           "n_def_abaixo_de_todos_saudaveis": int((dfe[c] < saud[c].min()).sum())})
    return pd.DataFrame(linhas)


def main() -> None:
    from . import plots_frequencia as pf
    jan, reg, esp = analisar()
    T = config.TABLES_DIR
    jan.to_csv(T / "velocidade_janelas.csv", index=False)
    reg.to_csv(T / "velocidade_registros.csv", index=False)
    res = resumo(reg)
    res.to_csv(T / "velocidade_resumo.csv", index=False)
    pf.fig_velocidade_espectros(esp, reg)
    pf.fig_velocidade_f1_rms(reg)
    pf.fig_velocidade_separacao(jan, reg)
    print(reg.groupby("SP")[["f1_Hz", "rms", "bateria_V"]].agg(["min", "median", "max"]).round(3).to_string())
    print(res[res.caracteristica.isin(["rms", "fator_crista", "pico_autocorr", "P_O3"])]
          [["SP", "caracteristica", "n_def_acima_de_todos_saudaveis", "n_def_abaixo_de_todos_saudaveis"]].to_string(index=False))


if __name__ == "__main__":
    main()
