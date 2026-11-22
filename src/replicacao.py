"""Replicação dos achados principais em outro grupo experimental.

Grupo principal: config.RECORTE_C (C1/SP2). Grupo de replicação: config.GRUPO_REPLICACAO (C3/SP2).
Mesmo processamento nos dois grupos (AccData, janelas de 2 s; espectro com Hann e média removida; mesmas bandas):
    principal: R1 (mesma sessão dos defeituosos) + 9 defeituosos F1–F3 × SV1–SV3
    controle:  R2, R3 (outra sessão)
C3 usa 0–20 s (duração do R1 e dos defeituosos de C3). C2 não é usado (saudáveis idênticos aos de C1).
Características replicadas: RMS, fator de crista, curtose, pico da autocorrelação (tempo) e potência em B3
(absoluta e relativa).

Uso:  python -m src.replicacao
Saídas: results/tables/replicacao_janelas.csv, replicacao_resumo.csv; figura etapa7_replicacao.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .caracteristicas_freq import caracteristicas_freq
from .caracteristicas_tempo import caracteristicas_opcionais, caracteristicas_tempo
from .janelamento import iterar_janelas, limites_janelas
from .leitura import carregar_mat, parse_nome

GRUPOS = {
    f"C{C}": {"principal": config.ids_principais(C), "controle": config.ids_controle(C)}
    for C in (config.RECORTE_C, config.GRUPO_REPLICACAO)
}
# Recorte do AccData por grupo [s]: C3 tem 20 s no R1 e nos defeituosos (usa-se 0–20 s em todos os registros de C3).
RECORTE_ACC_GRUPO = {f"C{config.RECORTE_C}": config.RECORTE_ACC_S, "C3": (0.0, 20.0)}


def indice_acc(grupo: str) -> pd.DataFrame:
    """Índice de janelas do AccData (mesmas regras de src/janelamento.py) para um grupo."""
    linhas = []
    for papel, ids in GRUPOS[grupo].items():
        for rid in ids:
            d = carregar_mat(config.DATASET_DIR / f"{rid}.mat")
            t = np.ravel(d["AccData"]["t"])
            cod = parse_nome(rid)
            for k, (i0, i1, ok) in enumerate(limites_janelas(t, config.FS_ACC, RECORTE_ACC_GRUPO.get(grupo, config.RECORTE_ACC_S),
                                                             config.JANELA_S, config.SOBREPOSICAO), start=1):
                if ok:
                    linhas.append({"grupo": grupo, "registro_id": rid, "papel": papel, "F": cod["F"], "SV": cod["SV"],
                                   "sessao": str(np.ravel(d["AccData"]["DATE"])[0]), "sensor": "AccData",
                                   "eixo": "único", "janela_id": k, "i_inicio": i0, "i_fim": i1,
                                   "fs_Hz": config.FS_ACC})
    return pd.DataFrame(linhas)


def tabela(grupo: str) -> pd.DataFrame:
    idx = indice_acc(grupo)
    out = []
    for linha, x in iterar_janelas(idx):
        tf = caracteristicas_tempo(x)
        op = caracteristicas_opcionais(x, config.FS_ACC)
        ff = caracteristicas_freq(x, config.FS_ACC, config.BANDAS_ACC, config.FAIXA_ESPECTRAL_ACC)
        out.append({**linha[["grupo", "registro_id", "papel", "F", "SV", "sessao", "janela_id"]].to_dict(),
                    "rms": tf["rms"], "fator_crista": tf["fator_crista"], **op,
                    "P_B3": ff["P_B3"], "p_B3": ff["p_B3"]})
    return pd.DataFrame(out)


CARACS = ["rms", "fator_crista", "curtose", "pico_autocorr", "P_B3", "p_B3"]


def resumo(tab: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for grupo, g in tab.groupby("grupo", sort=False):
        m = g.groupby(["registro_id", "papel", "F"], sort=False)[CARACS].mean().reset_index()
        saud = m[m.F == 0]
        r1 = m[(m.F == 0) & (m.papel == "principal")].iloc[0]
        dfe = m[m.F > 0]
        for c in CARACS:
            linhas.append({"grupo": grupo, "caracteristica": c, "R1": r1[c],
                           "saudaveis_min": saud[c].min(), "saudaveis_max": saud[c].max(),
                           "defeituosos_min": dfe[c].min(), "defeituosos_max": dfe[c].max(),
                           "n_def_acima_R1": int((dfe[c] > r1[c]).sum()),
                           "n_def_fora_faixa_saudaveis": int(((dfe[c] < saud[c].min()) | (dfe[c] > saud[c].max())).sum()),
                           "n_def_acima_de_todos_saudaveis": int((dfe[c] > saud[c].max()).sum()),
                           "n_def_abaixo_de_todos_saudaveis": int((dfe[c] < saud[c].min()).sum())})
    return pd.DataFrame(linhas)


def main() -> None:
    from . import plots_frequencia as pf
    tab = pd.concat([tabela(g) for g in GRUPOS], ignore_index=True)
    tab.to_csv(config.TABLES_DIR / "replicacao_janelas.csv", index=False)
    res = resumo(tab)
    res.to_csv(config.TABLES_DIR / "replicacao_resumo.csv", index=False)
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv").set_index("registro_id")
    pf.fig_replicacao(tab, GRUPOS, inv)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
