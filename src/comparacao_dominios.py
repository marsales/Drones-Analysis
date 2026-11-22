"""Comparação entre domínios, redundância e conjunto de características (requisito 3.4).

Uso:  python -m src.comparacao_dominios
Saídas (results/tables/):
    caracteristicas_finais.csv    uma linha por janela e canal (sensor/eixo), com registro_id, rótulos e TODAS as
                                  características do tempo e da frequência
    resumo_caracteristicas_piezo.csv  por característica (AccData, C1/SP2): separação, estabilidade, correlação c/ bateria
    correlacao_piezo.csv          matriz de Spearman entre características (janelas principais do AccData)
    conjunto_proposto.csv         conjunto proposto com família, critérios e métricas
Figuras: etapa9_correlacao_piezo, etapa9_achados.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .caracteristicas_tempo import CARACTERISTICAS, OPCIONAIS

CHAVE = ["registro_id", "sensor", "eixo", "janela_id"]
META = ["registro_id", "papel", "classe", "F", "SV", "SP", "C", "R", "sessao", "sensor", "eixo",
        "janela_id", "inicio_s", "fim_s", "fs_Hz"]
FREQ = ["f_dom", "mag_pico", "centroide", "entropia"]
# Ordem das características agrupadas por família (para a matriz de correlação).
ORDEM_PIEZO = ["media", "rms", "desvio", "potencia", "pico_abs", "pico_a_pico", "mag_pico",
               "P_B1", "P_B2", "P_B3", "P_B4",
               "fator_crista", "curtose",
               "pico_autocorr", "entropia",
               "centroide", "p_B1", "p_B2", "p_B3", "p_B4", "f_dom"]


def tabela_final() -> pd.DataFrame:
    tt = pd.read_csv(config.TABLES_DIR / "caract_tempo_janelas.csv")
    tf = pd.read_csv(config.TABLES_DIR / "caract_freq_janelas.csv")
    extra = [c for c in tf.columns if c not in tt.columns]
    t = tt.merge(tf[CHAVE + extra], on=CHAVE, how="inner")
    t.insert(t.columns.get_loc("classe") + 1, "rotulo_defeito", (t["F"] > 0).astype(int))
    cols = META[:3] + ["rotulo_defeito"] + META[3:] + CARACTERISTICAS + OPCIONAIS + \
        [c for c in t.columns if c in FREQ or c.startswith(("P_", "p_", "potencia_total"))]
    return t[[c for c in cols if c in t.columns]]


def resumo_piezo(t: pd.DataFrame) -> pd.DataFrame:
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv").set_index("registro_id")
    d = t[t.sensor == "AccData"]
    saud = config.SAUDAVEIS_PRINCIPAIS + config.SAUDAVEIS_CONTROLE
    m = d.groupby("registro_id")[ORDEM_PIEZO].mean()
    h, df = m.loc[saud], m.drop(saud)
    princ = m.loc[config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS]
    linhas = []
    for c in ORDEM_PIEZO:
        g = d.groupby("registro_id")[c]
        linhas.append({
            "caracteristica": c,
            "defeituosos_acima_saudaveis": int((df[c] > h[c].max()).sum()),
            "defeituosos_abaixo_saudaveis": int((df[c] < h[c].min()).sum()),
            "estabilidade_entre_dentro": float(g.mean().var() / g.var().mean()),
            "corr_bateria_registros": float(np.corrcoef(princ[c], inv.loc[princ.index, "bat_media"])[0, 1]),
            "no_conjunto_proposto": c in config.CONJUNTO_CLASSIFICACAO,
        })
    return pd.DataFrame(linhas)


def correlacao_piezo(t: pd.DataFrame) -> pd.DataFrame:
    d = t[(t.sensor == "AccData") & (t.papel == "principal")]
    return d[ORDEM_PIEZO].corr(method="spearman")


def conjunto(res: pd.DataFrame, cor: pd.DataFrame) -> pd.DataFrame:
    sel = list(config.CONJUNTO_CLASSIFICACAO)
    r = res.set_index("caracteristica").loc[sel].reset_index()
    r.insert(1, "familia", r["caracteristica"].map(config.CONJUNTO_CLASSIFICACAO))
    r["max_abs_rho_com_outras_do_conjunto"] = [
        float(cor.loc[c, [o for o in sel if o != c]].abs().max()) for c in sel]
    return r


def main() -> None:
    from . import plots_frequencia as pf
    T = config.TABLES_DIR
    t = tabela_final()
    t.to_csv(T / "caracteristicas_finais.csv", index=False)
    res = resumo_piezo(t)
    res.to_csv(T / "resumo_caracteristicas_piezo.csv", index=False)
    cor = correlacao_piezo(t)
    cor.to_csv(T / "correlacao_piezo.csv")
    cj = conjunto(res, cor)
    cj.to_csv(T / "conjunto_proposto.csv", index=False)
    pf.fig_correlacao(cor, list(config.CONJUNTO_CLASSIFICACAO))
    pf.fig_achados(t)
    print(f"caracteristicas_finais.csv: {len(t)} linhas × {t.shape[1]} colunas")
    print(cj.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
