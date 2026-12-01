"""Tabela de características para a classificação (2ª entrega, requisito 3.5.1).

Uma linha por janela do piezo (AccData) com: todas as características da 1ª entrega (tempo e frequência),
o rótulo da classe e o ID do registro de origem.

Registros:
- C1, SP1–SP3 (36 registros, 0–60 s, 30 janelas cada): validação cruzada dos modelos A/B/C;
- C3, SP1–SP3 (36 registros, 0–20 s, 10 janelas cada): teste externo.

O processamento é exatamente o da 1ª entrega: janelas de config.JANELA_S sem sobreposição
(src/janelamento.limites_janelas), características de src/caracteristicas_tempo e src/caracteristicas_freq
com config.BANDAS_ACC e config.FAIXA_ESPECTRAL_ACC. Só o recorte de C3 difere (0–20 s, como em src/replicacao.py).

Uso:  python -m src.tabela_classificacao
Saídas: results/tables/features_classificacao.csv, entrega2_contagem_janelas.csv,
        entrega2_consistencia_entrega1.csv, entrega2_correlacao_features.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .caracteristicas_freq import caracteristicas_freq
from .caracteristicas_tempo import CARACTERISTICAS, OPCIONAIS, caracteristicas_opcionais, caracteristicas_tempo
from .janelamento import iterar_janelas, limites_janelas
from .leitura import carregar_mat, escalar, parse_nome

CONJUNTO_DADOS = {config.GRUPO_CLASSIFICACAO: "validacao_cruzada", config.GRUPO_TESTE_EXTERNO: "teste_externo"}
META = ["registro_id", "conjunto_dados", "classe", "rotulo", "F", "SV", "SP", "C", "R", "sessao",
        "bateria_media_V", "janela_id", "inicio_s", "fim_s"]


def indice(C: int) -> pd.DataFrame:
    """Índice de janelas do AccData dos registros de classificação de um grupo."""
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv").set_index("registro_id")
    recorte = config.RECORTE_ACC_GRUPO[C]
    linhas = []
    for rid in config.ids_classificacao(C):
        d = carregar_mat(config.DATASET_DIR / f"{rid}.mat")
        t = np.ravel(d["AccData"]["t"])
        cod = parse_nome(rid)
        base = {"registro_id": rid, "conjunto_dados": CONJUNTO_DADOS[C],
                "classe": "saudável" if cod["F"] == 0 else "defeituoso", "rotulo": int(cod["F"] > 0),
                "F": cod["F"], "SV": cod["SV"], "SP": cod["SP"], "C": cod["C"], "R": cod["R"],
                "sessao": escalar(d["AccData"]["DATE"]), "bateria_media_V": inv.loc[rid, "bat_media"]}
        for k, (i0, i1, ok) in enumerate(limites_janelas(t, config.FS_ACC, recorte, config.JANELA_S,
                                                         config.SOBREPOSICAO), start=1):
            if ok:
                linhas.append({**base, "janela_id": k, "inicio_s": round(float(t[i0]), 6),
                               "fim_s": round(float(t[i1 - 1]) + 1 / config.FS_ACC, 6),
                               "sensor": "AccData", "eixo": "único", "i_inicio": i0, "i_fim": i1})
    df = pd.DataFrame(linhas)
    df["R"] = df["R"].astype("Int64")  # vazio para defeituosos (sem repetição)
    return df


def tabela() -> pd.DataFrame:
    """Características de todas as janelas (C1 e C3)."""
    idx = pd.concat([indice(config.GRUPO_CLASSIFICACAO), indice(config.GRUPO_TESTE_EXTERNO)], ignore_index=True)
    out = []
    for linha, x in iterar_janelas(idx):
        out.append({**linha[META].to_dict(), **caracteristicas_tempo(x),
                    **caracteristicas_opcionais(x, config.FS_ACC),
                    **caracteristicas_freq(x, config.FS_ACC, config.BANDAS_ACC, config.FAIXA_ESPECTRAL_ACC)})
    tab = pd.DataFrame(out)
    tab["R"] = tab["R"].astype("Int64")
    return tab


def colunas_caracteristicas(tab: pd.DataFrame) -> list[str]:
    return [c for c in tab.columns if c not in META]


def contagem(tab: pd.DataFrame) -> pd.DataFrame:
    """Janelas e registros por conjunto de dados, velocidade e classe."""
    return (tab.groupby(["conjunto_dados", "SP", "classe"])
            .agg(registros=("registro_id", "nunique"), janelas=("janela_id", "size"))
            .reset_index())


def validar(tab: pd.DataFrame) -> list[str]:
    """Verificações: NaN/inf, janelas por registro, ausência de C2 e de vetores de características repetidos."""
    msgs = []
    feats = colunas_caracteristicas(tab)
    n_bad = int((~np.isfinite(tab[feats].to_numpy(dtype=float))).sum())
    msgs.append(f"valores NaN/inf nas características: {n_bad}")
    por_reg = tab.groupby(["conjunto_dados", "registro_id"]).size()
    for cj, s in por_reg.groupby(level=0):
        msgs.append(f"{cj}: {s.size} registros; janelas por registro: {sorted(set(s))}")
    msgs.append(f"registros de C2 incluídos: {int((tab['C'] == 2).sum())}")
    dup = tab.duplicated(subset=feats, keep=False)
    msgs.append(f"janelas com vetor de características idêntico a outra janela: {int(dup.sum())}")
    return msgs


def consistencia_entrega1(tab: pd.DataFrame) -> pd.DataFrame:
    """Compara com as tabelas da 1ª entrega (C1/SP2 em caracteristicas_finais.csv; C3/SP2 em replicacao_janelas.csv).

    Deve dar diferença ~0: confirma que o pipeline é o mesmo."""
    linhas = []
    ref1 = pd.read_csv(config.TABLES_DIR / "caracteristicas_finais.csv")
    ref1 = ref1[ref1["sensor"] == "AccData"]
    ref3 = pd.read_csv(config.TABLES_DIR / "replicacao_janelas.csv")
    ref3 = ref3[ref3["grupo"] == "C3"]
    for nome, ref in (("C1/SP2 × caracteristicas_finais.csv", ref1), ("C3/SP2 × replicacao_janelas.csv", ref3)):
        m = tab.merge(ref, on=["registro_id", "janela_id"], suffixes=("", "_ref"))
        for c in colunas_caracteristicas(tab):
            if f"{c}_ref" in m:
                dif = np.abs(m[c] - m[f"{c}_ref"]) / np.maximum(np.abs(m[f"{c}_ref"]), 1e-30)
                linhas.append({"comparacao": nome, "caracteristica": c, "janelas": len(m),
                               "dif_relativa_max": float(dif.max())})
    return pd.DataFrame(linhas)


def correlacoes(tab: pd.DataFrame) -> pd.DataFrame:
    """Spearman entre as características candidatas em C1 (todas as velocidades), por janela e por registro."""
    cand = CARACTERISTICAS + OPCIONAIS + ["f_dom", "mag_pico", "centroide", "entropia",
                                          "P_B1", "P_B2", "P_B3", "P_B4", "p_B1", "p_B2", "p_B3", "p_B4"]
    c1 = tab[tab["conjunto_dados"] == "validacao_cruzada"]
    out = []
    for nivel, dados in (("janela", c1[cand]), ("registro", c1.groupby("registro_id")[cand].mean())):
        rho = dados.corr(method="spearman")
        for i, a in enumerate(cand):
            for b in cand[i + 1:]:
                out.append({"nivel": nivel, "a": a, "b": b, "rho_spearman": rho.loc[a, b],
                            "ambas_no_conjunto": a in config.CONJUNTOS_FEATURES["C"]
                            and b in config.CONJUNTOS_FEATURES["C"]})
    return pd.DataFrame(out)


def main() -> None:
    tab = tabela()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(config.TABLES_DIR / "features_classificacao.csv", index=False)
    cont = contagem(tab)
    cont.to_csv(config.TABLES_DIR / "entrega2_contagem_janelas.csv", index=False)
    cons = consistencia_entrega1(tab)
    cons.to_csv(config.TABLES_DIR / "entrega2_consistencia_entrega1.csv", index=False)
    corr = correlacoes(tab)
    corr.to_csv(config.TABLES_DIR / "entrega2_correlacao_features.csv", index=False)

    print(f"{len(tab)} janelas, {tab['registro_id'].nunique()} registros, {len(colunas_caracteristicas(tab))} características")
    print(cont.to_string(index=False))
    for m in validar(tab):
        print("-", m)
    print(cons.groupby("comparacao")[["janelas", "dif_relativa_max"]].max().to_string())
    sel = corr[corr["ambas_no_conjunto"]].pivot(index=["a", "b"], columns="nivel", values="rho_spearman")
    print("Spearman entre as 6 características selecionadas (C1, SP1–SP3):")
    print(sel.round(2).to_string())


if __name__ == "__main__":
    main()
