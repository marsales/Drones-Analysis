"""Classificação saudável × defeituoso com as características do piezo (2ª entrega, requisito 3.5).

Algoritmo: SVM com kernel RBF (config.SVM_PARAMS) dentro de um Pipeline StandardScaler -> SVC, de modo que a
padronização é ajustada só nas janelas de treino de cada divisão. Hiperparâmetros padrão, sem busca.

Modelos (mesmo algoritmo, mesma divisão, mesmo protocolo): A = tempo, B = frequência, C = tempo + frequência
(config.CONJUNTOS_FEATURES).

Protocolo:
1. Validação cruzada em C1 (36 registros) com 3 folds FIXOS, agrupados por registro (todas as janelas de um
   registro ficam no mesmo fold). Desenho equilibrado (quadrado latino):
       saudáveis:   fold = (R + SP) mod 3          -> por fold, 1 saudável de cada velocidade e um R1, R2, R3;
       defeituosos: fold = (F + SV + SP) mod 3     -> por fold, 3 defeituosos por velocidade e cada F e SV 3 vezes.
   Cada janela é testada exatamente uma vez; a matriz de confusão de cada modelo soma os 3 folds.
2. Teste externo em C3 (36 registros, 0–20 s): modelo treinado em todo C1.

Métricas (classe positiva = defeituoso, rótulo 1): acurácia, precisão, recall, F1 (exigidas) + acurácia
balanceada e especificidade (recall dos saudáveis). Calculadas por janela e por registro (classe da maioria
das janelas). Referência: classificador trivial "sempre defeituoso".

Uso:  python -m src.classificacao
Saídas: results/tables/entrega2_folds.csv, entrega2_predicoes.csv, entrega2_metricas.csv,
        entrega2_metricas_folds.csv; figuras entrega2_matrizes_confusao_{cv,externo}.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .plots import TEXTO, plt, salvar

ROTULOS = ["Saudável", "Defeituosa"]   # 0, 1
METRICAS = ["acuracia", "precisao", "recall", "f1", "acuracia_balanceada", "especificidade"]
NOMES_METRICAS = {"acuracia": "Acurácia", "precisao": "Precisão", "recall": "Recall", "f1": "F1-score",
                  "acuracia_balanceada": "Acurácia balanceada", "especificidade": "Especificidade"}
NOMES_AVALIACAO = {"cv": "validação cruzada em C1 (3 folds por registro)", "externo": "teste externo em C3 (treino: C1)"}


# ---------------------------------------------------------------------------
# Dados e divisão
# ---------------------------------------------------------------------------
def carregar() -> pd.DataFrame:
    tab = pd.read_csv(config.TABLES_DIR / "features_classificacao.csv")
    tab["R"] = tab["R"].astype("Int64")
    return tab


def fold_registro(F: int, SV: int, SP: int, R) -> int:
    """Fold (0, 1, 2) de um registro de C1 pelo desenho em quadrado latino (ver docstring do módulo)."""
    if F == 0:
        return (int(R) + SP) % config.N_FOLDS
    return (F + SV + SP) % config.N_FOLDS


def atribuir_folds(tab: pd.DataFrame) -> pd.DataFrame:
    """Tabela registro -> fold (só C1, conjunto de validação cruzada)."""
    reg = (tab[tab["conjunto_dados"] == "validacao_cruzada"]
           .drop_duplicates("registro_id")[["registro_id", "classe", "F", "SV", "SP", "R", "sessao"]].copy())
    reg["fold"] = [fold_registro(f, sv, sp, r) for f, sv, sp, r in zip(reg["F"], reg["SV"], reg["SP"], reg["R"])]
    return reg.reset_index(drop=True)


def verificar_divisao(treino: pd.DataFrame, teste: pd.DataFrame) -> None:
    """Falha se algum registro tiver janelas no treino e no teste ao mesmo tempo."""
    comuns = set(treino["registro_id"]) & set(teste["registro_id"])
    assert not comuns, f"registros em treino e teste ao mesmo tempo: {sorted(comuns)}"


def divisoes(tab: pd.DataFrame, folds: pd.DataFrame):
    """Gera (nome, treino, teste): os 3 folds da validação cruzada em C1 e o teste externo em C3."""
    c1 = tab[tab["conjunto_dados"] == "validacao_cruzada"].merge(folds[["registro_id", "fold"]], on="registro_id")
    for k in range(config.N_FOLDS):
        tr, te = c1[c1["fold"] != k], c1[c1["fold"] == k]
        verificar_divisao(tr, te)
        yield f"cv_fold{k}", tr, te
    c3 = tab[tab["conjunto_dados"] == "teste_externo"]
    verificar_divisao(c1, c3)
    yield "externo", c1, c3


# ---------------------------------------------------------------------------
# Modelo e métricas
# ---------------------------------------------------------------------------
def modelo() -> Pipeline:
    return Pipeline([("padronizacao", StandardScaler()),
                     ("svm", SVC(**config.SVM_PARAMS, random_state=config.RANDOM_STATE))])


def metricas(y: np.ndarray, yhat: np.ndarray) -> dict:
    """Métricas com classe positiva = defeituoso (1)."""
    return {"acuracia": accuracy_score(y, yhat),
            "precisao": precision_score(y, yhat, pos_label=1, zero_division=0),
            "recall": recall_score(y, yhat, pos_label=1, zero_division=0),
            "f1": f1_score(y, yhat, pos_label=1, zero_division=0),
            "acuracia_balanceada": balanced_accuracy_score(y, yhat),
            "especificidade": recall_score(y, yhat, pos_label=0, zero_division=0),
            "n": len(y)}


def treinar_e_prever(tab: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Predições por janela para cada modelo (A/B/C) e para a referência trivial, em cada divisão."""
    out = []
    meta = ["registro_id", "conjunto_dados", "classe", "rotulo", "F", "SV", "SP", "R", "sessao", "janela_id"]
    for nome_div, tr, te in divisoes(tab, folds):
        avaliacao = "externo" if nome_div == "externo" else "cv"
        for m, cols in config.CONJUNTOS_FEATURES.items():
            clf = modelo().fit(tr[cols].to_numpy(), tr["rotulo"].to_numpy())
            p = te[meta].copy()
            p["modelo"], p["avaliacao"], p["divisao"] = m, avaliacao, nome_div
            p["predito"] = clf.predict(te[cols].to_numpy())
            out.append(p)
        p = te[meta].copy()
        p["modelo"], p["avaliacao"], p["divisao"] = "trivial", avaliacao, nome_div
        p["predito"] = 1  # "sempre defeituoso"
        out.append(p)
    return pd.concat(out, ignore_index=True)


def por_registro(pred: pd.DataFrame) -> pd.DataFrame:
    """Uma predição por registro: classe da maioria das janelas (empate -> defeituoso)."""
    g = pred.groupby(["modelo", "avaliacao", "divisao", "registro_id", "classe", "rotulo", "F", "SV", "SP", "R"],
                     dropna=False)
    reg = g["predito"].mean().rename("fracao_janelas_defeituoso").reset_index()
    reg["predito"] = (reg["fracao_janelas_defeituoso"] >= 0.5).astype(int)
    return reg


def tabela_metricas(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(métricas agregadas, métricas por fold). Agregadas: sobre todas as janelas/registros testados;
    na validação cruzada, também média ± desvio entre os 3 folds."""
    reg = por_registro(pred)
    agreg, por_fold = [], []
    for nivel, dados in (("janela", pred), ("registro", reg)):
        for (m, av), g in dados.groupby(["modelo", "avaliacao"]):
            linha = {"modelo": m, "avaliacao": av, "nivel": nivel,
                     **metricas(g["rotulo"].to_numpy(), g["predito"].to_numpy())}
            if av == "cv":
                f = pd.DataFrame([{**metricas(gf["rotulo"].to_numpy(), gf["predito"].to_numpy()), "divisao": d}
                                  for d, gf in g.groupby("divisao")])
                for c in METRICAS:
                    linha[f"{c}_media_folds"] = f[c].mean()
                    linha[f"{c}_desvio_folds"] = f[c].std(ddof=1)
                f.insert(0, "nivel", nivel)
                f.insert(0, "modelo", m)
                por_fold.append(f)
            agreg.append(linha)
    return pd.DataFrame(agreg), pd.concat(por_fold, ignore_index=True)


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def figura_matrizes(pred: pd.DataFrame, avaliacao: str) -> None:
    """Matrizes de confusão (janelas) dos modelos A, B e C lado a lado; cor = fração da linha (classe real)."""
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3), constrained_layout=True)
    for ax, m in zip(axs, config.CONJUNTOS_FEATURES):
        g = pred[(pred["modelo"] == m) & (pred["avaliacao"] == avaliacao)]
        cm = confusion_matrix(g["rotulo"], g["predito"], labels=[0, 1])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * frac[i, j]:.1f}%)", ha="center", va="center", fontsize=9,
                        color="white" if frac[i, j] > 0.6 else TEXTO)
        mt = metricas(g["rotulo"].to_numpy(), g["predito"].to_numpy())
        ax.set_title(f"Modelo {config.NOMES_CONJUNTOS[m]}\nacurácia {mt['acuracia']:.2f} · F1 {mt['f1']:.2f} · "
                     f"acur. bal. {mt['acuracia_balanceada']:.2f}", fontsize=8)
        ax.set_xticks([0, 1], ROTULOS)
        ax.set_yticks([0, 1], ROTULOS)
        ax.set_xlabel("Classe predita")
        ax.set_ylabel("Classe real")
        ax.grid(False)
    fig.suptitle(f"Matrizes de confusão por janela — SVM RBF, {NOMES_AVALIACAO[avaliacao]}. "
                 f"Classe positiva: Defeituosa. Cor = fração de cada linha", fontsize=9)
    salvar(fig, f"entrega2_matrizes_confusao_{avaliacao}")


# ---------------------------------------------------------------------------
def main() -> None:
    tab = carregar()
    folds = atribuir_folds(tab)
    pred = treinar_e_prever(tab, folds)
    met, met_folds = tabela_metricas(pred)

    folds.to_csv(config.TABLES_DIR / "entrega2_folds.csv", index=False)
    pred.to_csv(config.TABLES_DIR / "entrega2_predicoes.csv", index=False)
    met.to_csv(config.TABLES_DIR / "entrega2_metricas.csv", index=False)
    met_folds.to_csv(config.TABLES_DIR / "entrega2_metricas_folds.csv", index=False)
    for av in ("cv", "externo"):
        figura_matrizes(pred, av)

    print("Composição dos folds (registros):")
    print(folds.groupby(["fold", "classe"]).size().unstack().to_string())
    print("Divisões verificadas: nenhum registro em treino e teste ao mesmo tempo.")
    cols = ["modelo", "avaliacao", "nivel", "n"] + METRICAS
    print(met[cols].sort_values(["avaliacao", "nivel", "modelo"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
