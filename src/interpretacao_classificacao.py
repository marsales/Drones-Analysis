"""Interpretação dos modelos A/B/C (2ª entrega, requisito 3.5.6).

1. Acerto por subgrupo: por velocidade × classe e, nos saudáveis, por repetição (R1 = mesma sessão dos
   defeituosos; R2, R3 = outra sessão). Mostra onde os modelos acertam e se dependem da sessão.
2. Separação univariada: AUC de cada característica, por velocidade, em C1 e em C3 (AUC = probabilidade de uma
   janela defeituosa ter valor maior que uma saudável; 0,5 = não separa; < 0,5 = defeituosos têm valores menores).
   Mostra se a direção da diferença se mantém entre velocidades e entre grupos.
3. Importância por permutação (modelo C, cada fold da validação cruzada): queda da acurácia balanceada no
   fold de teste quando uma característica é embaralhada (o modelo é treinado só no treino do fold).

Uso:  python -m src.interpretacao_classificacao   (depois de python -m src.classificacao)
Saídas: results/tables/entrega2_acerto_subgrupos.csv, entrega2_auc_por_velocidade.csv,
        entrega2_importancia_permutacao.csv; figuras entrega2_acerto_subgrupos, entrega2_auc_por_velocidade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from . import config
from .classificacao import atribuir_folds, carregar, divisoes, modelo
from .plots import TEXTO, plt, salvar

MODELOS = list(config.CONJUNTOS_FEATURES)
NOMES_DADOS = {"cv": "Validação cruzada em C1", "externo": "Teste externo em C3"}


def acerto_subgrupos(pred: pd.DataFrame) -> pd.DataFrame:
    """Fração de janelas classificadas corretamente por subgrupo, modelo e avaliação."""
    p = pred[pred["modelo"].isin(MODELOS)].copy()
    p["acerto"] = p["predito"] == p["rotulo"]
    p["subgrupo"] = "SP" + p["SP"].astype(str) + " — " + p["classe"]
    a = p.groupby(["avaliacao", "subgrupo", "modelo"])["acerto"].mean()
    s = p[p["classe"] == "saudável"].copy()
    s["subgrupo"] = np.where(s["R"] == 1, "saudável R1 (mesma sessão dos defeituosos)",
                             "saudável R2, R3 (outra sessão)")
    b = s.groupby(["avaliacao", "subgrupo", "modelo"])["acerto"].mean()
    return pd.concat([a, b]).rename("fracao_acerto").reset_index()


def figura_acerto(ac: pd.DataFrame) -> None:
    ordem = [f"SP{sp} — {c}" for sp in (1, 2, 3) for c in ("saudável", "defeituoso")] + \
            ["saudável R1 (mesma sessão dos defeituosos)", "saudável R2, R3 (outra sessão)"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), constrained_layout=True)
    for ax, av in zip(axs, ("cv", "externo")):
        m = ac[ac["avaliacao"] == av].pivot(index="subgrupo", columns="modelo", values="fracao_acerto")
        m = m.reindex(index=ordem, columns=MODELOS)
        im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else TEXTO)
        ax.axhline(5.5, color="white", lw=3)
        ax.set_xticks(range(len(MODELOS)), [config.NOMES_CONJUNTOS[c].replace(" — ", "\n") for c in MODELOS],
                      fontsize=7)
        ax.set_yticks(range(len(ordem)), ordem if av == "cv" else [""] * len(ordem))
        ax.set_title(NOMES_DADOS[av], fontsize=9)
        ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label="Fração de janelas classificadas corretamente")
    fig.suptitle("Acerto por subgrupo — SVM RBF (piezo). Em cada linha, só janelas daquele subgrupo", fontsize=9)
    salvar(fig, "entrega2_acerto_subgrupos")


def auc_por_velocidade(tab: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    feats = config.CONJUNTOS_FEATURES["C"]
    for (cj, sp), g in tab.groupby(["conjunto_dados", "SP"]):
        for f in feats:
            linhas.append({"conjunto_dados": cj, "SP": sp, "caracteristica": f,
                           "auc": roc_auc_score(g["rotulo"], g[f])})
    return pd.DataFrame(linhas)


def figura_auc(auc: pd.DataFrame) -> None:
    feats = config.CONJUNTOS_FEATURES["C"]
    cols = [(cj, sp) for cj in ("validacao_cruzada", "teste_externo") for sp in (1, 2, 3)]
    m = auc.pivot(index="caracteristica", columns=["conjunto_dados", "SP"], values="auc").reindex(index=feats,
                                                                                                    columns=cols)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v - 0.5) > 0.3 else TEXTO)
    ax.axvline(2.5, color="white", lw=3)
    ax.set_xticks(range(len(cols)), [f"{'C1' if cj == 'validacao_cruzada' else 'C3'} SP{sp}" for cj, sp in cols])
    ax.set_yticks(range(len(feats)), feats)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="AUC (0,5 = não separa)")
    ax.set_title("Separação de cada característica por velocidade (janelas). AUC > 0,5: defeituosos com valores "
                 "maiores;\n< 0,5: menores. Vermelho e azul trocando entre colunas = direção da diferença muda",
                 fontsize=8)
    salvar(fig, "entrega2_auc_por_velocidade")


def importancia_permutacao(tab: pd.DataFrame, n_repeticoes: int = 20) -> pd.DataFrame:
    folds = atribuir_folds(tab)
    linhas = []
    for nome, tr, te in divisoes(tab, folds):
        if nome == "externo":
            continue
        for m in MODELOS:
            cols = config.CONJUNTOS_FEATURES[m]
            clf = modelo().fit(tr[cols].to_numpy(), tr["rotulo"].to_numpy())
            r = permutation_importance(clf, te[cols].to_numpy(), te["rotulo"].to_numpy(),
                                       scoring="balanced_accuracy", n_repeats=n_repeticoes,
                                       random_state=config.RANDOM_STATE)
            for f, mu in zip(cols, r.importances_mean):
                linhas.append({"modelo": m, "divisao": nome, "caracteristica": f, "queda_acuracia_balanceada": mu})
    d = pd.DataFrame(linhas)
    return (d.groupby(["modelo", "caracteristica"])["queda_acuracia_balanceada"]
            .agg(media="mean", desvio="std").reset_index().sort_values(["modelo", "media"], ascending=[True, False]))


def main() -> None:
    tab = carregar()
    pred = pd.read_csv(config.TABLES_DIR / "entrega2_predicoes.csv")
    pred["R"] = pred["R"].astype("Int64")
    ac = acerto_subgrupos(pred)
    ac.to_csv(config.TABLES_DIR / "entrega2_acerto_subgrupos.csv", index=False)
    figura_acerto(ac)
    auc = auc_por_velocidade(tab)
    auc.to_csv(config.TABLES_DIR / "entrega2_auc_por_velocidade.csv", index=False)
    figura_auc(auc)
    imp = importancia_permutacao(tab)
    imp.to_csv(config.TABLES_DIR / "entrega2_importancia_permutacao.csv", index=False)

    print(ac.pivot_table(index=["avaliacao", "subgrupo"], columns="modelo", values="fracao_acerto").round(2).to_string())
    print(auc.pivot(index="caracteristica", columns=["conjunto_dados", "SP"], values="auc").round(2).to_string())
    print(imp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
