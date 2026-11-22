"""Figuras do projeto (estilo único para notebook e relatório).

Convenções:
- cor = condição da hélice (F0 azul, F1 laranja, F2 verde-água, F3 amarelo); saudáveis
  de outra sessão (controle) em cinza tracejado;
- eixos sempre com grandeza e unidade; piezo (AccData) em u.a. (calibração não informada); IMU em m/s² (premissa apoiada pela gravidade no eixo Z);
- cada figura é salva em PNG (notebook) e PDF (relatório) em results/figures/.
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from . import config  # noqa: E402
from .leitura import parse_nome  # noqa: E402

# Paleta categórica (ordem fixa) — validada para até 4 séries adjacentes.
COR_F = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a", 3: "#eda100"}
COR_CONTROLE = "#8a8984"
COR_SINAL = "#c9c8c2"
COR_EIXO = {"X": "#2a78d6", "Y": "#eb6834", "Z": "#1baf7a"}
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
GRADE = "#e4e3df"
UNID_PIEZO = "u.a."        # unidade do arquivo: calibração do piezo não informada
POT_PIEZO = "u.a.²"
UNID_IMU = "m/s²"          # premissa: eixo Z da IMU com média ≈ 9,7 (gravidade)
POT_IMU = "(m/s²)²"


def unid(sensor: str) -> str:
    return UNID_PIEZO if sensor == "AccData" else UNID_IMU


def unid_pot(sensor: str) -> str:
    return POT_PIEZO if sensor == "AccData" else POT_IMU


def unidade_caracteristica(c: str, sensor: str) -> str:
    """Unidade de uma característica temporal para o sensor (u.a. no piezo; m/s² na IMU)."""
    from .caracteristicas_tempo import UNIDADES
    u = UNIDADES[c]
    return u.replace("(m/s²)²", unid_pot(sensor)).replace("m/s²", unid(sensor))

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#a3a29c", "axes.labelcolor": TEXTO, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "legend.fontsize": 7,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 8,
})


def rotulo(registro_id: str) -> str:
    """Rótulo legível: 'F2/SV1 — trinca' ou 'F0 R1 — saudável'."""
    c = parse_nome(registro_id)
    if c["F"] == 0:
        return f"F0 R{c['R']} — saudável"
    return f"F{c['F']}/SV{c['SV']} — {config.TIPO_FALHA[c['F']]}"


def cor(registro_id: str) -> str:
    return COR_CONTROLE if registro_id in config.SAUDAVEIS_CONTROLE else COR_F[parse_nome(registro_id)["F"]]


_PONTO_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")


def _virgula(s: str) -> str:
    return _PONTO_DECIMAL.sub(",", s)


def _virgula_decimal(fig) -> None:
    """Troca o ponto decimal por vírgula (padrão brasileiro) em todos os textos e rótulos de eixo da figura."""
    fig.canvas.draw()
    for ax in fig.axes:
        lims = ax.get_xlim(), ax.get_ylim()
        for eixo in (ax.xaxis, ax.yaxis):
            for menor in (False, True):
                locs = eixo.get_minorticklocs() if menor else eixo.get_majorticklocs()
                fmt = eixo.get_minor_formatter() if menor else eixo.get_major_formatter()
                fmt.set_locs(locs)
                rot = [_virgula(fmt(v, i)) for i, v in enumerate(locs)]
                eixo.set_ticks(locs, rot, minor=menor)
        ax.set_xlim(lims[0])
        ax.set_ylim(lims[1])
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and _PONTO_DECIMAL.search(s):
            t.set_text(_virgula(s))


def salvar(fig, nome: str) -> None:
    """Salva PNG e PDF em results/figures/ (números com vírgula decimal)."""
    _virgula_decimal(fig)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        # metadata sem data de criação -> arquivos idênticos a cada execução (sem diffs falsos no Git)
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(config.FIGURES_DIR / f"{nome}.{ext}", dpi=150, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def _grade_registros():
    """Ordem dos 12 painéis: linha 1 = saudáveis (R1, R2, R3); linhas 2–4 = F1, F2, F3 × SV1–SV3."""
    return [config.SAUDAVEIS_PRINCIPAIS + config.SAUDAVEIS_CONTROLE] + [
        [f"F{f}_SV{sv}_SP{config.RECORTE_SP}_C{config.RECORTE_C}" for sv in (1, 2, 3)] for f in (1, 2, 3)]


def fig_acc_completo(dados: dict) -> None:
    """AccData completo de cada registro + RMS móvel; trecho usado sombreado."""
    from .validacao import rms_movel

    fig, axs = plt.subplots(4, 3, figsize=(10, 8), sharey=True)
    lim = max(np.abs(a - a.mean()).max() for a, _ in dados.values())
    for linha, ids in zip(axs, _grade_registros()):
        for ax, rid in zip(linha, ids):
            a = dados[rid][0]
            t = np.arange(len(a)) / config.FS_ACC
            ax.plot(t[::5], a[::5], color=COR_SINAL, lw=0.3, rasterized=True)
            tr, r = rms_movel(a - a.mean(), config.FS_ACC, config.RMS_MOVEL_S)
            ax.plot(tr, r, color=cor(rid), lw=1.5, ls="--" if rid in config.SAUDAVEIS_CONTROLE else "-")
            ax.axvspan(*config.RECORTE_ACC_S, color=cor(rid), alpha=0.07, lw=0)
            ax.set_xlim(0, t[-1])
            ax.set_ylim(-lim, lim)
            ax.set_title(f"{rid}\n{rotulo(rid)}", color=TEXTO)
            ax.set_xlabel("Tempo [s]")
        linha[0].set_ylabel(f"Aceleração [{UNID_PIEZO}]")
    fig.suptitle(f"AccData (piezo, fs = 10 kHz), {config.ROTULO_RECORTE} — sinal completo (cinza) e RMS móvel de "
                 f"{config.RMS_MOVEL_S:g} s (cor). Faixa sombreada: trecho analisado "
                 f"{config.RECORTE_ACC_S[0]:g}–{config.RECORTE_ACC_S[1]:g} s", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa3_acc_sinais_completos")


def fig_imu_rms_movel(dados: dict, regime) -> None:
    """RMS móvel da aceleração dinâmica da IMU por eixo; marca partida/regime/parada."""
    from .validacao import rms_movel

    reg = regime.set_index("registro_id")
    fig, axs = plt.subplots(4, 3, figsize=(10, 8), sharey=True)
    for linha, ids in zip(axs, _grade_registros()):
        for ax, rid in zip(linha, ids):
            y = dados[rid][1]
            ref = np.median(y[:, : config.FS_IMU], axis=1, keepdims=True)
            for i, eixo in enumerate(config.EIXOS_IMU):
                tr, r = rms_movel(y[i] - ref[i], config.FS_IMU, config.RMS_MOVEL_S)
                ax.plot(tr, r, color=COR_EIXO[eixo], lw=1, label=f"Eixo {eixo}")
            ax.axvspan(*config.RECORTE_IMU_S, color="#000000", alpha=0.06, lw=0)
            for col, ls in (("regime_s", ":"), ("parada_s", ":")):
                ax.axvline(reg.loc[rid, col], color=TEXTO_2, lw=0.8, ls=ls)
            ax.set_xlim(0, y.shape[1] / config.FS_IMU)
            ax.set_title(f"{rid}\n{rotulo(rid)}", color=TEXTO)
            ax.set_xlabel("Tempo [s]")
        linha[0].set_ylabel(f"RMS móvel [{UNID_IMU}]")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"IMU (fs = 1 kHz), {config.ROTULO_RECORTE} — RMS móvel de "
                 f"{config.RMS_MOVEL_S:g} s da aceleração dinâmica por eixo. Linhas pontilhadas: "
                 "entrada em regime e início da parada; faixa sombreada: trecho analisado "
                 f"{config.RECORTE_IMU_S[0]:g}–{config.RECORTE_IMU_S[1]:g} s", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa3_imu_rms_movel")


def fig_avaliacao_janela(jan) -> None:
    """Compromisso do tamanho de janela (registros principais): variação do RMS entre
    janelas e estabilidade do maior pico, por sensor."""
    principais = config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS
    jan = jan[jan.registro_id.isin(principais)]
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True)
    metricas = (("cv_rms", "CV do RMS entre janelas [–]"),
                ("estab_fdom", "Fração de janelas com o maior\npico na frequência típica [–]"))
    for i, sensor in enumerate(("AccData", "IMU-Z")):
        d = jan[jan.sensor == sensor]
        for j, (col, nome) in enumerate(metricas):
            ax = axs[i, j]
            for rid, g in d.groupby("registro_id"):
                ax.plot(g.janela_s, g[col], color=cor(rid), lw=0.8, alpha=0.5, marker="o", ms=3)
            med = d.groupby("janela_s")[col].median()
            ax.plot(med.index, med.values, color=TEXTO, lw=2, marker="o", ms=5, label="mediana")
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1, 2, 4], ["0,5", "1", "2", "4"])
            ax.set_ylabel(nome)
            ax.set_title(f"{sensor} — " + ("Δf = 1/T: 2; 1; 0,5; 0,25 Hz" if j else "estacionariedade da amplitude"))
            if i == 1:
                ax.set_xlabel("Duração da janela T [s]")
    axs[0, 0].legend(frameon=False)
    fig.suptitle(f"Escolha do tamanho de janela — 10 registros principais {config.ROTULO_RECORTE} (linhas finas, cor = condição F)",
                 fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa3_avaliacao_janela")


# ---------------------------------------------------------------------------
# Domínio do tempo
# ---------------------------------------------------------------------------
ORDEM_REGISTROS = (config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS + config.SAUDAVEIS_CONTROLE)
COMPARACAO_TEMPO = [config.SAUDAVEIS_PRINCIPAIS[0]] + [f"F{f}_SV3_SP{config.RECORTE_SP}_C{config.RECORTE_C}" for f in (1, 2, 3)]


def rotulo_curto(registro_id: str) -> str:
    c = parse_nome(registro_id)
    return f"R{c['R']}" if c["F"] == 0 else f"F{c['F']}\nSV{c['SV']}"


def _janela(indice, rid, sensor, eixo, janela_id):
    from .janelamento import iterar_janelas
    sel = indice[(indice.registro_id == rid) & (indice.sensor == sensor)
                 & (indice.eixo == eixo) & (indice.janela_id == janela_id)]
    linha, x = next(iterar_janelas(sel))
    t = linha.inicio_s + np.arange(len(x)) / linha.fs_Hz
    return t, x


def fig_tempo_comparacao_acc(indice, janela_id: int = 5, zoom_s: float = 0.05) -> None:
    """Aceleração × tempo (AccData): saudável R1 × um defeituoso de cada tipo (SV3),
    mesma janela e mesma escala; coluna da direita = zoom nos primeiros `zoom_s` segundos."""
    dados = {rid: _janela(indice, rid, "AccData", "único", janela_id) for rid in COMPARACAO_TEMPO}
    lim = max(np.abs(x).max() for _, x in dados.values()) * 1.05
    fig, axs = plt.subplots(len(COMPARACAO_TEMPO), 2, figsize=(10, 7), sharey=True,
                            gridspec_kw={"width_ratios": [3, 2]})
    for (ax1, ax2), rid in zip(axs, COMPARACAO_TEMPO):
        t, x = dados[rid]
        c = cor(rid)
        ax1.plot(t, x, color=c, lw=0.3, rasterized=True)
        m = t < t[0] + zoom_s
        ax2.plot(t[m] * 1e3, x[m], color=c, lw=0.8)
        rms = np.sqrt(np.mean(x**2))
        ax1.text(0.01, 0.97, f"RMS = {rms:.4f} {UNID_PIEZO}   pico abs. = {np.abs(x).max():.3f} {UNID_PIEZO}",
                 transform=ax1.transAxes, va="top", fontsize=7, color=TEXTO_2)
        ax1.set_title(f"{rid} — {rotulo(rid)}", loc="left")
        ax2.set_title(f"zoom: {zoom_s*1e3:g} ms iniciais", loc="left")
        ax1.set_ylim(-lim, lim)
        ax1.set_xlim(t[0], t[-1] + 1 / config.FS_ACC)
        ax2.set_xlim(t[0] * 1e3, (t[0] + zoom_s) * 1e3)
        ax1.set_ylabel(f"Aceleração [{UNID_PIEZO}]")
    axs[-1, 0].set_xlabel("Tempo [s]")
    axs[-1, 1].set_xlabel("Tempo [ms]")
    t0 = dados[COMPARACAO_TEMPO[0]][0][0]
    fig.suptitle(f"AccData (piezo, fs = 10 kHz), {config.ROTULO_RECORTE}, janela {janela_id} ({t0:g}–{t0 + config.JANELA_S:g} s): "
                 "saudável × defeituosos (SV3), mesma escala", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa5_tempo_saudavel_vs_defeituoso_acc")


def fig_tempo_imu_media(indice, janela_id: int = 5) -> None:
    """Efeito da componente média: IMU de R1, eixos X e Z (gravidade), com μ, RMS e σ."""
    rid = config.SAUDAVEIS_PRINCIPAIS[0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, eixo in zip(axs, ("X", "Z")):
        t, x = _janela(indice, rid, "IMU", eixo, janela_id)
        mu, rms, sd = x.mean(), np.sqrt(np.mean(x**2)), x.std()
        ax.plot(t, x, color=COR_EIXO[eixo], lw=0.5)
        ax.axhline(mu, color=TEXTO, lw=1.2, ls="--", label=f"média μ = {mu:.2f}")
        ax.axhline(rms, color=TEXTO_2, lw=1.2, ls=":", label=f"RMS = {rms:.2f}")
        ax.set_title(f"IMU eixo {eixo} — {rid}: μ = {mu:.2f}, RMS = {rms:.2f}, σ = {sd:.2f} {UNID_IMU}",
                     loc="left")
        ax.set_xlabel("Tempo [s]")
        ax.set_ylabel(f"Aceleração [{UNID_IMU}]")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    fig.suptitle("Efeito da componente média: no eixo Z a gravidade (μ ≈ 9,7 m/s²) domina o RMS; "
                 "σ (\"RMS dinâmico\") mede só a vibração", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa5_tempo_imu_componente_media")


def fig_boxplots_tempo(tab, sensor: str, eixos, nome: str,
                       caracs=("rms", "desvio", "pico_abs", "fator_crista")) -> None:
    """Boxplots por registro (todas as janelas de cada registro) das características pedidas em 3.2.3.

    Ordem: R1, F1–F3 × SV1–SV3 (sessão 29-set) | R2, R3 (controle, 12-nov, cinza)."""
    from .caracteristicas_tempo import NOMES, UNIDADES
    ids = ORDEM_REGISTROS
    pos = list(range(1, 11)) + [12, 13]
    fig, axs = plt.subplots(len(eixos), len(caracs), figsize=(3.1 * len(caracs), 2.6 * len(eixos) + 0.6),
                            squeeze=False)
    for i, eixo in enumerate(eixos):
        d = tab[(tab.sensor == sensor) & (tab.eixo == eixo)]
        for j, c in enumerate(caracs):
            ax = axs[i, j]
            vals = [d.loc[d.registro_id == rid, c].values for rid in ids]
            bp = ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True, showfliers=True,
                            medianprops={"color": TEXTO, "lw": 1.2},
                            flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": TEXTO_2})
            for k, rid in enumerate(ids):
                cc = cor(rid)
                bp["boxes"][k].set(facecolor=cc, alpha=0.45, edgecolor=cc)
                for w in bp["whiskers"][2 * k:2 * k + 2] + bp["caps"][2 * k:2 * k + 2]:
                    w.set(color=cc)
            ax.axvline(11, color=GRADE, lw=1)
            ax.set_xticks(pos, [rotulo_curto(r) for r in ids], fontsize=6)
            un = unidade_caracteristica(c, sensor)
            ax.set_ylabel(f"{NOMES[c]} [{un}]" if un != "–" else f"{NOMES[c]} [–]")
            titulo = f"{sensor}" + ("" if eixo == "único" else f" — eixo {eixo}")
            ax.set_title(f"{titulo}: {NOMES[c]}", loc="left")
    from matplotlib.patches import Patch
    leg = [Patch(facecolor=COR_F[f], alpha=0.45, edgecolor=COR_F[f], label=lab) for f, lab in
           ((0, f"F0 saudável (R1, {config.SESSAO_PRINCIPAL})"), (1, "F1 corte de borda"), (2, "F2 trinca"),
            (3, "F3 desbalanceamento (furos)"))]
    leg.append(Patch(facecolor=COR_CONTROLE, alpha=0.45, edgecolor=COR_CONTROLE,
                     label=f"F0 saudável — controle (R2, R3; {config.SESSAO_CONTROLE})"))
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"{sensor}, {config.ROTULO_RECORTE} — características temporais por registro "
                 f"({config.N_JANELAS} janelas de {config.JANELA_S:g} s cada)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    salvar(fig, nome)
