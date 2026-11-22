"""Figuras do domínio da frequência, resolução/aliasing, investigação e comparação. Estilo de src/plots.py."""

from __future__ import annotations

import numpy as np

from . import config
from .plots import (COR_CONTROLE, COR_EIXO, COR_F, GRADE, TEXTO, TEXTO_2, POT_PIEZO, UNID_IMU, UNID_PIEZO, unid, unid_pot, cor, plt,
                    rotulo, rotulo_curto, salvar)

ESTILO_SV = {1: dict(lw=0.8, alpha=0.55), 2: dict(lw=0.8, alpha=0.8), 3: dict(lw=1.0, alpha=1.0)}
LS_SV = {1: ":", 2: "--", 3: "-"}


def registros_todos():
    return config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS + config.SAUDAVEIS_CONTROLE


def fig_validacao_fft() -> None:
    """Senoide sintética (A0 = 0,02 u.a., fs = 10 kHz, T = 2 s) sobre um bin e entre bins."""
    from .espectro import espectro_magnitude
    fs, T, A0 = config.FS_ACC, config.JANELA_S, 0.02
    t = np.arange(int(fs * T)) / fs
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, f0, tit in ((axs[0], 100.0, "sobre um bin (100,00 Hz)"),
                        (axs[1], 100.25, "entre dois bins (100,25 Hz)")):
        f, A = espectro_magnitude(A0 * np.sin(2 * np.pi * f0 * t), fs)
        m = (f >= 96) & (f <= 104)
        ax.stem(f[m], A[m] * 1e3, linefmt="#2a78d6", markerfmt="o", basefmt=" ")
        ax.axhline(A0 * 1e3, color=TEXTO_2, ls="--", lw=1, label="amplitude real A0 = 20×10⁻³ u.a.")
        ax.axvline(f0, color="#e34948", lw=1, ls=":", label=f"frequência real {f0:g} Hz")
        ax.set_title(f"Senoide {tit}: pico = {A.max()*1e3:.2f}×10⁻³ u.a. ({(A.max()/A0-1)*100:+.1f} %)",
                     loc="left")
        ax.set_xlabel("Frequência [Hz]  (bins a cada Δf = 0,5 Hz)")
        ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    axs[0].set_ylabel("Amplitude [×10⁻³ u.a.]")
    fig.suptitle("Validação da normalização: espectro de magnitude com Hann e correção de ganho coerente "
                 "(fs = 10 kHz, N = 20 000)", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa6_validacao_fft")


def _plot_espectros(ax, esp, sensor, eixo, F, xlim):
    for rid in config.SAUDAVEIS_CONTROLE:
        d = esp[(rid, sensor, eixo)]
        ax.semilogy(d["f"], d["A"].mean(0), color=COR_CONTROLE, lw=0.6, alpha=0.6)
    d = esp[(config.SAUDAVEIS_PRINCIPAIS[0], sensor, eixo)]
    ax.semilogy(d["f"], d["A"].mean(0), color=COR_F[0], lw=0.9)
    for sv in (1, 2, 3):
        d = esp[(f"F{F}_SV{sv}_SP{config.RECORTE_SP}_C{config.RECORTE_C}", sensor, eixo)]
        ax.semilogy(d["f"], d["A"].mean(0), color=COR_F[F], ls=LS_SV[sv], **ESTILO_SV[sv])
    ax.set_xlim(*xlim)


def _legenda_espectros(fig):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COR_F[0], lw=1, label=f"F0 R1 saudável ({config.SESSAO_PRINCIPAL})"),
         Line2D([], [], color=COR_CONTROLE, lw=1, label=f"F0 R2, R3 controle ({config.SESSAO_CONTROLE})")]
    h += [Line2D([], [], color=TEXTO_2, ls=LS_SV[sv], lw=1, label=f"SV{sv}") for sv in (1, 2, 3)]
    h += [Line2D([], [], color=COR_F[F], lw=2, label=f"F{F} {config.TIPO_FALHA[F]}") for F in (1, 2, 3)]
    fig.legend(handles=h, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=7)


def fig_espectros_acc(esp) -> None:
    fig, axs = plt.subplots(3, 2, figsize=(12, 8.5), gridspec_kw={"width_ratios": [3, 2]})
    for i, F in enumerate((1, 2, 3)):
        _plot_espectros(axs[i, 0], esp, "AccData", "único", F, (0, 1000))
        _plot_espectros(axs[i, 1], esp, "AccData", "único", F, (0, 5000))
        axs[i, 0].set_title(f"F{F}: {config.TIPO_FALHA[F]} × saudáveis — 0 a 1000 Hz", loc="left")
        axs[i, 1].set_title("visão completa 0 a 5000 Hz", loc="left")
        for ax in axs[i]:
            ax.set_ylabel(f"Amplitude [{UNID_PIEZO}]")
        axs[i, 0].xaxis.set_major_locator(plt.MultipleLocator(100))
    for ax in axs[-1]:
        ax.set_xlabel("Frequência [Hz]")
    _legenda_espectros(fig)
    fig.suptitle(f"AccData (piezo), {config.ROTULO_RECORTE} — espectro de magnitude médio das {config.N_JANELAS} janelas de 2 s "
                 "(Hann, média removida; fs = 10 kHz, Δf = 0,5 Hz), escala log", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    salvar(fig, "etapa6_espectros_acc")


def fig_espectros_imu(esp) -> None:
    fig, axs = plt.subplots(3, 3, figsize=(13, 8.5), sharex=True)
    for i, eixo in enumerate(config.EIXOS_IMU):
        for j, F in enumerate((1, 2, 3)):
            ax = axs[i, j]
            _plot_espectros(ax, esp, "IMU", eixo, F, (0, 500))
            ax.set_title(f"Eixo {eixo} — F{F}: {config.TIPO_FALHA[F]} × saudáveis", loc="left")
            ax.xaxis.set_major_locator(plt.MultipleLocator(100))
        axs[i, 0].set_ylabel(f"Amplitude [{UNID_IMU}]")
    for ax in axs[-1]:
        ax.set_xlabel("Frequência [Hz]")
    _legenda_espectros(fig)
    fig.suptitle(f"IMU, {config.ROTULO_RECORTE} — espectro de magnitude médio das {config.N_JANELAS} janelas de 2 s "
                 "(Hann, média removida; fs = 1 kHz, Δf = 0,5 Hz, Nyquist = 500 Hz), escala log", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    salvar(fig, "etapa6_espectros_imu")


def fig_f1_bateria(f1) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for _, r in f1.iterrows():
        c = COR_CONTROLE if r.papel == "controle" else COR_F[r.F]
        ax.plot(r.bateria_V, r.f1_piezo_Hz, "o", ms=7, color=c, mec="white", mew=1)
        ax.annotate(rotulo_curto(r.registro_id).replace("\n", "/"), (r.bateria_V, r.f1_piezo_Hz),
                    xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=TEXTO_2)
    p = f1[f1.papel == "principal"]
    k = np.sum(p.f1_piezo_Hz * p.bateria_V) / np.sum(p.bateria_V**2)
    v = np.linspace(f1.bateria_V.min() - 0.05, f1.bateria_V.max() + 0.05, 10)
    ax.plot(v, k * v, color=TEXTO_2, lw=1, ls="--", label=f"f₁ = {k:.2f} Hz/V × V (ajuste, principais)")
    r = np.corrcoef(p.f1_piezo_Hz, p.bateria_V)[0, 1]
    ax.set_title(f"Pico de ~100 Hz × tensão média da bateria (r = {r:.2f}, 10 principais)", loc="left")
    ax.set_xlabel("Tensão média da bateria [V]")
    ax.set_ylabel("Frequência do pico de ~100 Hz [Hz]\n(piezo, espectro médio, Δf = 0,5 Hz)")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    salvar(fig, "etapa6_f1_vs_bateria")


def fig_aliasing_imu(esp, f1) -> None:
    """(a) IMU Z 360–440 Hz: harmônico próprio 4·f1 × alias previsto 1000 − 6·f1.
    (b) Posição prevista do alias e do 4º harmônico em função de f1, com o pico observado."""
    ids = [config.SAUDAVEIS_PRINCIPAIS[0], f"F2_SV1_SP{config.RECORTE_SP}_C{config.RECORTE_C}", f"F3_SV3_SP{config.RECORTE_SP}_C{config.RECORTE_C}"]
    f1 = f1.set_index("registro_id")
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4), gridspec_kw={"width_ratios": [3, 2]})
    ax = axs[0]
    for k, rid in enumerate(ids):
        d = esp[(rid, "IMU", "Z")]
        a = d["A"].mean(0)
        m = (d["f"] >= 360) & (d["f"] <= 440)
        off = 10.0 ** (k * 1.3)
        ax.semilogy(d["f"][m], a[m] * off, color=cor(rid), lw=1,
                    label=f"{rotulo(rid)} (f₁ = {f1.loc[rid, 'f1_imu_Hz']:.1f} Hz)")
        ymax = a[m].max() * off
        for fx, c in ((4 * f1.loc[rid, "f1_imu_Hz"], TEXTO), (config.FS_IMU - 6 * f1.loc[rid, "f1_imu_Hz"], "#e34948")):
            ax.annotate("", (fx, ymax * 1.15), (fx, ymax * 4), arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    ax.set_ylim(top=ax.get_ylim()[1] * 6)
    ax.set_xlabel("Frequência [Hz]")
    ax.set_ylabel(f"Amplitude [{UNID_IMU}] (curvas deslocadas)")
    ax.set_yticks([])
    ax.set_title("IMU eixo Z, 360–440 Hz. Seta preta: 4·f₁ (harmônico real); seta vermelha: 1000 − 6·f₁ (alias)",
                 loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax = axs[1]
    x = np.linspace(96.5, 102, 10)
    ax.plot(x, 1000 - 6 * x, color="#e34948", lw=1.2, label="alias previsto 1000 − 6·f₁")
    ax.plot(x, 4 * x, color=TEXTO, lw=1.2, ls="--", label="harmônico real 4·f₁")
    for rid in registros_todos():
        d = esp[(rid, "IMU", "Z")]
        a = d["A"].mean(0)
        fa_ = config.FS_IMU - 6 * f1.loc[rid, "f1_imu_Hz"]
        m = (d["f"] >= fa_ - 1.5) & (d["f"] <= fa_ + 1.5)
        ax.plot(f1.loc[rid, "f1_imu_Hz"], d["f"][m][np.argmax(a[m])], "o", ms=6, color=cor(rid), mec="white")
    ax.set_xlabel("f₁ medido na IMU [Hz]")
    ax.set_ylabel("Frequência na IMU [Hz]")
    ax.set_title("Pico observado (pontos, 12 registros) segue a reta do alias:\n"
                 "quando f₁ cai, o pico sobe", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5)
    fig.suptitle("Aliasing na IMU (fs = 1 kHz, Nyquist = 500 Hz): o 6º harmônico (~580–610 Hz no piezo) "
                 "reaparece espelhado em 1000 − 6·f₁", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa6_aliasing_imu")


def fig_fdom_janelas(fdom, f1) -> None:
    d = fdom[fdom.sensor == "AccData"]
    ids = registros_todos()
    pos = {rid: p for rid, p in zip(ids, list(range(1, 11)) + [12, 13])}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rng = np.random.default_rng(0)
    for rid, g in d.groupby("registro_id"):
        x = pos[rid] + rng.uniform(-0.18, 0.18, len(g))
        ax.plot(x, g.f_dom_Hz, "o", ms=4.5, color=cor(rid), mec="white", mew=0.6)
    for k in range(1, 7):
        ax.axhline(k * 100, color=GRADE, lw=0.8, zorder=0)
        ax.text(13.6, k * 100, f"≈{k}·f₁", va="center", fontsize=6.5, color=TEXTO_2)
    ax.axvline(11, color=GRADE, lw=1)
    ax.set_xticks(list(pos.values()), [rotulo_curto(r) for r in ids], fontsize=6.5)
    ax.set_xlim(0.4, 14.2)
    ax.set_ylabel("Frequência dominante [Hz]")
    ax.set_title(f"AccData — frequência do maior pico em cada janela de 2 s ({config.FAIXA_ESPECTRAL_ACC[0]:g}–{config.FAIXA_ESPECTRAL_ACC[1]:g} Hz): "
                 "salta entre harmônicos de f₁ ≈ 100 Hz", loc="left")
    fig.tight_layout()
    salvar(fig, "etapa6_fdom_janelas")


def fig_bandas_proposta(esp) -> None:
    """Espectro médio geométrico de TODOS os 12 registros com as fronteiras propostas e as regulares de referência."""
    ids = registros_todos()
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5))
    for ax, sensor, eixos, bandas, guia, xlim in (
            (axs[0], "AccData", ("único",), config.BANDAS_ACC, config.BANDAS_REFERENCIA_ACC, (0, 2000)),
            (axs[1], "IMU", config.EIXOS_IMU, config.BANDAS_IMU, config.BANDAS_REFERENCIA_IMU, (0, 500))):
        for eixo in eixos:
            f = esp[(ids[0], sensor, eixo)]["f"]
            G = np.exp(np.mean([np.log(esp[(r, sensor, eixo)]["A"].mean(0)) for r in ids], axis=0))
            c = TEXTO if sensor == "AccData" else COR_EIXO[eixo]
            ax.semilogy(f, G, color=c, lw=0.8, label=None if sensor == "AccData" else f"eixo {eixo}")
        for nome, (a, b) in bandas.items():
            ax.axvline(a, color="#2a78d6", lw=1.4)
            ax.text((a + min(b, xlim[1])) / 2, 1.02, nome, transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8, color="#2a78d6")
        for a, b in guia.values():
            for v in (a, b):
                ax.axvline(v, color="#e34948", lw=1, ls=":")
        ax.set_xlim(*xlim)
        ax.set_ylabel(f"Amplitude [{unid(sensor)}]\n(média geométrica, 12 registros)")
        ax.set_title(f"{sensor}: fronteiras propostas (azul, contínuo) × fronteiras regulares de referência (vermelho, pontilhado)",
                     loc="left", pad=14)
        ax.xaxis.set_major_locator(plt.MultipleLocator(50 if sensor == "IMU" else 250))
    axs[1].legend(frameon=False, fontsize=7, loc="upper right")
    axs[1].set_xlabel("Frequência [Hz]")
    fig.tight_layout()
    salvar(fig, "etapa6_bandas_proposta")


def fig_faixa_espectral() -> None:
    """Por que a faixa das características espectrais importa:
    (a) acima de ~2 kHz o espectro é plano (sem picos) e seu nível cresce com SP;
    (b) nos 12 registros de SP2 esse nível é praticamente igual;
    (c, d) centroide e entropia calculados em 0–2000 Hz × 0–5000 Hz."""
    from .espectro import espectro_magnitude, psd
    from .leitura import carregar_mat
    from .janelamento import iterar_janelas
    import pandas as pd

    def espectro_medio(rid):
        a = np.ravel(carregar_mat(config.DATASET_DIR / f"{rid}.mat")["AccData"]["Vib_Data"])
        n = int(config.JANELA_S * config.FS_ACC)
        As = [espectro_magnitude(a[k * n:(k + 1) * n], config.FS_ACC) for k in range(10)]
        return As[0][0], np.mean([x[1] for x in As], axis=0)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axs[0, 0]
    for sp, c in ((1, "#9fc5f0"), (2, "#2a78d6"), (3, "#0d3b73")):
        f, A = espectro_medio(f"F0_SV0_SP{sp}_C{config.RECORTE_C}_R1")
        ax.semilogy(f, A, color=c, lw=0.6, label=f"SP{sp}")
    ax.axhline(1.3e-6, color="#e34948", ls="--", lw=1, label="ruído mínimo do sensor (quantização)")
    ax.axvspan(2000, 5000, color=GRADE, alpha=0.5, lw=0)
    ax.set_xlim(0, 5000)
    ax.set_title(f"(a) Saudável F0 R1 de C{config.RECORTE_C} em 3 velocidades: acima de 2 kHz (cinza)\n"
                 "o espectro é plano, sem picos, e sobe com a velocidade", loc="left")
    ax.set_xlabel("Frequência [Hz]")
    ax.set_ylabel(f"Amplitude [{UNID_PIEZO}]")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    ax = axs[0, 1]
    for rid in registros_todos():
        f, A = espectro_medio(rid)
        ax.semilogy(f, A, color=cor(rid), lw=0.5, alpha=0.8)
    ax.axvspan(2000, 5000, color=GRADE, alpha=0.5, lw=0)
    ax.set_xlim(0, 5000)
    ax.set_title(f"(b) Os 12 registros de {config.ROTULO_RECORTE} (cor = condição): acima de 2 kHz\n"
                 "as curvas se sobrepõem — o nível é o mesmo em todas as condições", loc="left")
    ax.set_xlabel("Frequência [Hz]")
    ax.set_ylabel(f"Amplitude [{UNID_PIEZO}]")

    idx = pd.read_csv(config.TABLES_DIR / "janelas.csv")
    idx = idx[idx.sensor == "AccData"]
    linhas = []
    for l, x in iterar_janelas(idx):
        f, S = psd(x, config.FS_ACC)
        for nome, hi in (("0–2000 Hz", 2000.0), ("0–5000 Hz", 5000.1)):
            m = f < hi
            p_ = S[m] / S[m].sum()
            linhas.append({"rid": l.registro_id, "faixa": nome,
                           "centroide": float((f[m] * p_).sum()),
                           "entropia": float(-(p_ * np.log2(p_)).sum() / np.log2(m.sum()))})
    d = pd.DataFrame(linhas).groupby(["rid", "faixa"], sort=False).mean().reset_index()
    ids = registros_todos()
    pos = {rid: p_ for rid, p_ in zip(ids, list(range(1, 11)) + [12, 13])}
    for ax, col, nome, un in ((axs[1, 0], "centroide", "(c) Centroide espectral", " [Hz]"),
                              (axs[1, 1], "entropia", "(d) Entropia espectral normalizada", " [–]")):
        for faixa, mk, ls in (("0–2000 Hz", "o", "-"), ("0–5000 Hz", "s", "--")):
            g = d[d.faixa == faixa].set_index("rid").loc[ids]
            ax.plot([pos[r] for r in ids], g[col], color=TEXTO_2, lw=0.8, ls=ls, zorder=1)
            for r in ids:
                ax.plot(pos[r], g.loc[r, col], mk, ms=6, color=cor(r), mec="white", zorder=2)
            razao = g[col].max() / g[col].min()
            ax.plot([], [], mk, ls=ls, color=TEXTO_2, label=f"faixa {faixa} (maior/menor = {razao:.2f}×)")
        ax.axvline(11, color=GRADE, lw=1)
        ax.set_xticks(list(pos.values()), [rotulo_curto(r) for r in ids], fontsize=6.5)
        ax.set_ylabel(nome.split(") ")[1] + un)
        ax.set_title(nome + f": média das {config.N_JANELAS} janelas por registro", loc="left")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("AccData (piezo) — efeito de incluir 2–5 kHz no cálculo do centroide e da entropia", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa6_faixa_espectral")


# ---------------------------------------------------------------------------
# Características espectrais por janela
# ---------------------------------------------------------------------------
def nome_unid_freq(c: str, sensor: str) -> tuple[str, str]:
    """Nome legível e unidade de uma coluna de característica espectral."""
    bandas = config.BANDAS_ACC if sensor == "AccData" else config.BANDAS_IMU
    fixos = {"f_dom": ("Frequência dominante", "Hz"), "mag_pico": ("Magnitude do pico dominante", unid(sensor)),
             "centroide": ("Centroide espectral", "Hz"), "entropia": ("Entropia espectral normalizada", "–")}
    if c in fixos:
        return fixos[c]
    b = c[2:]
    lo, hi = bandas[b]
    if c.startswith("P_"):
        return f"Potência {b} ({lo:g}–{hi:g} Hz)", unid_pot(sensor)
    return f"Potência relativa {b} ({lo:g}–{hi:g} Hz)", "–"


def fig_boxplots_freq(tab, sensor: str, eixos, caracs, nome: str) -> None:
    """Boxplots por registro (10 janelas cada). Ordem: R1, F1–F3 × SV1–SV3 | R2, R3 (controle)."""
    from matplotlib.patches import Patch
    ids = registros_todos()
    pos = list(range(1, 11)) + [12, 13]
    ncol = min(len(caracs), 4)
    nlin_por_eixo = int(np.ceil(len(caracs) / ncol))
    nlin = nlin_por_eixo * len(eixos)
    fig, axs = plt.subplots(nlin, ncol, figsize=(3.5 * ncol, 2.5 * nlin + 0.9), squeeze=False)
    for e, eixo in enumerate(eixos):
        d = tab[(tab.sensor == sensor) & (tab.eixo == eixo)]
        for j, c in enumerate(caracs):
            ax = axs[e * nlin_por_eixo + j // ncol, j % ncol]
            vals = [d.loc[d.registro_id == rid, c].values for rid in ids]
            bp = ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True,
                            medianprops={"color": TEXTO, "lw": 1.2},
                            flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": TEXTO_2})
            for k, rid in enumerate(ids):
                cc = cor(rid)
                bp["boxes"][k].set(facecolor=cc, alpha=0.45, edgecolor=cc)
                for w in bp["whiskers"][2 * k:2 * k + 2] + bp["caps"][2 * k:2 * k + 2]:
                    w.set(color=cc)
            ax.axvline(11, color=GRADE, lw=1)
            ax.set_xticks(pos, [rotulo_curto(r) for r in ids], fontsize=6)
            n, u = nome_unid_freq(c, sensor)
            ax.set_ylabel(f"[{u}]")
            pre = sensor if eixo == "único" else f"{sensor} {eixo}"
            ax.set_title(f"{pre}: {n}", loc="left", fontsize=8)
        for j in range(len(caracs), nlin_por_eixo * ncol):
            axs[e * nlin_por_eixo + j // ncol, j % ncol].set_visible(False)
    leg = [Patch(facecolor=COR_F[f], alpha=0.45, edgecolor=COR_F[f], label=lab) for f, lab in
           ((0, f"F0 saudável (R1, {config.SESSAO_PRINCIPAL})"), (1, "F1 corte de borda"), (2, "F2 trinca"),
            (3, "F3 desbalanceamento (furos)"))]
    leg.append(Patch(facecolor=COR_CONTROLE, alpha=0.45, edgecolor=COR_CONTROLE,
                     label=f"F0 saudável — controle (R2, R3; {config.SESSAO_CONTROLE})"))
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.suptitle(f"{sensor}, {config.ROTULO_RECORTE} — características espectrais por registro ({config.N_JANELAS} janelas de 2 s cada; "
                 "Hann, média removida)", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    salvar(fig, nome)


# ---------------------------------------------------------------------------
# Resolução espectral e aliasing
# ---------------------------------------------------------------------------
def _n_picos(n: int) -> str:
    return f"{n} pico visível" if n == 1 else f"{n} picos visíveis"


def fig_resolucao(curvas: dict, tab) -> None:
    """Mesmo registro e mesmo instante inicial; trechos de 0,1 s e 1 s; e 0,1 s com zero-padding."""
    from .resolucao_aliasing import RES_FAIXA_HZ, RES_INICIO_S, RES_REGISTRO, picos
    fig, axs = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    cores = ["#eb6834", "#2a78d6", "#8a8984"]
    for ax, (nome, (f, A)), (_, lin), c in zip(axs, curvas.items(), tab.iterrows(), cores):
        m = (f >= RES_FAIXA_HZ[0] - 30) & (f <= RES_FAIXA_HZ[1] + 30)
        zp = "zeros" in nome
        if zp or lin.N >= 5000:
            ax.plot(f[m], A[m] * 1e3, color=c, lw=1.2)
        else:
            ax.plot(f[m], A[m] * 1e3, "-o", color=c, lw=1.2, ms=5)
        fp, ap = picos(f, A, RES_FAIXA_HZ)
        for x_, y_ in zip(fp, ap):
            ax.annotate(f"{x_:.0f}", (x_, y_ * 1e3), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=7, color=TEXTO_2)
        if zp:
            tit = (f"(c) T = {lin.duracao_T_s:g} s (N = {lin.N}) + zeros até 10 000 pontos: "
                   f"curva lisa, mas {_n_picos(lin.n_picos_150_270Hz)} — zero-padding não cria resolução")
        else:
            letra = "a" if lin.N < 5000 else "b"
            tit = (f"({letra}) T = {lin.duracao_T_s:g} s, N = {lin.N}, Δf = fs/N = {lin.df_Hz:g} Hz "
                   f"(lóbulo da Hann ≈ {lin.largura_lobulo_hann_Hz:g} Hz): {_n_picos(lin.n_picos_150_270Hz)}")
        ax.set_title(tit, loc="left", fontsize=8)
        ax.set_ylabel("Amplitude [×10⁻³ u.a.]")
    axs[-1].set_xlabel("Frequência [Hz]")
    axs[-1].set_xlim(RES_FAIXA_HZ[0] - 30, RES_FAIXA_HZ[1] + 30)
    fig.suptitle(f"Resolução espectral — AccData {RES_REGISTRO} ({rotulo(RES_REGISTRO)}), trecho a partir de "
                 f"t = {RES_INICIO_S:g} s, fs = 10 kHz", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa7_resolucao")


def fig_aliasing_demo(c: dict, tab) -> None:
    """(a) original 10 kHz; (b) 1 kHz sem filtro; (c) 1 kHz com filtro antialiasing. Mesma escala."""
    from .resolucao_aliasing import ALI_CORTE_HZ, ALI_DURACAO_S, ALI_INICIO_S, ALI_REGISTRO
    fr, fa, fs2 = c["f_real"], c["f_alias"], c["fs2"]
    t = tab.set_index("versao")
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
    paineis = (
        ("original", f"(a) Original: fs = 10 000 Hz (Nyquist = 5000 Hz). Componente real em {fr:g} Hz; "
                     f"em {fa:g} Hz há pouco ({t.loc['original','amp_em_f_alias']*1e3:.1f}×10⁻³ u.a.)", "#2a78d6"),
        ("sem_filtro", f"(b) Reduzido para fs = {fs2:g} Hz SEM filtro (1 a cada 10 amostras; Nyquist = {fs2/2:g} Hz): "
                       f"{fr:g} Hz reaparece em {fs2:g} − {fr:g} = {fa:g} Hz "
                       f"({t.loc['sem_filtro','amp_em_f_alias']*1e3:.1f}×10⁻³ u.a.)", "#e34948"),
        ("com_filtro", f"(c) Filtro passa-baixas (corte {ALI_CORTE_HZ:g} Hz) ANTES de reduzir para {fs2:g} Hz: "
                       f"sem alias em {fa:g} Hz ({t.loc['com_filtro','amp_em_f_alias']*1e3:.1f}×10⁻³ u.a.)", "#1baf7a"),
    )
    for ax, (nome, tit, cc) in zip(axs, paineis):
        f, A = c[nome]
        ax.semilogy(f, A, color=cc, lw=0.8)
        ax.axvline(fs2 / 2, color=TEXTO, lw=1.2, ls="--")
        ax.text(fs2 / 2 + 5, 0.03, f"{fs2/2:g} Hz = Nyquist\nda nova taxa", fontsize=7, color=TEXTO, va="top")
        ax.axvline(fa, color="#e34948", lw=0.8, ls=":")
        if nome == "original":
            ax.axvline(fr, color="#2a78d6", lw=0.8, ls=":")
            ax.annotate("", xy=(fa, 0.05), xytext=(fr, 0.05),
                        arrowprops=dict(arrowstyle="->", color="#e34948", lw=1.2, connectionstyle="arc3,rad=0.3"))
            ax.text((fa + fr) / 2, 0.09, "espelhamento em\ntorno de 500 Hz", ha="center", fontsize=7, color="#e34948")
        ax.set_title(tit, loc="left", fontsize=8)
        ax.set_ylabel(f"Amplitude [{UNID_PIEZO}]")
    axs[0].set_ylim(1e-5, 0.4)
    axs[-1].set_xlim(0, 1000)
    axs[-1].set_xlabel("Frequência [Hz]")
    fig.suptitle(f"Aliasing — AccData {ALI_REGISTRO} ({rotulo(ALI_REGISTRO)}), trecho {ALI_INICIO_S:g}–"
                 f"{ALI_INICIO_S + ALI_DURACAO_S:g} s (Hann, Δf = 0,5 Hz)", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa7_aliasing")


def fig_replicacao(tab, grupos: dict, inv) -> None:
    """RMS × potência em B3 (piezo), C3/SP2 e C1/SP2, boxplots por registro (10 janelas)."""
    from .leitura import parse_nome
    b3 = config.BANDAS_ACC["B3"]
    caracs = (("rms", "RMS (tempo)", UNID_PIEZO), ("fator_crista", "Fator de crista (tempo)", "–"),
              ("pico_autocorr", "Pico da autocorrelação (tempo)", "–"),
              ("P_B3", f"Potência em B3 {b3[0]:g}–{b3[1]:g} Hz", POT_PIEZO))
    fig, axs = plt.subplots(2, 4, figsize=(19, 7))
    for i, grupo in enumerate((f"C{config.RECORTE_C}", f"C{config.GRUPO_REPLICACAO}")):
        ids = grupos[grupo]["principal"] + grupos[grupo]["controle"]
        pos = list(range(1, 11)) + [12, 13]
        d = tab[tab.grupo == grupo]
        for j, (c, nome, un) in enumerate(caracs):
            ax = axs[i, j]
            vals = [d.loc[d.registro_id == r, c].values for r in ids]
            bp = ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True,
                            medianprops={"color": TEXTO, "lw": 1.2},
                            flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": TEXTO_2})
            for k, r in enumerate(ids):
                cc = COR_CONTROLE if r in grupos[grupo]["controle"] else COR_F[parse_nome(r)["F"]]
                bp["boxes"][k].set(facecolor=cc, alpha=0.45, edgecolor=cc)
                for w in bp["whiskers"][2 * k:2 * k + 2] + bp["caps"][2 * k:2 * k + 2]:
                    w.set(color=cc)
            saud = d[d.F == 0].groupby("registro_id")[c].mean()
            ax.axhline(saud.max(), color=COR_F[0], lw=1, ls="--")
            ax.axvline(11, color=GRADE, lw=1)
            m = d.groupby("registro_id")[c].mean()
            n_acima = int((m[[r for r in ids if parse_nome(r)["F"] > 0]] > saud.max()).sum())
            ax.set_xticks(pos, [rotulo_curto(r) for r in ids], fontsize=6.5)
            ax.set_ylabel(f"{nome} [{un}]")
            sess = inv.loc[grupos[grupo]["principal"][0], "acc_DATE"]
            n_abaixo = int((m[[r for r in ids if parse_nome(r)["F"] > 0]] < saud.min()).sum())
            ax.axhline(saud.min(), color=COR_F[0], lw=1, ls=":")
            ax.set_title(f"{grupo}/SP2 ({sess}) — {nome}\n{n_acima}/9 acima e {n_abaixo}/9 abaixo de "
                         "todos os saudáveis", loc="left", fontsize=8)
    from matplotlib.patches import Patch
    leg = [Patch(facecolor=COR_F[f], alpha=0.45, edgecolor=COR_F[f], label=lab) for f, lab in
           ((0, "F0 saudável R1 (mesma sessão)"), (1, "F1 corte de borda"), (2, "F2 trinca"),
            (3, "F3 desbalanceamento (furos)"))]
    leg.append(Patch(facecolor=COR_CONTROLE, alpha=0.45, edgecolor=COR_CONTROLE, label="F0 saudável R2, R3 (nov.)"))
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.suptitle(f"Replicação — AccData (piezo), {config.N_JANELAS} janelas de 2 s por registro: o achado de "
                 f"C{config.RECORTE_C} se repete em C{config.GRUPO_REPLICACAO}?",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    salvar(fig, "etapa7_replicacao")


# ---------------------------------------------------------------------------
# Investigação adicional: efeito da velocidade (SP)
# ---------------------------------------------------------------------------
COR_SP = {1: "#9fc5f0", 2: "#2a78d6", 3: "#0d3b73"}


def fig_velocidade_espectros(esp: dict, reg) -> None:
    """Saudável R1 (C3) nas 3 velocidades: (a) eixo em Hz; (b) eixo em múltiplos de f1."""
    r = reg.set_index("registro_id")
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.8))
    for sp in (1, 2, 3):
        rid = f"F0_SV0_SP{sp}_C{config.RECORTE_C}_R1"
        f, A = esp[rid]
        f1 = r.loc[rid, "f1_Hz"]
        lab = f"SP{sp}: f₁ = {f1:g} Hz, RMS = {r.loc[rid, 'rms']:.3f} {UNID_PIEZO}"
        axs[0].semilogy(f, A, color=COR_SP[sp], lw=0.7, label=lab)
        axs[1].semilogy(f / f1, A, color=COR_SP[sp], lw=0.7, label=lab)
    axs[0].set_xlim(0, 1200)
    axs[0].set_xlabel("Frequência [Hz]")
    axs[0].set_title("(a) Eixo em Hz: os picos se deslocam para a direita quando a velocidade aumenta", loc="left")
    axs[1].set_xlim(0, 10)
    for k in range(1, 10):
        axs[1].axvline(k, color=GRADE, lw=0.8, zorder=0)
    axs[1].xaxis.set_major_locator(plt.MultipleLocator(1))
    axs[1].set_xlabel("Frequência dividida por f₁ (múltiplos da frequência principal)")
    axs[1].set_title("(b) Eixo em múltiplos de f₁: nas três velocidades os picos se alinham em 1, 2, 3, 4… × f₁", loc="left")
    for ax in axs:
        ax.set_ylabel(f"Amplitude [{UNID_PIEZO}]")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(f"Investigação — efeito da velocidade: AccData, saudável F0 R1 de C{config.RECORTE_C} ({config.SESSAO_PRINCIPAL}) em SP1, SP2 e SP3 "
                 f"(espectro médio de {config.N_JANELAS} janelas de 2 s)", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa8_espectros_velocidade")


def fig_velocidade_f1_rms(reg) -> None:
    """f1 e RMS por registro em cada SP; f1 × tensão da bateria."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    rng = np.random.default_rng(1)
    for _, r in reg.iterrows():
        c = COR_CONTROLE if r.papel == "controle" else COR_F[r.F]
        x = r.SP + rng.uniform(-0.15, 0.15)
        axs[0].plot(x, r.f1_Hz, "o", color=c, ms=5, mec="white", mew=0.6)
        axs[1].plot(x, r.rms, "o", color=c, ms=5, mec="white", mew=0.6)
        if r.papel == "principal":
            axs[2].plot(r.bateria_V, r.f1_Hz, "o", color=c, ms=5, mec=COR_SP[r.SP], mew=1.2)
    for ax in axs[:2]:
        ax.set_xticks([1, 2, 3], ["SP1", "SP2", "SP3"])
        ax.set_xlabel("Nível de velocidade")
    axs[0].set_ylabel("f₁ [Hz]")
    axs[0].set_title("(a) Frequência principal f₁ por registro", loc="left")
    axs[1].set_yscale("log")
    axs[1].set_ylabel(f"RMS [{UNID_PIEZO}] (escala log)")
    axs[1].set_title(f"(b) RMS por registro (média das {config.N_JANELAS} janelas)", loc="left")
    for sp, g in reg[reg.papel == "principal"].groupby("SP"):
        k = np.sum(g.f1_Hz * g.bateria_V) / np.sum(g.bateria_V**2)
        r_ = np.corrcoef(g.f1_Hz, g.bateria_V)[0, 1]
        v = np.linspace(g.bateria_V.min(), g.bateria_V.max(), 5)
        axs[2].plot(v, k * v, color=COR_SP[sp], lw=1, ls="--", label=f"SP{sp}: f₁/V = {k:.2f} Hz/V, r = {r_:.2f}")
    axs[2].set_xlabel("Tensão média da bateria [V]")
    axs[2].set_ylabel("f₁ [Hz]")
    axs[2].set_title(f"(c) f₁ × bateria (registros de {config.SESSAO_PRINCIPAL})", loc="left")
    # faixa livre entre os pontos de SP1 e os de SP2, à direita
    axs[2].legend(frameon=False, fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=COR_F[f], label=l) for f, l in
         ((0, f"F0 R1 ({config.SESSAO_PRINCIPAL})"), (1, "F1"), (2, "F2"), (3, "F3"))]
    h.append(Line2D([], [], marker="o", ls="", color=COR_CONTROLE, label=f"F0 R2, R3 ({config.SESSAO_CONTROLE})"))
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Investigação — efeito da velocidade (AccData, C{config.RECORTE_C})", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    salvar(fig, "etapa8_f1_rms_velocidade")


def fig_velocidade_separacao(jan, reg) -> None:
    """Boxplots por registro em cada SP: RMS e potência na banda de ordem O3 (4,5–7,5·f1)."""
    from matplotlib.patches import Patch
    from .leitura import parse_nome
    caracs = (("rms", f"RMS [{UNID_PIEZO}]"), ("fator_crista", "Fator de crista [–]"),
              ("pico_autocorr", "Pico da autocorrelação [–]"), ("P_O3", "Potência em O3 = 4,5–7,5·f₁ [u.a.²]"))
    fig, axs = plt.subplots(4, 3, figsize=(14, 12))
    for j, sp in enumerate((1, 2, 3)):
        ids = list(reg[(reg.SP == sp) & (reg.papel == "principal")].registro_id) + \
            list(reg[(reg.SP == sp) & (reg.papel == "controle")].registro_id)
        pos = list(range(1, 11)) + [12, 13]
        d = jan[jan.SP == sp]
        for i, (c, nome) in enumerate(caracs):
            ax = axs[i, j]
            vals = [d.loc[d.registro_id == r, c].values for r in ids]
            bp = ax.boxplot(vals, positions=pos, widths=0.6, patch_artist=True,
                            medianprops={"color": TEXTO, "lw": 1.2},
                            flierprops={"marker": "o", "ms": 2.5, "mfc": "none", "mec": TEXTO_2})
            for k, r in enumerate(ids):
                cc = COR_CONTROLE if k >= 10 else COR_F[parse_nome(r)["F"]]
                bp["boxes"][k].set(facecolor=cc, alpha=0.45, edgecolor=cc)
                for w in bp["whiskers"][2 * k:2 * k + 2] + bp["caps"][2 * k:2 * k + 2]:
                    w.set(color=cc)
            g = reg[reg.SP == sp].set_index("registro_id")
            smax = g[g.F == 0][c].max()
            n = int((g[g.F > 0][c] > smax).sum())
            ax.axhline(smax, color=COR_F[0], lw=1, ls="--")
            ax.axvline(11, color=GRADE, lw=1)
            ax.set_xticks(pos, [rotulo_curto(r) for r in ids], fontsize=6)
            ax.set_ylabel(nome, fontsize=7)
            nb = int((g[g.F > 0][c] < g[g.F == 0][c].min()).sum())
            ax.axhline(g[g.F == 0][c].min(), color=COR_F[0], lw=1, ls=":")
            ax.set_title(f"SP{sp} (f₁ ≈ {g.f1_Hz.median():g} Hz): {n}/9 acima e {nb}/9 abaixo de todos os saudáveis",
                         loc="left", fontsize=8)
    leg = [Patch(facecolor=COR_F[f], alpha=0.45, edgecolor=COR_F[f], label=lab) for f, lab in
           ((0, f"F0 saudável R1 ({config.SESSAO_PRINCIPAL})"), (1, "F1 corte de borda"), (2, "F2 trinca"),
            (3, "F3 desbalanceamento (furos)"))]
    leg.append(Patch(facecolor=COR_CONTROLE, alpha=0.45, edgecolor=COR_CONTROLE, label=f"F0 saudável R2, R3 ({config.SESSAO_CONTROLE})"))
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=7)
    fig.suptitle(f"Investigação — a separação saudável × defeituoso muda com a velocidade? (AccData, C{config.RECORTE_C}; "
                 "tracejado/pontilhado = maior/menor valor entre os 3 saudáveis)", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    salvar(fig, "etapa8_separacao_velocidade")


# ---------------------------------------------------------------------------
# Comparação entre domínios e redundância
# ---------------------------------------------------------------------------
NOMES_CURTOS = {
    "media": "média", "rms": "RMS", "desvio": "σ", "potencia": "potência", "pico_abs": "pico abs.",
    "pico_a_pico": "pico a pico", "mag_pico": "mag. pico dom.", "P_B1": "P B1", "P_B2": "P B2", "P_B3": "P B3",
    "P_B4": "P B4", "fator_crista": "fator de crista", "curtose": "curtose", "pico_autocorr": "pico autocorr.",
    "entropia": "entropia", "centroide": "centroide", "p_B1": "p B1 (rel.)", "p_B2": "p B2 (rel.)",
    "p_B3": "p B3 (rel.)", "p_B4": "p B4 (rel.)", "f_dom": "f dominante",
}
DOMINIO = {c: "T" for c in ("media", "rms", "desvio", "potencia", "pico_abs", "pico_a_pico", "fator_crista",
                            "curtose", "pico_autocorr")}


def fig_correlacao(cor, selecionadas) -> None:
    """Matriz de Spearman (AccData, janelas principais). [T] = tempo, [F] = frequência; ★ = conjunto proposto."""
    cols = list(cor.columns)
    rot = [f"{'★ ' if c in selecionadas else ''}{NOMES_CURTOS[c]} [{DOMINIO.get(c, 'F')}]" for c in cols]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cor.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = cor.values[i, j]
            ax.text(j, i, f"{v:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.6 else TEXTO)
    ax.set_xticks(range(len(cols)), rot, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(cols)), rot, fontsize=7)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        if lbl.get_text().startswith("★"):
            lbl.set_fontweight("bold")
    for b in (0.5, 10.5, 12.5, 14.5):   # separação das famílias na ordem de ORDEM_PIEZO
        ax.axhline(b, color="black", lw=0.8)
        ax.axvline(b, color="black", lw=0.8)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("ρ de Spearman [–]")
    ax.set_title(f"Correlação entre características — AccData, {config.ROTULO_RECORTE}, janelas dos 10 registros "
                 f"principais.\nFamílias (linhas pretas): amplitude | impulsividade | regularidade | distribuição "
                 f"espectral. [T] tempo, [F] frequência, ★ conjunto proposto", loc="left", fontsize=8)
    fig.tight_layout()
    salvar(fig, "etapa9_correlacao_piezo")


def fig_achados(t) -> None:
    """Achados que cruzam os domínios nos mesmos registros (C1/SP2)."""
    from .leitura import parse_nome
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    d = t[t.sensor == "AccData"]
    pb = [c for c in d.columns if c.startswith("P_B")]
    soma = d[pb].sum(axis=1)
    ax = axs[0]
    for rid, g in d.assign(soma=soma).groupby("registro_id"):
        ax.loglog(g.desvio**2, g.soma, "o", ms=3, color=cor(rid), alpha=0.6, mec="none")
    lim = [min((d.desvio**2).min(), soma.min()) * 0.8, max((d.desvio**2).max(), soma.max()) * 1.2]
    ax.plot(lim, lim, color=TEXTO, lw=1, ls="--", label="igualdade")
    r = soma / d.desvio**2
    ax.set_title(f"(a) Mesma energia nos dois domínios: Σ potência das bandas\n(frequência) × σ² (tempo), "
                 f"cada ponto = 1 janela; razão mediana {r.median():.2f}", loc="left", fontsize=8)
    ax.set_xlabel("σ² da janela (tempo) [u.a.²]")
    ax.set_ylabel("Σ P_B1..B4 (frequência) [u.a.²]")
    # marcas fixas e espaçadas: as marcas menores automáticas (3×10⁻², 4×10⁻²) se sobrepunham
    from matplotlib.ticker import NullFormatter
    marcas = [4e-3, 1e-2, 2e-2, 4e-2]
    rot = ["4×10⁻³", "10⁻²", "2×10⁻²", "4×10⁻²"]
    for eixo in (ax.xaxis, ax.yaxis):
        eixo.set_ticks(marcas, rot)
        eixo.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=7)

    ax = axs[1]
    m = d.groupby("registro_id")[["fator_crista", "p_B4", "rms", "p_B1"]].mean()
    for rid, row in m.iterrows():
        ax.plot(row.fator_crista, row.p_B1, "o", ms=8, color=cor(rid), mec="white", mew=1)
        ax.annotate(rotulo_curto(rid).replace("\n", "/"), (row.fator_crista, row.p_B1), xytext=(4, 3),
                    textcoords="offset points", fontsize=6.5, color=TEXTO_2)
    saud = config.SAUDAVEIS_PRINCIPAIS + config.SAUDAVEIS_CONTROLE
    ax.axvline(m.loc[saud, "fator_crista"].max(), color=COR_F[0], ls="--", lw=1)
    ax.axhline(m.loc[saud, "p_B1"].min(), color=COR_F[0], ls=":", lw=1)
    ax.set_xlabel("Fator de crista (tempo) [–]")
    ax.set_ylabel("Potência relativa em B1 (frequência) [–]")
    ax.set_title("(b) Tempo e frequência veem coisas diferentes nos mesmos registros:\n"
                 "fator de crista (8/9 à direita do tracejado) × fração de energia em B1", loc="left", fontsize=8)

    ax = axs[2]
    di = t[t.sensor == "IMU"]
    mi = di.groupby(["registro_id", "eixo"])[["rms", "desvio", "media"]].mean().reset_index()
    for eixo, mk in (("X", "s"), ("Z", "o")):
        g = mi[mi.eixo == eixo]
        for _, row in g.iterrows():
            ax.plot(row.desvio, row.rms, mk, ms=7, color=COR_EIXO[eixo], mec="white", mew=0.8)
        ax.plot([], [], mk, color=COR_EIXO[eixo], label=f"eixo {eixo}")
    lim = [0, mi.rms.max() * 1.05]
    ax.plot(lim, lim, color=TEXTO, lw=1, ls="--", label="RMS = σ (média nula)")
    ax.set_xlabel(f"σ = vibração (tempo, média removida) [{UNID_IMU}]")
    ax.set_ylabel(f"RMS (tempo, sinal bruto) [{UNID_IMU}]")
    ax.set_title("(c) IMU, 12 registros: no eixo Z o RMS ≈ 10 m/s² é quase só a\ngravidade (μ); a FFT com a "
                 "média removida enxerga só σ", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="center right")
    fig.suptitle(f"Comparação entre domínios — {config.ROTULO_RECORTE} (cor = condição: azul F0 R1, cinza "
                 "F0 R2/R3, laranja F1, verde F2, amarelo F3)", fontsize=9)
    fig.tight_layout()
    salvar(fig, "etapa9_achados")


def fig_espectros_acc_compacto(esp) -> None:
    """Versão compacta (relatório) do espectro comparativo do piezo: 1 linha, F1 | F2 | F3, 0–1000 Hz."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.3), sharey=True)
    for ax, F in zip(axs, (1, 2, 3)):
        _plot_espectros(ax, esp, "AccData", "único", F, (0, 1000))
        for lo, _ in config.BANDAS_ACC.values():
            if 0 < lo < 1000:
                ax.axvline(lo, color=TEXTO_2, lw=0.6, ls="--")
        ax.set_title(f"F{F}: {config.TIPO_FALHA[F]} × saudáveis", loc="left")
        ax.set_xlabel("Frequência [Hz]")
        ax.xaxis.set_major_locator(plt.MultipleLocator(200))
    axs[0].set_ylabel(f"Amplitude [{UNID_PIEZO}]")
    _legenda_espectros(fig)
    fig.suptitle(f"AccData (piezo), {config.ROTULO_RECORTE} — espectro de magnitude médio de {config.N_JANELAS} "
                 "janelas de 2 s (Hann; Δf = 0,5 Hz). Tracejado: fronteiras das bandas B1–B4", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    salvar(fig, "relatorio_espectros_acc")
