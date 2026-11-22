"""Domínio da frequência: validação da FFT, espectros comparativos e evidências para a escolha das bandas.

Uso:  python -m src.analise_espectral
Saídas (results/tables/):
    validacao_fft.csv          testes sintéticos + Parseval nas janelas reais (item 9)
    f1_bateria.csv             frequência do pico de ~100 Hz × tensão da bateria (item 7 / confusão)
    aliasing_imu.csv           teste de aliasing da IMU (item 8)
    fdom_janelas.csv           frequência dominante por janela (item 7)
    fronteiras_bandas.csv      picos a ±5 Hz de cada fronteira candidata (proposta × fronteiras regulares de referência)
    fracao_bandas_proposta.csv fração da potência por banda proposta (cobertura; item 6)
Figuras: results/figures/etapa6_*.png/.pdf
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .espectro import espectro_magnitude, potencia_banda, psd, validar_normalizacao
from .janelamento import iterar_janelas

F1_FAIXA = (85.0, 115.0)  # busca do pico de ~100 Hz [Hz]


def calcular_espectros(indice: pd.DataFrame) -> dict:
    """Espectros por janela. Retorna {(registro, sensor, eixo): {'f', 'A' (jan×bins), 'S', 'var'}}."""
    out: dict = {}
    for linha, x in iterar_janelas(indice):
        k = (linha.registro_id, linha.sensor, linha.eixo)
        f, A = espectro_magnitude(x, linha.fs_Hz)
        _, S = psd(x, linha.fs_Hz)
        d = out.setdefault(k, {"f": f, "A": [], "S": [], "var": [], "fs": linha.fs_Hz})
        d["A"].append(A)
        d["S"].append(S)
        d["var"].append(np.var(x))
    for d in out.values():
        d["A"], d["S"], d["var"] = np.array(d["A"]), np.array(d["S"]), np.array(d["var"])
    return out


def pico_em(f, a, lo, hi):
    """(frequência, valor) do maior valor de a em [lo, hi] Hz."""
    m = (f >= lo) & (f <= hi)
    i = np.argmax(a[m])
    return float(f[m][i]), float(a[m][i])


def registros() -> list[str]:
    return config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS + config.SAUDAVEIS_CONTROLE


def tabela_validacao(esp: dict) -> pd.DataFrame:
    """Testes sintéticos (fs do piezo e da IMU) + Parseval nas janelas reais."""
    linhas = validar_normalizacao(fs=config.FS_ACC) + validar_normalizacao(fs=config.FS_IMU, A0=1.0, sigma=1.0)
    tab = pd.DataFrame(linhas)
    reais = []
    for (rid, sensor, eixo), d in esp.items():
        f = d["f"]
        pot = np.array([potencia_banda(f, s, 0, d["fs"] / 2 + 1) for s in d["S"]])
        for r in pot / d["var"]:
            reais.append({"sensor": sensor, "eixo": eixo, "razao": r})
    r = pd.DataFrame(reais).groupby(["sensor", "eixo"])["razao"].agg(["median", "min", "max", "size"]).reset_index()
    r = r.rename(columns={"median": "potencia_obtida", "size": "N"})
    r["teste"] = "Parseval em janelas reais: Σ S·Δf / σ² (" + r["sensor"] + " " + r["eixo"] + ")"
    r["potencia_esperada"] = 1.0
    r["erro_potencia_rel"] = r["potencia_obtida"] - 1
    r = r.rename(columns={"min": "razao_min", "max": "razao_max"})
    return pd.concat([tab, r.drop(columns=["sensor", "eixo"])], ignore_index=True)


def tabela_f1_bateria(esp: dict) -> pd.DataFrame:
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv").set_index("registro_id")
    linhas = []
    for rid in registros():
        da, dz = esp[(rid, "AccData", "único")], esp[(rid, "IMU", "Z")]
        f1a, _ = pico_em(da["f"], da["A"].mean(0), *F1_FAIXA)
        f1i, _ = pico_em(dz["f"], dz["A"].mean(0), *F1_FAIXA)
        v = inv.loc[rid, "bat_media"]
        linhas.append({"registro_id": rid, "papel": "controle" if rid in config.SAUDAVEIS_CONTROLE else "principal",
                       "F": int(rid[1]), "f1_piezo_Hz": f1a, "f1_imu_Hz": f1i, "bateria_V": v,
                       "f1_por_V": f1a / v})
    return pd.DataFrame(linhas)


def tabela_aliasing(esp: dict, f1: pd.DataFrame, harmonicos=(6, 7)) -> pd.DataFrame:
    """Para cada registro e eixo da IMU: o k-ésimo harmônico de f1 (acima de fs/2 = 500 Hz) deveria
    aparecer, se houver aliasing, em f_alias = 1000 − k·f1. Mede a altura do maior valor a ±1,5 Hz
    de f_alias em relação à mediana do espectro a ±25 Hz (razão > 3 ≈ pico nítido)."""
    linhas = []
    f1 = f1.set_index("registro_id")
    for rid in registros():
        dp = esp[(rid, "AccData", "único")]
        f1i = f1.loc[rid, "f1_imu_Hz"]
        f1a = f1.loc[rid, "f1_piezo_Hz"]
        for k in harmonicos:
            f_real = k * f1a
            _, a_real = pico_em(dp["f"], dp["A"].mean(0), f_real - 3, f_real + 3)
            f_alias = config.FS_IMU - k * f1i
            for eixo in config.EIXOS_IMU:
                d = esp[(rid, "IMU", eixo)]
                a = d["A"].mean(0)
                fp, ap = pico_em(d["f"], a, f_alias - 1.5, f_alias + 1.5)
                piso = np.median(a[(d["f"] > f_alias - 25) & (d["f"] < f_alias + 25)])
                linhas.append({"registro_id": rid, "k": k, "f1_imu_Hz": f1i, "f_real_piezo_Hz": f_real,
                               "amp_piezo": a_real, "eixo": eixo, "f_alias_previsto_Hz": f_alias,
                               "f_pico_imu_Hz": fp, "razao_pico_piso": ap / piso,
                               "f_harmonico_proprio_Hz": (10 - k) * f1i})
    return pd.DataFrame(linhas)


def tabela_fdom_janelas(esp: dict, f1: pd.DataFrame) -> pd.DataFrame:
    f1 = f1.set_index("registro_id")
    linhas = []
    for (rid, sensor, eixo), d in esp.items():
        lo, hi = config.FAIXA_ESPECTRAL_ACC if sensor == "AccData" else config.FAIXA_ESPECTRAL_IMU
        m = (d["f"] > lo) & (d["f"] <= hi)
        base = f1.loc[rid, "f1_piezo_Hz" if sensor == "AccData" else "f1_imu_Hz"]
        for j, a in enumerate(d["A"], start=1):
            fd = float(d["f"][m][np.argmax(a[m])])
            linhas.append({"registro_id": rid, "sensor": sensor, "eixo": eixo, "janela_id": j,
                           "f_dom_Hz": fd, "harmonico_k": round(fd / base, 2)})
    return pd.DataFrame(linhas)


def tabela_fronteiras(esp: dict) -> pd.DataFrame:
    """Picos (> 3× mediana local de ±50 Hz) a ±5 Hz de cada fronteira, por registro."""
    casos = []
    for origem, bandas, sensor, eixos in (
            ("proposta", config.BANDAS_ACC, "AccData", ("único",)),
            ("referência", config.BANDAS_REFERENCIA_ACC, "AccData", ("único",)),
            ("proposta", config.BANDAS_IMU, "IMU", config.EIXOS_IMU),
            ("referência", config.BANDAS_REFERENCIA_IMU, "IMU", config.EIXOS_IMU)):
        fronteiras = sorted({v for b in bandas.values() for v in b if 0 < v < (4999 if sensor == "AccData" else 499)})
        for c in fronteiras:
            for eixo in eixos:
                hits = []
                for rid in registros():
                    d = esp[(rid, sensor, eixo)]
                    a = d["A"].mean(0)
                    m = (d["f"] >= c - 5) & (d["f"] <= c + 5)
                    loc = np.median(a[(d["f"] >= c - 50) & (d["f"] <= c + 50)])
                    if a[m].max() > 3 * loc:
                        hits.append(f"{rid}@{d['f'][m][np.argmax(a[m])]:.1f}")
                casos.append({"origem": origem, "sensor": sensor, "eixo": eixo, "fronteira_Hz": c,
                              "n_registros_com_pico": len(hits), "picos": ";".join(hits)})
    return pd.DataFrame(casos)


def tabela_fracoes(esp: dict) -> pd.DataFrame:
    linhas = []
    for (rid, sensor, eixo), d in esp.items():
        bandas = config.BANDAS_ACC if sensor == "AccData" else config.BANDAS_IMU
        s = d["S"].mean(0)
        tot = potencia_banda(d["f"], s, 0, d["fs"] / 2 + 1)
        row = {"registro_id": rid, "sensor": sensor, "eixo": eixo}
        for nome, (a, b) in bandas.items():
            row[f"{nome}_{a:g}-{b:g}Hz"] = potencia_banda(d["f"], s, a, b if b < d["fs"] / 2 else b + 1) / tot
        linhas.append(row)
    return pd.DataFrame(linhas)


def main() -> None:
    from . import plots_frequencia as plots

    indice = pd.read_csv(config.TABLES_DIR / "janelas.csv")
    esp = calcular_espectros(indice)
    T = config.TABLES_DIR
    val = tabela_validacao(esp)
    val.to_csv(T / "validacao_fft.csv", index=False)
    f1 = tabela_f1_bateria(esp)
    f1.to_csv(T / "f1_bateria.csv", index=False)
    ali = tabela_aliasing(esp, f1)
    ali.to_csv(T / "aliasing_imu.csv", index=False)
    fdom = tabela_fdom_janelas(esp, f1)
    fdom.to_csv(T / "fdom_janelas.csv", index=False)
    fr = tabela_fronteiras(esp)
    fr.to_csv(T / "fronteiras_bandas.csv", index=False)
    frac = tabela_fracoes(esp)
    frac.to_csv(T / "fracao_bandas_proposta.csv", index=False)

    plots.fig_validacao_fft()
    plots.fig_espectros_acc(esp)
    plots.fig_espectros_acc_compacto(esp)
    plots.fig_espectros_imu(esp)
    plots.fig_f1_bateria(f1)
    plots.fig_aliasing_imu(esp, f1)
    plots.fig_fdom_janelas(fdom, f1)
    plots.fig_bandas_proposta(esp)
    plots.fig_faixa_espectral()

    print(val[["teste", "erro_pico_rel", "erro_potencia_rel"]].to_string(index=False))
    p = f1[f1.papel == "principal"]
    print(f"r(f1, bateria) = {np.corrcoef(p.f1_piezo_Hz, p.bateria_V)[0, 1]:.3f}")
    print(fr.groupby(["origem", "sensor", "fronteira_Hz"]).n_registros_com_pico.max().to_string())


if __name__ == "__main__":
    main()
