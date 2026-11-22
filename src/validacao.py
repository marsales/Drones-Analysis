"""Validação e inspeção dos sinais selecionados (requisito 3.1.3).

Uso:  python -m src.validacao
Saídas:
    results/tables/validacao_sinais.csv     (checagens por registro e sensor/eixo)
    results/tables/regime_imu.csv           (partida/regime/parada dos motores vistos pela IMU)
    results/tables/avaliacao_janela.csv     (compromisso do tamanho de janela)
    results/figures/etapa3_*.png/.pdf       (figuras de inspeção)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .leitura import carregar_mat


# ---------------------------------------------------------------------------
# Funções de checagem
# ---------------------------------------------------------------------------
def rms_movel(x: np.ndarray, fs: float, janela_s: float) -> tuple[np.ndarray, np.ndarray]:
    """RMS em blocos consecutivos não sobrepostos.

    Parâmetros: x [unidade do sinal], fs [Hz], janela_s [s].
    Retorna (t_centro [s], rms [unidade do sinal]).
    """
    n = int(round(janela_s * fs))
    k = len(x) // n
    blocos = np.asarray(x[: k * n], dtype=float).reshape(k, n)
    rms = np.sqrt(np.mean(blocos**2, axis=1))
    t = (np.arange(k) + 0.5) * janela_s
    return t, rms


def checar_tempo(t: np.ndarray, fs: float) -> dict:
    """Coerência do vetor de tempo t [s] com fs [Hz]: passo, lacunas e duração."""
    t = np.ravel(t)
    dt = np.diff(t)
    lacunas = np.where(dt > 1.5 / fs)[0]
    return {
        "t0_s": float(t[0]),
        "duracao_s": float(t[-1] - t[0] + 1 / fs),
        "dt_desvio_rel_max": float(np.max(np.abs(dt * fs - 1))),
        "n_lacunas": int(len(lacunas)),
        "t_lacunas_s": ";".join(f"{t[i]:.3f}" for i in lacunas),
    }


def checar_amplitude(x: np.ndarray) -> dict:
    """NaN/inf, extremos e indício de saturação (patamar repetido no máximo/mínimo)."""
    x = np.ravel(x)
    mx, mn = np.nanmax(x), np.nanmin(x)
    return {
        "n_nan": int(np.isnan(x).sum()),
        "n_inf": int(np.isinf(x).sum()),
        "min": float(mn),
        "max": float(mx),
        "n_amostras_no_max": int(np.sum(x >= mx)),
        "n_amostras_no_min": int(np.sum(x <= mn)),
        "media": float(np.mean(x)),
        "desvio": float(np.std(x)),
    }


def detectar_regime_imu(y: np.ndarray, fs: float) -> dict:
    """Instantes de partida, regime e parada dos motores, a partir da IMU (3 eixos).

    Usa o RMS móvel (config.RMS_MOVEL_S) da norma da aceleração dinâmica, tomando como
    referência estática a mediana do 1º segundo (motores parados).
    Retorna instantes [s]: partida (10% da mediana), regime (LIMIAR_REGIME) e parada (50%).
    """
    ref = np.median(y[:, : int(fs)], axis=1, keepdims=True)
    yd = y - ref
    t, r = rms_movel(np.sqrt(np.sum(yd**2, axis=0)), fs, config.RMS_MOVEL_S)
    med = np.median(r)
    w = config.RMS_MOVEL_S
    return {
        "partida_s": float(np.argmax(r > 0.1 * med) * w),
        "regime_s": float(np.argmax(r > config.LIMIAR_REGIME * med) * w),
        "parada_s": float((len(r) - np.argmax(r[::-1] > 0.5 * med)) * w),
        "duracao_s": y.shape[1] / fs,
    }


def avaliar_janelas(x: np.ndarray, fs: float, duracoes_s, fmin: float, fmax: float) -> list[dict]:
    """Compromisso do tamanho de janela: Δf, nº de janelas, variação do RMS e estabilidade
    da frequência do maior pico em [fmin, fmax] (exploratório; espectro com Hann).

    'estab_fdom' = fração das janelas cujo pico fica a ≤ 2Δf da moda entre janelas.
    """
    out = []
    for T in duracoes_s:
        n = int(round(T * fs))
        k = len(x) // n
        W = x[: k * n].reshape(k, n)
        W = W - W.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(W**2, axis=1))
        X = np.abs(np.fft.rfft(W * np.hanning(n), axis=1))
        f = np.fft.rfftfreq(n, 1 / fs)
        m = (f >= fmin) & (f <= fmax)
        fd = f[m][np.argmax(X[:, m], axis=1)]
        moda = pd.Series(fd).mode().iloc[0]
        out.append({
            "janela_s": T, "n_janelas": k, "df_Hz": fs / n,
            "largura_lobulo_hann_Hz": 4 * fs / n,
            "cv_rms": float(rms.std() / rms.mean()),
            "fdom_moda_Hz": float(moda),
            "estab_fdom": float(np.mean(np.abs(fd - moda) <= 2 * fs / n)),
        })
    return out


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def registros_selecionados() -> list[str]:
    return config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS + config.SAUDAVEIS_CONTROLE


def main() -> None:
    from . import plots

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    val, reg, jan, dados = [], [], [], {}
    for rid in registros_selecionados():
        d = carregar_mat(config.DATASET_DIR / f"{rid}.mat")
        acc = d["AccData"]["Vib_Data"].ravel().astype(float)
        imu = d["IMUData"]["Vib_Data"].astype(float)
        dados[rid] = (acc, imu)

        linha = {"registro_id": rid, "sensor": "AccData", "eixo": "único", "fs_Hz": config.FS_ACC}
        linha.update(checar_tempo(d["AccData"]["t"], config.FS_ACC))
        linha.update(checar_amplitude(acc))
        val.append(linha)
        tempo_imu = checar_tempo(d["IMUData"]["t"], config.FS_IMU)
        for i, eixo in enumerate(config.EIXOS_IMU):
            linha = {"registro_id": rid, "sensor": "IMU", "eixo": eixo, "fs_Hz": config.FS_IMU}
            linha.update(tempo_imu)
            linha.update(checar_amplitude(imu[i]))
            val.append(linha)

        reg.append({"registro_id": rid, **detectar_regime_imu(imu, config.FS_IMU)})

        a0, a1 = (int(v * config.FS_ACC) for v in config.RECORTE_ACC_S)
        i0, i1 = (int(v * config.FS_IMU) for v in config.RECORTE_IMU_S)
        for sensor, x, fs, fmax in (("AccData", acc[a0:a1], config.FS_ACC, 4900.0),
                                    ("IMU-Z", imu[2, i0:i1], config.FS_IMU, 490.0)):
            for row in avaliar_janelas(x, fs, (0.5, 1.0, 2.0, 4.0), 20.0, fmax):
                jan.append({"registro_id": rid, "sensor": sensor, **row})

    pd.DataFrame(val).to_csv(config.TABLES_DIR / "validacao_sinais.csv", index=False)
    reg = pd.DataFrame(reg)
    reg.to_csv(config.TABLES_DIR / "regime_imu.csv", index=False)
    jan = pd.DataFrame(jan)
    jan.to_csv(config.TABLES_DIR / "avaliacao_janela.csv", index=False)

    plots.fig_acc_completo(dados)
    plots.fig_imu_rms_movel(dados, reg)
    plots.fig_avaliacao_janela(jan)

    print(reg.round(2).to_string(index=False))
    resumo = (jan[jan.registro_id.isin(config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS)]
              .groupby(["sensor", "janela_s"])
              .agg(n_janelas=("n_janelas", "first"), df_Hz=("df_Hz", "first"),
                   cv_rms_mediana=("cv_rms", "median"), estab_fdom_mediana=("estab_fdom", "median"),
                   estab_fdom_min=("estab_fdom", "min")))
    print(resumo.round(3).to_string())


if __name__ == "__main__":
    main()
