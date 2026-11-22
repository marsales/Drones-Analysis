"""Resolução espectral (3.3.6) e aliasing (3.3.7), ambos no AccData (piezo).

Resolução: FFT de dois trechos de durações diferentes do MESMO registro (RES_REGISTRO), em
torno de componentes estáveis espaçadas de ~20 Hz (≈177, 198, 219, 237 Hz). Δf = fs/N = 1/T.
Também mostra que completar o trecho curto com zeros (zero-padding) deixa a curva mais lisa,
mas não separa as componentes.

Aliasing: trecho de 2 s de ALI_REGISTRO (componente forte entre 500 e 1000 Hz), reduzido de 10 kHz
para 1 kHz (fator 10):
  (a) original, fs = 10 kHz (Nyquist 5 kHz);
  (b) decimação direta, x[::10], SEM filtro antialiasing → f_real reaparece em 1000 − f_real;
  (c) filtro passa-baixas FIR (corte 450 Hz, aplicado nos dois sentidos) ANTES de x[::10] → sem alias.

Uso:  python -m src.resolucao_aliasing
Saídas: results/tables/resolucao.csv, aliasing_demo.csv; figuras etapa7_*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import filtfilt, find_peaks, firwin

from . import config
from .espectro import espectro_magnitude, janela_hann
from .leitura import carregar_mat

# --- parâmetros das demonstrações ---
RES_REGISTRO = "F0_SV0_SP2_C1_R1"   # C1/SP2: componentes estáveis em ~197,5 e ~218 Hz
RES_INICIO_S = 8.0                 # início do trecho (janela 5 da análise principal)
RES_DURACOES_S = (0.1, 1.0)        # trecho curto × trecho longo
RES_FAIXA_HZ = (150.0, 270.0)
ALI_REGISTRO = "F1_SV1_SP2_C1"   # C1/SP2: componente forte em ~573,5 Hz; alias (~426,5 Hz) a ~17 Hz do pico real mais próximo
ALI_INICIO_S = 8.0
ALI_DURACAO_S = 2.0
ALI_FATOR = 10                     # 10 kHz → 1 kHz
ALI_CORTE_HZ = 450.0               # corte do filtro antialiasing (abaixo do novo Nyquist de 500 Hz)
ALI_NTAPS = 1001


def piezo(registro: str) -> np.ndarray:
    return np.ravel(carregar_mat(config.DATASET_DIR / f"{registro}.mat")["AccData"]["Vib_Data"]).astype(float)


def espectro_zero_padding(x: np.ndarray, fs: float, n_total: int):
    """Espectro de magnitude (Hann, média removida, ganho coerente) com zero-padding até n_total pontos."""
    x = x - x.mean()
    w = janela_hann(len(x))
    X = np.fft.rfft(x * w, n=n_total)
    f = np.fft.rfftfreq(n_total, 1 / fs)
    A = 2 * np.abs(X) / w.sum()
    A[0] /= 2
    return f, A


def picos(f, A, faixa, rel=0.3):
    m = (f >= faixa[0]) & (f <= faixa[1])
    p, _ = find_peaks(A[m], prominence=A[m].max() * rel)
    return f[m][p], A[m][p]


def experimento_resolucao() -> tuple[pd.DataFrame, dict]:
    fs = config.FS_ACC
    a = piezo(RES_REGISTRO)
    linhas, curvas = [], {}
    for T in RES_DURACOES_S:
        i0 = int(RES_INICIO_S * fs)
        x = a[i0:i0 + int(round(T * fs))]
        f, A = espectro_magnitude(x, fs)
        fp, ap = picos(f, A, RES_FAIXA_HZ)
        curvas[f"T = {T:g} s"] = (f, A)
        linhas.append({"registro": RES_REGISTRO, "inicio_s": RES_INICIO_S, "duracao_T_s": T, "N": len(x),
                       "fs_Hz": fs, "df_Hz": fs / len(x), "largura_lobulo_hann_Hz": 4 * fs / len(x),
                       "zero_padding": "não", "n_picos_150_270Hz": len(fp),
                       "picos_Hz": ";".join(f"{v:.2f}" for v in fp)})
    T = RES_DURACOES_S[0]
    x = a[int(RES_INICIO_S * fs):int(RES_INICIO_S * fs) + int(round(T * fs))]
    n_zp = int(round(RES_DURACOES_S[1] * fs))
    f, A = espectro_zero_padding(x, fs, n_zp)
    fp, _ = picos(f, A, RES_FAIXA_HZ)
    curvas[f"T = {T:g} s + zeros até {n_zp} pontos"] = (f, A)
    linhas.append({"registro": RES_REGISTRO, "inicio_s": RES_INICIO_S, "duracao_T_s": T, "N": len(x),
                   "fs_Hz": fs, "df_Hz": fs / n_zp, "largura_lobulo_hann_Hz": 4 * fs / len(x),
                   "zero_padding": f"sim (até {n_zp})", "n_picos_150_270Hz": len(fp),
                   "picos_Hz": ";".join(f"{v:.2f}" for v in fp)})
    return pd.DataFrame(linhas), curvas


def filtro_antialiasing(fs: float) -> np.ndarray:
    return firwin(ALI_NTAPS, ALI_CORTE_HZ, fs=fs)


def experimento_aliasing() -> tuple[pd.DataFrame, dict]:
    fs = config.FS_ACC
    fs2 = fs / ALI_FATOR
    a = piezo(ALI_REGISTRO)
    i0 = int(ALI_INICIO_S * fs)
    x = a[i0:i0 + int(ALI_DURACAO_S * fs)]
    x = x - x.mean()
    sem = x[::ALI_FATOR]
    com = filtfilt(filtro_antialiasing(fs), [1.0], x)[::ALI_FATOR]
    curvas = {"original": espectro_magnitude(x, fs), "sem_filtro": espectro_magnitude(sem, fs2),
              "com_filtro": espectro_magnitude(com, fs2)}
    f0, A0 = curvas["original"]
    m = (f0 > fs2 / 2) & (f0 < fs2)
    f_real = float(f0[m][np.argmax(A0[m])])          # maior componente entre 500 e 1000 Hz
    f_alias = fs2 - f_real

    def amp(nome, fc, tol=1.0):
        f, A = curvas[nome]
        mm = (f >= fc - tol) & (f <= fc + tol)
        return float(A[mm].max())

    linhas = []
    for nome, fs_ in (("original", fs), ("sem_filtro", fs2), ("com_filtro", fs2)):
        linhas.append({"versao": nome, "fs_Hz": fs_, "nyquist_Hz": fs_ / 2, "N": len(curvas[nome][0]) * 2 - 2,
                       "f_real_Hz": f_real, "f_alias_previsto_Hz": f_alias,
                       "amp_em_f_real": amp(nome, f_real) if fs_ / 2 > f_real else np.nan,
                       "amp_em_f_alias": amp(nome, f_alias)})
    return pd.DataFrame(linhas), {**curvas, "f_real": f_real, "f_alias": f_alias, "fs2": fs2}


def main() -> None:
    from . import plots_frequencia as pf

    res, cres = experimento_resolucao()
    res.to_csv(config.TABLES_DIR / "resolucao.csv", index=False)
    ali, cali = experimento_aliasing()
    ali.to_csv(config.TABLES_DIR / "aliasing_demo.csv", index=False)
    pf.fig_resolucao(cres, res)
    pf.fig_aliasing_demo(cali, ali)
    print(res.to_string(index=False))
    print(ali.to_string(index=False))


if __name__ == "__main__":
    main()
