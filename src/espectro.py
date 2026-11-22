"""Análise espectral por janela (requisito 3.3).

Convenções (iguais para todas as condições, sensores e eixos):
1. Remove-se a média da janela antes da FFT (a componente constante só afetaria 0 Hz e, com a
   janela de Hann, o bin vizinho; as características temporais continuam no sinal bruto).
2. Multiplica-se pela janela de Hann periódica w[n] = 0,5·(1 − cos(2πn/N)) para reduzir o
   vazamento espectral.
3. Eixo de frequências: f_k = k·fs/N, k = 0..N/2  →  Δf = fs/N  [Hz].
4. Espectro unilateral de MAGNITUDE (amplitude), corrigido pelo ganho coerente Σw:
       A[k] = 2·|X[k]| / Σw   (k = 0 e k = N/2 sem o fator 2)               [u]
   → uma senoide de amplitude A0 sobre um bin aparece com altura A0.
5. PSD unilateral (densidade espectral de potência), normalizada pela energia da janela Σw²:
       S[k] = 2·|X[k]|² / (fs·Σw²)   (k = 0 e k = N/2 sem o fator 2)         [u²/Hz]
   → Σ S[k]·Δf ≈ variância da janela (Parseval); potência numa banda = Σ_{f1 ≤ f_k < f2} S[k]·Δf.

u = unidade do sinal: u.a. no piezo (calibração não informada); m/s² na IMU.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window


def janela_hann(n: int) -> np.ndarray:
    """Janela de Hann periódica (DFT-even) de n pontos."""
    return get_window("hann", n, fftbins=True)


def _fft_janelada(x: np.ndarray, fs: float, remover_media: bool = True):
    x = np.asarray(x, dtype=float)
    if remover_media:
        x = x - x.mean()
    n = len(x)
    w = janela_hann(n)
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(n, 1 / fs)
    return f, X, w, n


def _fator_unilateral(n: int, m: int) -> np.ndarray:
    """Fator 2 para todos os bins exceto 0 Hz e (se N par) Nyquist."""
    g = np.full(m, 2.0)
    g[0] = 1.0
    if n % 2 == 0:
        g[-1] = 1.0
    return g


def espectro_magnitude(x: np.ndarray, fs: float, remover_media: bool = True):
    """Espectro unilateral de amplitude [unidade de x] com correção de ganho coerente.

    Retorna (f [Hz], A [unidade de x])."""
    f, X, w, n = _fft_janelada(x, fs, remover_media)
    A = _fator_unilateral(n, len(f)) * np.abs(X) / w.sum()
    return f, A


def psd(x: np.ndarray, fs: float, remover_media: bool = True):
    """PSD unilateral [(unidade de x)²/Hz] normalizada pela energia da janela.

    Retorna (f [Hz], S [(unidade de x)²/Hz])."""
    f, X, w, n = _fft_janelada(x, fs, remover_media)
    S = _fator_unilateral(n, len(f)) * np.abs(X) ** 2 / (fs * np.sum(w**2))
    return f, S


def potencia_banda(f: np.ndarray, S: np.ndarray, f1: float, f2: float) -> float:
    """Potência [(unidade)²] na banda [f1, f2) Hz: soma de S·Δf."""
    df = f[1] - f[0]
    m = (f >= f1) & (f < f2)
    return float(np.sum(S[m]) * df)


# ---------------------------------------------------------------------------
# Validação da normalização (item 9)
# ---------------------------------------------------------------------------
def validar_normalizacao(fs: float = 10_000, T: float = 2.0, A0: float = 0.02,
                         sigma: float = 0.05, semente: int = 0) -> list[dict]:
    """Testes com sinais sintéticos de resposta conhecida.

    1. Senoide de amplitude A0 sobre um bin (100,00 Hz): pico esperado = A0;
       potência na banda ±5 Hz esperada = A0²/2.
    2. Mesma senoide entre dois bins (100,25 Hz): pico cai (perda de "scalloping" da Hann,
       até −1,42 dB ≈ 0,849·A0), mas a potência da banda continua A0²/2.
    3. Ruído branco gaussiano: Σ S·Δf deve ser exatamente Σ((x − x̄)·w)²/Σw² (Parseval com
       janela), que é a variância ponderada pela janela (≈ σ², a menos de flutuação estatística).
    4. Senoide + média constante 9,73: com a média removida, pico e potência iguais ao caso 1.
    """
    n = int(T * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(semente)
    casos = [
        ("senoide sobre bin (100,00 Hz)", A0 * np.sin(2 * np.pi * 100.0 * t), A0, A0**2 / 2),
        ("senoide entre bins (100,25 Hz)", A0 * np.sin(2 * np.pi * 100.25 * t), A0, A0**2 / 2),
        # Parseval exato com janela: Σ S·Δf = Σ((x − x̄)·w)² / Σw²  (variância ponderada pela janela)
        ("ruído branco (σ = %.2f): Parseval exato" % sigma, x_ruido := rng.normal(0, sigma, n), None,
         float(np.sum(((x_ruido - x_ruido.mean()) * janela_hann(n)) ** 2) / np.sum(janela_hann(n) ** 2))),
        ("senoide 100 Hz + média 9,73", 9.73 + A0 * np.sin(2 * np.pi * 100.0 * t), A0, A0**2 / 2),
    ]
    out = []
    for nome, x, pico_esp, pot_esp in casos:
        f, A = espectro_magnitude(x, fs)
        _, S = psd(x, fs)
        if pico_esp is not None:
            pot = potencia_banda(f, S, 95, 105)
            pico = A.max()
            f_pico = f[A.argmax()]
        else:
            pot = potencia_banda(f, S, 0, fs / 2 + 1)
            pico = f_pico = np.nan
        out.append({
            "teste": nome, "fs_Hz": fs, "N": n, "df_Hz": fs / n,
            "f_pico_Hz": f_pico, "pico_obtido": pico, "pico_esperado": pico_esp,
            "erro_pico_rel": (pico / pico_esp - 1) if pico_esp else np.nan,
            "potencia_obtida": pot, "potencia_esperada": pot_esp,
            "erro_potencia_rel": pot / pot_esp - 1,
        })
    return out
