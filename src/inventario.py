"""Inventário dos 111 arquivos do DronePropB.

Para cada arquivo registra: códigos do nome, campos e dimensões, taxa de
amostragem declarada, número de amostras, duração, coerência do vetor t com a
taxa declarada, datas (cabeçalho MAT e campo DATE), estatísticas do
BatteryVolt, contagem de NaN/inf e hashes SHA-256 dos sinais (para detectar
duplicatas).

Uso:  python -m src.inventario
Saídas: results/tables/inventario.csv, duplicatas.csv, contagem_condicoes.csv
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from . import config
from .leitura import carregar_mat, escalar, listar_arquivos, parse_nome

_HEADER_DATA_RE = re.compile(r"Created on:\s*(.+?)\s*$")


def sha256_array(a: np.ndarray) -> str:
    """Hash SHA-256 dos bytes de um array (float64, C-contíguo) + forma."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def resumo_tempo(t: np.ndarray, fs: float) -> dict:
    """Coerência de um vetor de tempo t [s] com a taxa declarada fs [Hz]."""
    t = np.asarray(t, dtype=np.float64).ravel()
    dt = np.diff(t)
    return {
        "t0_s": t[0],
        "tN_s": t[-1],
        "dt_med_s": float(np.median(dt)),
        "dt_min_s": float(dt.min()),
        "dt_max_s": float(dt.max()),
        # desvio máximo relativo do passo de t em relação a 1/fs
        "dt_desvio_rel_max": float(np.max(np.abs(dt * fs - 1.0))),
        "t_monotono": bool(np.all(dt > 0)),
    }


def inventariar_arquivo(caminho) -> dict:
    """Extrai uma linha de inventário de um arquivo .mat."""
    row = parse_nome(caminho.name)
    row["arquivo"] = caminho.name
    row["tamanho_MB"] = round(caminho.stat().st_size / 2**20, 3)

    d = carregar_mat(caminho)
    row["variaveis"] = ";".join(d["variaveis"])
    m = _HEADER_DATA_RE.search(d["header"])
    row["data_header_mat"] = m.group(1) if m else None

    # --- AccData ---
    acc = d.get("AccData", {})
    row["acc_campos"] = ";".join(acc.keys())
    row["acc_DATE"] = escalar(acc.get("DATE"))
    fs_acc = escalar(acc.get("samplingRate"))
    row["acc_fs_Hz"] = fs_acc
    x = np.asarray(acc["Vib_Data"], dtype=np.float64)
    row["acc_shape"] = "x".join(map(str, x.shape))
    row["acc_N"] = x.shape[-1]
    row["acc_dur_fs_s"] = x.shape[-1] / fs_acc
    row["acc_t_shape"] = "x".join(map(str, np.shape(acc["t"])))
    for k, v in resumo_tempo(acc["t"], fs_acc).items():
        row[f"acc_{k}"] = v
    row["acc_n_nan"] = int(np.isnan(x).sum())
    row["acc_n_inf"] = int(np.isinf(x).sum())
    row["acc_min"] = float(np.nanmin(x))
    row["acc_max"] = float(np.nanmax(x))
    row["acc_media"] = float(np.nanmean(x))
    row["acc_std"] = float(np.nanstd(x))
    row["acc_sha256"] = sha256_array(x)

    # --- IMUData ---
    imu = d.get("IMUData", {})
    row["tem_imu"] = "Vib_Data" in imu
    row["tem_bateria"] = "BatteryVolt" in d
    if not row["tem_imu"]:
        return row
    row["imu_campos"] = ";".join(imu.keys())
    fs_imu = escalar(imu.get("samplingRate"))
    row["imu_fs_Hz"] = fs_imu
    y = np.asarray(imu["Vib_Data"], dtype=np.float64)
    row["imu_shape"] = "x".join(map(str, y.shape))
    row["imu_N"] = y.shape[-1]
    row["imu_dur_fs_s"] = y.shape[-1] / fs_imu
    row["imu_t_shape"] = "x".join(map(str, np.shape(imu["t"])))
    for k, v in resumo_tempo(imu["t"], fs_imu).items():
        row[f"imu_{k}"] = v
    row["imu_n_nan"] = int(np.isnan(y).sum())
    row["imu_n_inf"] = int(np.isinf(y).sum())
    for i in range(y.shape[0]):
        row[f"imu_l{i+1}_media"] = float(np.nanmean(y[i]))
        row[f"imu_l{i+1}_std"] = float(np.nanstd(y[i]))
        row[f"imu_l{i+1}_min"] = float(np.nanmin(y[i]))
        row[f"imu_l{i+1}_max"] = float(np.nanmax(y[i]))
    row["imu_sha256"] = sha256_array(y)

    # --- BatteryVolt ---
    if not row["tem_bateria"]:
        return row
    b = np.asarray(d["BatteryVolt"], dtype=np.float64)
    row["bat_shape"] = "x".join(map(str, b.shape))
    row["bat_N"] = b.size
    row["bat_media"] = float(np.nanmean(b))
    row["bat_min"] = float(np.nanmin(b))
    row["bat_max"] = float(np.nanmax(b))
    row["bat_sha256"] = sha256_array(b)
    return row


def grupos_duplicatas(inv: pd.DataFrame) -> pd.DataFrame:
    """Agrupa arquivos com hash idêntico, separadamente por sinal."""
    linhas = []
    for col, sinal in (("acc_sha256", "AccData"), ("imu_sha256", "IMUData"),
                       ("bat_sha256", "BatteryVolt")):
        for h, g in inv.dropna(subset=[col]).groupby(col):
            if len(g) > 1:
                linhas.append({
                    "sinal": sinal,
                    "n_arquivos": len(g),
                    "arquivos": ";".join(sorted(g["registro_id"])),
                    "sha256": h,
                })
    return pd.DataFrame(linhas)


def main() -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    arquivos = listar_arquivos()
    inv = pd.DataFrame([inventariar_arquivo(p) for p in arquivos])
    inv.to_csv(config.TABLES_DIR / "inventario.csv", index=False)

    dup = grupos_duplicatas(inv)
    dup.to_csv(config.TABLES_DIR / "duplicatas.csv", index=False)

    cont = (inv.groupby(["C", "F", "SV", "SP"]).size()
            .rename("n_arquivos").reset_index())
    cont.to_csv(config.TABLES_DIR / "contagem_condicoes.csv", index=False)

    print(f"{len(inv)} arquivos inventariados; {len(dup)} grupos de duplicatas.")


if __name__ == "__main__":
    main()
