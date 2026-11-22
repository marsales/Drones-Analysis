"""Janelamento dos sinais selecionados (requisito 3.1.4).

Regras:
- AccData: recorte RECORTE_ACC_S; IMU: recorte RECORTE_IMU_S (tempos relativos a t = 0 de cada sensor);
- janelas de JANELA_S segundos, sobreposição SOBREPOSICAO, contadas em amostras a partir da
  primeira amostra com t >= início do recorte;
- janela descartada se o vetor t dentro dela tiver passo diferente de 1/fs (lacuna no registro);
- a IMU tem 3 eixos (X, Y, Z = linhas 1, 2, 3; premissa) que compartilham as mesmas janelas.

O índice (results/tables/janelas.csv) guarda só metadados e posições das amostras; os sinais
de cada janela são reconstruídos a partir dos arquivos brutos por `iterar_janelas`.

Uso:  python -m src.janelamento
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from . import config
from .leitura import carregar_mat, parse_nome

COLUNAS = ["registro_id", "papel", "classe", "F", "SV", "SP", "C", "R", "sessao", "sensor", "eixo",
           "janela_id", "inicio_s", "fim_s", "i_inicio", "i_fim", "n_amostras", "fs_Hz"]


def papel(registro_id: str) -> str:
    """'principal' ou 'controle (outra sessão)'."""
    return "controle (outra sessão)" if registro_id in config.SAUDAVEIS_CONTROLE else "principal"


def limites_janelas(t: np.ndarray, fs: float, recorte_s: tuple[float, float],
                    janela_s: float, sobreposicao: float = 0.0) -> list[tuple[int, int, bool]]:
    """Calcula as janelas dentro de um recorte.

    Parâmetros
    ----------
    t : vetor de tempo do sensor [s]; fs : taxa de amostragem [Hz];
    recorte_s : (início, fim) [s]; janela_s : duração da janela [s];
    sobreposicao : fração em [0, 1).

    Retorna
    -------
    lista de (i_inicio, i_fim, valida): índices de amostra [i_inicio, i_fim) e se a janela
    está livre de lacunas no vetor t.
    """
    t = np.ravel(t)
    n = int(round(janela_s * fs))
    passo = int(round(n * (1 - sobreposicao)))
    i = int(np.searchsorted(t, recorte_s[0] - 0.5 / fs))
    fim = recorte_s[1] + 0.5 / fs
    out = []
    while i + n <= len(t) and t[i + n - 1] + 1 / fs <= fim:
        dt = np.diff(t[i:i + n])
        valida = bool(np.all(np.abs(dt * fs - 1) < 0.5))
        out.append((i, i + n, valida))
        i += passo
    return out


def indexar_registro(registro_id: str, sessao: str) -> tuple[list[dict], list[dict]]:
    """Gera as linhas do índice de janelas de um registro (AccData + 3 eixos da IMU).

    Retorna (janelas_validas, janelas_descartadas).
    """
    d = carregar_mat(config.DATASET_DIR / f"{registro_id}.mat")
    cod = parse_nome(registro_id)
    base = {"registro_id": registro_id, "papel": papel(registro_id),
            "classe": "saudável" if cod["F"] == 0 else "defeituoso",
            "F": cod["F"], "SV": cod["SV"], "SP": cod["SP"], "C": cod["C"], "R": cod["R"],
            "sessao": sessao}
    validas, descartadas = [], []
    sensores = (("AccData", ("único",), d["AccData"]["t"], config.FS_ACC, config.RECORTE_ACC_S),
                ("IMU", config.EIXOS_IMU, d["IMUData"]["t"], config.FS_IMU, config.RECORTE_IMU_S))
    for sensor, eixos, t, fs, recorte in sensores:
        t = np.ravel(t)
        for k, (i0, i1, ok) in enumerate(limites_janelas(t, fs, recorte, config.JANELA_S,
                                                         config.SOBREPOSICAO), start=1):
            for eixo in eixos:
                linha = {**base, "sensor": sensor, "eixo": eixo, "janela_id": k,
                         "inicio_s": round(float(t[i0]), 6),
                         "fim_s": round(float(t[i1 - 1]) + 1 / fs, 6),
                         "i_inicio": i0, "i_fim": i1, "n_amostras": i1 - i0, "fs_Hz": fs}
                (validas if ok else descartadas).append(linha)
    return validas, descartadas


def construir_indice() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Índice de janelas de todos os registros selecionados."""
    sel = pd.read_csv(config.TABLES_DIR / "selecao_registros.csv")
    validas, descartadas = [], []
    for rid, sessao in zip(sel["registro_id"], sel["sessao"]):
        v, d = indexar_registro(rid, sessao)
        validas += v
        descartadas += d
    out = []
    for linhas in (validas, descartadas):
        df = pd.DataFrame(linhas, columns=COLUNAS)
        df["R"] = df["R"].astype("Int64")  # vazio para defeituosos (sem repetição)
        out.append(df)
    return out[0], out[1]


def iterar_janelas(indice: pd.DataFrame) -> Iterator[tuple[pd.Series, np.ndarray]]:
    """Percorre o índice devolvendo (linha, sinal da janela [u.a. no piezo; m/s² na IMU]).

    Cada arquivo .mat é lido uma única vez (o índice é agrupado por registro).
    """
    for rid, grupo in indice.groupby("registro_id", sort=False):
        d = carregar_mat(config.DATASET_DIR / f"{rid}.mat")
        acc = np.ravel(d["AccData"]["Vib_Data"]).astype(float)
        imu = np.asarray(d["IMUData"]["Vib_Data"], dtype=float)
        for _, linha in grupo.iterrows():
            if linha["sensor"] == "AccData":
                x = acc
            else:
                x = imu[config.EIXOS_IMU.index(linha["eixo"])]
            yield linha, x[int(linha["i_inicio"]):int(linha["i_fim"])]


def verificar_indice(indice: pd.DataFrame) -> list[str]:
    """Testes de consistência do índice. Retorna a lista de problemas (vazia = ok)."""
    problemas = []
    esperado = {"AccData": config.JANELA_S * config.FS_ACC, "IMU": config.JANELA_S * config.FS_IMU}
    for sensor, n in esperado.items():
        d = indice[indice.sensor == sensor]
        if not (d["n_amostras"] == n).all():
            problemas.append(f"{sensor}: janelas com nº de amostras diferente de {n:g}")
    recortes = {"AccData": config.RECORTE_ACC_S, "IMU": config.RECORTE_IMU_S}
    for sensor, (a, b) in recortes.items():
        d = indice[indice.sensor == sensor]
        if (d["inicio_s"] < a - 1e-9).any() or (d["fim_s"] > b + 1e-9).any():
            problemas.append(f"{sensor}: janela fora do recorte {a}–{b} s")
    for (rid, sensor, eixo), g in indice.groupby(["registro_id", "sensor", "eixo"]):
        g = g.sort_values("janela_id")
        if (g["i_inicio"].values[1:] < g["i_fim"].values[:-1]).any() and config.SOBREPOSICAO == 0:
            problemas.append(f"{rid}/{sensor}/{eixo}: janelas sobrepostas")
        # janela_id guarda a posição original; pode haver "buracos" quando uma janela é descartada por lacuna
        if (np.diff(g["janela_id"].values) <= 0).any():
            problemas.append(f"{rid}/{sensor}/{eixo}: janela_id não crescente")
    if indice.duplicated(["registro_id", "sensor", "eixo", "janela_id"]).any():
        problemas.append("linhas duplicadas no índice")
    return problemas


def main() -> None:
    indice, descartadas = construir_indice()
    indice.to_csv(config.TABLES_DIR / "janelas.csv", index=False)
    problemas = verificar_indice(indice)

    # Teste de reconstrução: a 1ª janela do AccData do 1º registro deve bater com o arquivo bruto.
    linha, x = next(iterar_janelas(indice.head(1)))
    bruto = np.ravel(carregar_mat(config.DATASET_DIR / f"{linha.registro_id}.mat")["AccData"]["Vib_Data"])
    if not np.array_equal(x, bruto[int(linha.i_inicio):int(linha.i_fim)]):
        problemas.append("reconstrução da janela não confere com o arquivo bruto")

    print(f"Janelas válidas: {len(indice)} linhas | descartadas por lacuna: {len(descartadas)}")
    print(indice.groupby(["papel", "sensor", "eixo"]).agg(
        registros=("registro_id", "nunique"), janelas=("janela_id", "size"),
        jan_por_registro=("janela_id", "max"), inicio_min_s=("inicio_s", "min"),
        fim_max_s=("fim_s", "max"), n_amostras=("n_amostras", "first")).to_string())
    print("Verificações:", "OK" if not problemas else problemas)


if __name__ == "__main__":
    main()
