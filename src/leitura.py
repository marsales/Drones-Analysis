"""Leitura dos arquivos .mat do dataset DronePropB (MAT v5, via scipy.io.loadmat).

Estrutura observada em cada arquivo:
    AccData : struct com DATE (texto), samplingRate, t, Vib_Data (1 x N)
    IMUData : struct com t, Vib_Data (3 x N), samplingRate
    BatteryVolt : vetor 1 x N

Unidades físicas NÃO são assumidas aqui (a documentação do dataset não as informa):
as funções devolvem os valores numéricos tal como estão no arquivo.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import config

# Padrão do nome de arquivo: F<n>_SV<n>_SP<n>_C<n>[_R<n>].mat
_NAME_RE = re.compile(r"^F(\d+)_SV(\d+)_SP(\d+)_C(\d+)(?:_R(\d+))?$")


def listar_arquivos(dataset_dir: Path | None = None) -> list[Path]:
    """Lista os arquivos .mat do dataset em ordem alfabética."""
    d = Path(dataset_dir) if dataset_dir is not None else config.DATASET_DIR
    return sorted(d.glob("*.mat"))


def parse_nome(nome: str) -> dict:
    """Extrai os códigos F, SV, SP, C e R do nome do arquivo (sem interpretá-los).

    Parâmetros
    ----------
    nome : nome do arquivo, com ou sem extensão .mat.

    Retorna
    -------
    dict com registro_id (str) e F, SV, SP, C, R (int; R = None se ausente).
    Levanta ValueError se o nome não seguir o padrão.
    """
    stem = Path(nome).stem
    m = _NAME_RE.match(stem)
    if m is None:
        raise ValueError(f"Nome fora do padrão esperado: {nome}")
    F, SV, SP, C, R = m.groups()
    return {
        "registro_id": stem,
        "F": int(F),
        "SV": int(SV),
        "SP": int(SP),
        "C": int(C),
        "R": int(R) if R is not None else None,
    }


def _struct_para_dict(st) -> dict:
    """Converte um struct MATLAB (np.void de loadmat) em dict de arrays."""
    out = {}
    for campo in st.dtype.names:
        out[campo] = st[campo]
    return out


def carregar_mat(caminho: Path) -> dict:
    """Carrega um .mat do DronePropB.

    Retorna
    -------
    dict com:
        header : str  (cabeçalho do arquivo MAT, contém a data de criação do arquivo)
        AccData, IMUData : dict campo -> np.ndarray (como no arquivo)
        BatteryVolt : np.ndarray
        variaveis : lista dos nomes de variáveis presentes
    """
    m = sio.loadmat(caminho, squeeze_me=False)
    out = {
        "header": m["__header__"].decode("latin-1", errors="replace"),
        "variaveis": [k for k in m if not k.startswith("__")],
    }
    for nome in ("AccData", "IMUData"):
        if nome in m:
            out[nome] = _struct_para_dict(m[nome][0, 0])
    if "BatteryVolt" in m:
        out["BatteryVolt"] = m["BatteryVolt"]
    return out


def escalar(a) -> float | str | None:
    """Converte um campo escalar (ex.: samplingRate ou DATE) em número/str."""
    if a is None:
        return None
    a = np.asarray(a)
    if a.size == 0:
        return None
    v = a.ravel()[0]
    if isinstance(v, (str, np.str_)):
        return str(v)
    return float(v)
