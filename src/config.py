"""Configuração central do projeto (caminhos e parâmetros).

Todos os parâmetros de análise (recorte temporal, janelamento, bandas espectrais,
taxa de decimação etc.) são definidos AQUI. Nada de números mágicos em outros
módulos.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
# Raiz do repositório (pasta que contém src/).
ROOT_DIR = Path(__file__).resolve().parents[1]

# Dataset bruto (somente leitura — nunca alterar estes arquivos).
DATASET_DIR = ROOT_DIR / "DronePropB_Dataset" / "DronePropB Ground Testing Dataset"

# Saídas derivadas.
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"  # dados intermediários pesados (não versionados)

REPORT_DIR = ROOT_DIR / "report"
REPORT_FIGURES_DIR = REPORT_DIR / "figures"

DOCS_DIR = ROOT_DIR / "docs"

# ---------------------------------------------------------------------------
# Metadados das falhas (fonte: Elshaar et al., IEEE Access 13, 2025,
# DOI 10.1109/ACCESS.2025.3627102, Tabelas 2 e 3)
# ---------------------------------------------------------------------------
TIPO_FALHA = {0: "saudável", 1: "corte de borda", 2: "trinca", 3: "desbalanceamento (furos)"}
DESCRICAO_SEVERIDADE = {
    (1, 1): "1 corte de 2 mm", (1, 2): "1 corte de 5 mm", (1, 3): "2 cortes de 5 mm",
    (2, 1): "1 trinca de 10 mm", (2, 2): "2 trincas de 10 mm", (2, 3): "3 trincas de 10 mm",
    (3, 1): "1 furo de 6 mm", (3, 2): "2 furos de 4 mm", (3, 3): "3 furos de 4 mm",
}
# Desbalanceamento residual medido [g·mm] (Tabela 3 do artigo; medido nas hélices de voo).
DESBALANCEAMENTO_GMM = {
    (1, 1): 1.40, (1, 2): 5.10, (1, 3): 5.52,
    (2, 1): 0.22, (2, 2): 2.75, (2, 3): 2.97,
    (3, 1): 3.77, (3, 2): 3.91, (3, 3): 4.95,
}

# ---------------------------------------------------------------------------
# Recorte de registros
# ---------------------------------------------------------------------------
RECORTE_C = 1                 # grupo da análise principal
RECORTE_SP = 2                # nível de velocidade da análise principal
GRUPO_REPLICACAO = 3          # grupo usado para replicar os achados principais
# Datas das sessões (campo AccData.DATE) por grupo: (principal = R1 + defeituosos, controle = R2, R3).
SESSOES = {1: ("25-set-2024", "11-nov-2024"), 2: ("25-set-2024", "11-nov-2024"), 3: ("29-set-2024", "12-nov-2024")}


def ids_principais(C: int = RECORTE_C, SP: int = RECORTE_SP) -> list[str]:
    """Saudável R1 (mesma sessão dos defeituosos) + 9 defeituosos F1–F3 × SV1–SV3."""
    return [f"F0_SV0_SP{SP}_C{C}_R1"] + [f"F{f}_SV{sv}_SP{SP}_C{C}" for f in (1, 2, 3) for sv in (1, 2, 3)]


def ids_controle(C: int = RECORTE_C, SP: int = RECORTE_SP) -> list[str]:
    """Saudáveis R2 e R3 (outra sessão) — controle de variabilidade entre repetições."""
    return [f"F0_SV0_SP{SP}_C{C}_R2", f"F0_SV0_SP{SP}_C{C}_R3"]


SAUDAVEIS_PRINCIPAIS = ids_principais()[:1]
SAUDAVEIS_CONTROLE = ids_controle()
DEFEITUOSOS = ids_principais()[1:]
ROTULO_RECORTE = f"C{RECORTE_C}/SP{RECORTE_SP}"
SESSAO_PRINCIPAL, SESSAO_CONTROLE = SESSOES[RECORTE_C]

# ---------------------------------------------------------------------------
# Parâmetros de análise
# ---------------------------------------------------------------------------
# Taxas de amostragem declaradas nos arquivos (campo samplingRate) [Hz].
FS_ACC = 10_000
FS_IMU = 1_000
EIXOS_IMU = ("X", "Y", "Z")  # linhas 1, 2, 3 de IMUData.Vib_Data (premissa; a 3ª tem média ≈ g)

# --- Recorte e janelamento -------------------------------------------------------
# Janela de 2 s, não sobreposta.
# Recorte temporal [s] (início, fim), relativo a t = 0 de cada sensor.
#   C3/SP2 (replicação): AccData 0–20 s.
#   C1/SP2: AccData 0–60 s (registro inteiro, sem transientes); IMU 7–67 s (motores em regime).
RECORTE_ACC_S = (0.0, 60.0)
RECORTE_IMU_S = (7.0, 67.0)
JANELA_S = 2.0                # duração de cada janela [s]
SOBREPOSICAO = 0.0            # fração de sobreposição entre janelas (0 = não sobrepostas)
N_JANELAS = int(round((RECORTE_ACC_S[1] - RECORTE_ACC_S[0]) / JANELA_S))  # janelas por registro (AccData)

# Conjunto proposto para a classificação (não definitivo): AccData, uma característica por família.
CONJUNTO_CLASSIFICACAO = {
    "rms": "amplitude", "fator_crista": "impulsividade", "pico_autocorr": "regularidade",
    "p_B1": "distribuição espectral", "p_B3": "distribuição espectral", "p_B4": "distribuição espectral",
}

# ---------------------------------------------------------------------------
# 2ª entrega — classificação binária saudável × defeituoso (somente piezo, AccData)
# ---------------------------------------------------------------------------
# Grupo C1 nas três velocidades: validação cruzada dos modelos A/B/C (9 saudáveis + 27 defeituosos).
# Grupo C3 nas três velocidades: teste externo (modelo treinado em todo C1). C2 fica de fora: seus
# saudáveis são cópias bit a bit dos de C1 (results/tables/duplicatas.csv).
GRUPO_CLASSIFICACAO = 1
GRUPO_TESTE_EXTERNO = 3
VELOCIDADES_CLASSIFICACAO = (1, 2, 3)
# Recorte do AccData por grupo [s]: C3 tem só 20 s no R1 e nos defeituosos -> 0–20 s em todo C3
# (mesma regra de src/replicacao.py). Janelas, bandas e espectro: os mesmos parâmetros da 1ª entrega.
RECORTE_ACC_GRUPO = {1: (0.0, 60.0), 3: (0.0, 20.0)}


def ids_classificacao(C: int) -> list[str]:
    """Registros de um grupo nas três velocidades: saudáveis R1–R3 + defeituosos F1–F3 × SV1–SV3."""
    ids = []
    for sp in VELOCIDADES_CLASSIFICACAO:
        ids += [f"F0_SV0_SP{sp}_C{C}_R{r}" for r in (1, 2, 3)]
        ids += [f"F{f}_SV{sv}_SP{sp}_C{C}" for f in (1, 2, 3) for sv in (1, 2, 3)]
    return ids


# Conjuntos de características (uma por família; ver relatório da 1ª entrega, Tabela II).
FEATURES_TEMPO = ["rms", "fator_crista", "pico_autocorr"]
FEATURES_FREQ = ["p_B1", "p_B3", "p_B4"]
CONJUNTOS_FEATURES = {"A": FEATURES_TEMPO, "B": FEATURES_FREQ, "C": FEATURES_TEMPO + FEATURES_FREQ}
NOMES_CONJUNTOS = {"A": "A — tempo", "B": "B — frequência", "C": "C — tempo + frequência"}

CLASSE_POSITIVA = "defeituoso"   # rótulo 1 nas métricas (precisão, recall, F1)
N_FOLDS = 3                      # validação cruzada agrupada por registro, folds fixos (ver classificacao.py)
RANDOM_STATE = 42
# SVM com kernel RBF, hiperparâmetros padrão do scikit-learn, sem busca (evita ajustar no teste).
SVM_PARAMS = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced"}

# Característica opcional "pico da autocorrelação": faixa de atrasos [s].
# 3–50 ms cobre periodicidades de 20 a 333 Hz (inclui f1 em SP1–SP3); mesma faixa do trabalho de referência
# github.com/mehmetcanodabas/ml-based-drone-propeller-fault-detection.
AUTOCORR_ATRASOS_S = (0.003, 0.050)

# Parâmetros da inspeção dos sinais (partida/parada dos motores)
RMS_MOVEL_S = 0.1             # janela do RMS móvel usado para localizar partida/parada [s]
LIMIAR_REGIME = 0.9           # fração da mediana do RMS móvel que define "em regime"

# --- Bandas espectrais e faixa das características -------------------------------
# [f1, f2) em Hz. Fronteiras escolhidas nos vales do espectro médio de TODOS os registros
# (sem picos a ±5 Hz na maioria dos registros) — ver results/tables/fronteiras_bandas.csv.
# Bandas escolhidas quando o recorte era C3/SP2 — mantidas para referência:
BANDAS_ACC_C3 = {"B1": (0.0, 150.0), "B2": (150.0, 450.0), "B3": (450.0, 750.0), "B4": (750.0, 5000.0)}
BANDAS_IMU_C3 = {"B1": (0.0, 145.0), "B2": (145.0, 260.0), "B3": (260.0, 500.0)}
# Bandas para C1/SP2: fronteiras nos vales do espectro médio, sem picos a ±5 Hz em nenhum registro.
BANDAS_ACC = {"B1": (0.0, 140.0), "B2": (140.0, 440.0), "B3": (440.0, 770.0), "B4": (770.0, 5000.0)}
BANDAS_IMU = {"B1": (0.0, 145.0), "B2": (145.0, 230.0), "B3": (230.0, 500.0)}
# Faixa usada para frequência dominante, magnitude do pico, centroide e entropia [Hz].
FAIXA_ESPECTRAL_ACC = (0.0, 5000.0)   # espectro inteiro
FAIXA_ESPECTRAL_IMU = (0.0, 500.0)
# Fronteiras regulares de referência (só para comparação na escolha das bandas).
BANDAS_REFERENCIA_ACC = {"B1": (40.0, 180.0), "B2": (180.0, 450.0), "B3": (450.0, 900.0)}
BANDAS_REFERENCIA_IMU = {"B1": (40.0, 180.0), "B2": (180.0, 350.0), "B3": (350.0, 450.0)}

