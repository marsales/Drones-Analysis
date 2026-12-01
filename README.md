Projeto de CIN0020 - Sinais e Sistemas para Computação

### Grupo 1
  - Fernando Luis Campelo dos Anjos
  - Ludmila Cabral Lopes Magnani
  - Marina Rodas Sales

---

## Sobre o projeto — 1ª entrega

Análise de sinais reais de vibração de um drone em ensaio em solo, comparando hélices saudáveis e defeituosas nos
domínios do tempo e da frequência (requisitos 3.1, 3.2, 3.3, 3.4 e 3.6 do documento da disciplina, UFPE 2026.2).

**Dataset:** Ismail, M. A. A.; Elshaar, M. E.; Abdalla, A.; Quan, Q. (2024). *DronePropB: Ground Testing Dataset for
Commercial Drones with Defective Propellers*. Mendeley Data, V1. DOI
[10.17632/xkvfjmm8zg.1](https://doi.org/10.17632/xkvfjmm8zg.1). Licença CC BY 4.0.

**Resultado principal:** o notebook [`notebooks/entrega1.ipynb`](notebooks/entrega1.ipynb), que regenera todas as
figuras e tabelas a partir dos dados brutos e traz a interpretação de cada requisito.

## Sobre o projeto — 2ª entrega

Classificação binária **hélice saudável × hélice com defeito** (requisito 3.5) com as características do piezo,
comparando três modelos com o mesmo algoritmo (SVM com kernel RBF): **A** — características temporais
(`rms`, `fator_crista`, `pico_autocorr`), **B** — espectrais (`p_B1`, `p_B3`, `p_B4`) e **C** — as seis combinadas.
Avaliação por validação cruzada com 3 folds agrupados por registro em C1 (SP1–SP3) e teste externo em C3.

**Resultado principal:** o notebook [`notebooks/entrega2.ipynb`](notebooks/entrega2.ipynb), que regenera, a partir
dos `.mat`, a tabela de características, os modelos, as métricas, as matrizes de confusão e a interpretação.

## Como executar

### No Google Colab
1. Abra `notebooks/entrega1.ipynb` (ou `notebooks/entrega2.ipynb`) no Colab (*Arquivo → Abrir notebook → GitHub* → `marsales/Drones-Analysis`).
2. Execute *Ambiente de execução → Executar tudo*. A primeira célula clona este repositório (que já contém o dataset)
   e instala as dependências.

### Localmente
```bash
git clone https://github.com/marsales/Drones-Analysis.git
cd Drones-Analysis
python -m pip install -r requirements.txt
jupyter notebook notebooks/entrega1.ipynb        # ou: jupyter nbconvert --to notebook --execute notebooks/entrega1.ipynb
jupyter notebook notebooks/entrega2.ipynb        # 2ª entrega (classificação)
```
Cada etapa também pode ser executada isoladamente a partir da raiz do repositório, na ordem:
`python -m src.inventario`, `src.selecao`, `src.validacao`, `src.janelamento`, `src.caracteristicas_tempo`,
`src.analise_espectral`, `src.caracteristicas_freq`, `src.resolucao_aliasing`, `src.replicacao`,
`src.investigacao_velocidade`, `src.comparacao_dominios`.

Na 2ª entrega, também a partir da raiz: `python -m src.tabela_classificacao` (janelamento e características dos
registros de classificação), `python -m src.classificacao` (folds, treino dos modelos A/B/C, métricas e matrizes de
confusão) e `python -m src.interpretacao_classificacao` (acerto por subgrupo, AUC por velocidade, importância por
permutação). O notebook 2 roda sozinho: além dos `.mat`, ele lê três tabelas da 1ª entrega já versionadas
(`inventario.csv`, para a tensão da bateria, usada só como metadado; `caracteristicas_finais.csv` e
`replicacao_janelas.csv`, para conferir que o pipeline é o mesmo).

**Dependências:** Python ≥ 3.10, numpy, scipy, pandas, matplotlib, scikit-learn, jupyter, nbconvert, ipykernel
(`requirements.txt`). Execução completa de cada notebook: ~1–2 min. Resultados da 2ª entrega obtidos com
scikit-learn 1.9.1 (`random_state` fixo em `src/config.py`; os folds são fixos, sem sorteio).

### Obtendo o dataset
O dataset já está versionado em `DronePropB_Dataset/DronePropB Ground Testing Dataset/` (111 arquivos `.mat`, sem
alterações). Para usar outra cópia, baixe o ZIP na [página do Mendeley](https://data.mendeley.com/datasets/xkvfjmm8zg/1)
e ajuste `DATASET_DIR` em `src/config.py`.

## Dados usados

| Papel | Arquivos | Sessão |
|---|---|---|
| Análise principal (C1/SP2) | `F0_SV0_SP2_C1_R1` + `F{1,2,3}_SV{1,2,3}_SP2_C1` (10 registros) | 25-set-2024 |
| Controle de variabilidade | `F0_SV0_SP2_C1_R2`, `F0_SV0_SP2_C1_R3` | 11-nov-2024 |
| Replicação (C3/SP2) | `F0_SV0_SP2_C3_R1..R3` + `F{1,2,3}_SV{1,2,3}_SP2_C3` | 29-set / 12-nov-2024 |
| Investigação (efeito da velocidade) | registros de C1 em SP1, SP2 e SP3 (36 arquivos) | 25-set / 11-nov-2024 |
| **2ª entrega** — treino e validação cruzada | C1, SP1–SP3: `F0_SV0_SP{1,2,3}_C1_R{1,2,3}` + `F{1,2,3}_SV{1,2,3}_SP{1,2,3}_C1` (36) | 25-set / 11-nov-2024 |
| **2ª entrega** — teste externo | C3, SP1–SP3: mesmos padrões com `C3` (36), piezo 0–20 s | 29-set / 12-nov-2024 |

C2 não é usado: seus 9 saudáveis são cópias bit a bit dos de C1 (`results/tables/duplicatas.csv`).

Sensores: piezo externo (`AccData`, 10 kHz) e IMU (`IMUData`, 3 eixos, 1 kHz). Janelas de 2 s não sobrepostas
(piezo 0–60 s, IMU 7–67 s).

## Estrutura do repositório

```
DronePropB_Dataset/   dados brutos (não alterados)
src/                  código: leitura, inventário, janelamento, características, espectro, figuras
  config.py           TODOS os parâmetros (recorte, janelas, bandas, registros)
notebooks/            entrega1.ipynb (análise de sinais) e entrega2.ipynb (classificação)
results/figures/      figuras (PNG e PDF)
results/tables/       tabelas (CSV), incl. caracteristicas_finais.csv (1ª entrega) e features_classificacao.csv
                      (2ª entrega: uma linha por janela, com rótulo e registro de origem); saídas da 2ª entrega
                      com prefixo entrega2_
```

## Premissas importantes
A documentação do dataset não informa unidades nem orientação dos eixos. O piezo (`AccData`) é analisado em unidade
arbitrária (u.a.), pois sua calibração não é informada; para a IMU adotamos m/s² (o eixo Z tem média ≈ 9,7, coerente
com a gravidade) e linhas = eixos X, Y, Z. Tipos e severidades das falhas foram confirmados
em Elshaar et al., *IEEE Access* 13 (2025), DOI 10.1109/ACCESS.2025.3627102. A lista completa de premissas está na
seção 1.1 do notebook.

## Uso de ferramentas de IA
Ferramentas de IA (Claude Code) foram usadas como apoio na implementação do código e na revisão das análises; todas
as escolhas metodológicas foram discutidas e aprovadas pelo grupo.
