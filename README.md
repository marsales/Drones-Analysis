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

## Como executar

### No Google Colab
1. Abra `notebooks/entrega1.ipynb` no Colab (*Arquivo → Abrir notebook → GitHub* → `marsales/Drones-Analysis`).
2. Execute *Ambiente de execução → Executar tudo*. A primeira célula clona este repositório (que já contém o dataset)
   e instala as dependências.

### Localmente
```bash
git clone https://github.com/marsales/Drones-Analysis.git
cd Drones-Analysis
python -m pip install -r requirements.txt
jupyter notebook notebooks/entrega1.ipynb        # ou: jupyter nbconvert --to notebook --execute notebooks/entrega1.ipynb
```
Cada etapa também pode ser executada isoladamente a partir da raiz do repositório, na ordem:
`python -m src.inventario`, `src.selecao`, `src.validacao`, `src.janelamento`, `src.caracteristicas_tempo`,
`src.analise_espectral`, `src.caracteristicas_freq`, `src.resolucao_aliasing`, `src.replicacao`,
`src.investigacao_velocidade`, `src.comparacao_dominios`.

**Dependências:** Python ≥ 3.10, numpy, scipy, pandas, matplotlib, jupyter, nbconvert, ipykernel
(`requirements.txt`). Execução completa do notebook: ~1–2 min.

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

Sensores: piezo externo (`AccData`, 10 kHz) e IMU (`IMUData`, 3 eixos, 1 kHz). Janelas de 2 s não sobrepostas
(piezo 0–60 s, IMU 7–67 s).

## Estrutura do repositório

```
DronePropB_Dataset/   dados brutos (não alterados)
src/                  código: leitura, inventário, janelamento, características, espectro, figuras
  config.py           TODOS os parâmetros (recorte, janelas, bandas, registros)
notebooks/            entrega1.ipynb (notebook integrador)
results/figures/      figuras (PNG e PDF)
results/tables/       tabelas (CSV), incl. caracteristicas_finais.csv (uma linha por janela e canal)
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
