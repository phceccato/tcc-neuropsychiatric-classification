# DTSF com atenção de frequência para classificação de EEG

Trabalho de Conclusão de Curso — classificação de sinais de EEG de esquizofrenia (SZ) e
transtorno depressivo maior (MDD).

> **Modelo principal: `DTSF_FA`**, o DTSF (adaptado de Wang et al., 2026) com **atenção de frequência**
> (*Frequency Attention*) no ramo temporal. Ver [docs/07_DTSF.md](docs/07_DTSF.md).

## Dados

Os dados não são versionados. A etapa 00 baixa as duas bases das fontes oficiais para `dados/` e confere
cada arquivo pelo tamanho e pelo MD5 ([docs/00_download-dados.md](docs/00_download-dados.md)):

```bash
venv/bin/python -m pipeline.e00_download_dados.baixar             # baixa (retoma) e confere → dados/
venv/bin/python -m pipeline.e00_download_dados.baixar --conferir  # só confere; imprime a impressão digital de cada base
venv/bin/python -m pytest tests/e00_download_dados                # inclui a conferência de dados/ desta máquina
```

Estrutura esperada:

```
dados/
├── Schizophrenia_dataset/   # h01.edf … h14.edf, s01.edf … s14.edf
└── Depression_dataset/      # "H S<n> <EC|EO|TASK>.edf", "MDD S<n> <EC|EO|TASK>.edf"
```

### Schizophrenia_dataset

- Olejarczyk, E.; Jernajczyk, W. (2017). *EEG in schizophrenia*. RepOD, V1.
  [doi:10.18150/repod.0107441](https://doi.org/10.18150/repod.0107441)
- 14 pacientes com esquizofrenia paranoide + 14 controles saudáveis, repouso de olhos fechados.
- 19 canais (sistema 10-20), 250 Hz, referência entre Fz e Cz (não consta no cabeçalho EDF).

### Depression_dataset

- Mumtaz, W. (2016). *MDD Patients and Healthy Controls EEG Data (New)*. figshare.
  [doi:10.6084/m9.figshare.4244171.v2](https://doi.org/10.6084/m9.figshare.4244171.v2)
- Pacientes com MDD (`MDD`) e controles saudáveis (`H`), em três condições: olhos fechados (`EC`),
  olhos abertos (`EO`) e tarefa P300 (`TASK`).
- 256 Hz, referência nas orelhas interligadas (linked ears).
- Contém arquivos duplicados byte a byte; deduplique antes de qualquer análise.
- Dos 193 arquivos listados, 12 nunca ficaram disponíveis para download (6 deles EC); o download
  completo tem 181 arquivos. Ver [docs/01_auditoria.md](docs/01_auditoria.md).

## Como rodar

Cada etapa é um comando, que roda os passos dela em ordem e para no primeiro erro (`pipeline/executar.py`).
Para treinar o DTSF numa máquina com GPU NVIDIA, acrescente `--dispositivo cuda` às etapas 07 e 09
([docs/07_DTSF.md](docs/07_DTSF.md#gpu)). `--processos` existe nas etapas 07, 08 e 09. Um passo sozinho continua
disponível, por exemplo `venv/bin/python -m pipeline.e07_DTSF.avaliar`.

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -m pytest tests
venv/bin/python -m pipeline.e01_auditoria      # auditoria das gravações EC → outputs/01_auditoria/
venv/bin/python -m pipeline.e02_harmonizacao   # harmonização das gravações incluídas → outputs/02_harmonizacao/
venv/bin/python -m pipeline.e03_janelas        # filtro 2–30 Hz, z-score e índice de janelas → outputs/03_janelas/
venv/bin/python -m pipeline.e04_features       # PSD de Welch e as 76 features de banda → outputs/04_features/
venv/bin/python -m pipeline.e05_folds          # partições 5 × 10 por pessoa → outputs/05_folds/
venv/bin/python -m pipeline.e06_LR_psd         # regressão logística → outputs/06_LR_psd/
venv/bin/python -m pipeline.e07_DTSF           # caches, os 6 modelos DTSF (retoma) e o resumo → outputs/07_DTSF/
venv/bin/python -m pipeline.e08_classicos      # características, 9 baselines (retoma) e o resumo → outputs/08_classicos/
venv/bin/python -m pipeline.e09_investigacao   # datas, SHAP, erros e lote (retoma) → outputs/09_investigacao/
venv/bin/python -m pipeline.e10_resultados     # previsões, métricas e resumos → outputs/10_resultados/ (versionada)
venv/bin/python -m pipeline.e11_graficos       # números, gráficos, tabela do DeLong e sessões → outputs/11_graficos/
```

A etapa 11 lê `outputs/10_resultados/`, então gera os gráficos em qualquer clone, sem treinar nada (só a linha do tempo das gravações precisa dos dados, e é pulada sem eles).

A especificação do experimento está em [docs/00_proposta-tcc.md](docs/00_proposta-tcc.md). Pastas de `docs/` e `outputs/` levam o número da etapa (`01_`…`11_`), e os pacotes de `pipeline/` e `tests/` o mesmo número com o prefixo `e` (`e01_`…), porque um módulo Python não pode começar com dígito; `pipeline/avaliacao` é a biblioteca de métricas usada pelas etapas 06–11 e não tem número. `outputs/` não é versionado, com duas exceções: `outputs/10_resultados/`, com as previsões de todos os modelos, para reproduzir os resultados sem treinar ([docs/10_resultados.md](docs/10_resultados.md)), e `outputs/11_graficos/`, com os gráficos principais e suplementares ([docs/11_graficos.md](docs/11_graficos.md)).

## Estado da rodada oficial (14/11/2026)

Os nomes dos 17 modelos estão em [docs/07_DTSF.md](docs/07_DTSF.md#nomenclatura-dos-17-modelos). Os resultados do TCC vêm de uma rodada completa em GPU (6 modelos DTSF × 2 datasets × 50 treinos, mais os baselines clássicos e a LR de 76 bandas), cujas previsões e gráficos estão versionados em `outputs/10_resultados/` e `outputs/11_graficos/`; o resto de `outputs/` não vai para o git. O estado de cada etapa está no doc dela. Os hiperparâmetros ficam em constantes do código, a semente e as janelas por pessoa em `pipeline/constantes.py`, e, a cada tarefa, no `.json` de `outputs/07_DTSF/resultados` e de `outputs/08_classicos/resultados`; não há arquivo de configuração separado.

## Resultados por etapa

Cada pasta de `pipeline/` tem um doc em `docs/` com os resultados da última execução:

| Etapa | Doc |
| --- | --- |
| `pipeline/e01_auditoria` | [docs/01_auditoria.md](docs/01_auditoria.md) |
| `pipeline/e02_harmonizacao` | [docs/02_harmonizacao.md](docs/02_harmonizacao.md) |
| `pipeline/e03_janelas` | [docs/03_janelas.md](docs/03_janelas.md) |
| `pipeline/e04_features` | [docs/04_features.md](docs/04_features.md) |
| `pipeline/e05_folds` | [docs/05_folds.md](docs/05_folds.md) |
| `pipeline/e06_LR_psd` | [docs/06_LR_psd.md](docs/06_LR_psd.md) |
| `pipeline/e07_DTSF` | [docs/07_DTSF.md](docs/07_DTSF.md) |
| `pipeline/e08_classicos` | [docs/08_classicos.md](docs/08_classicos.md) |
| `pipeline/e09_investigacao` | [docs/09_investigacao.md](docs/09_investigacao.md) |
| `pipeline/e10_resultados` | [docs/10_resultados.md](docs/10_resultados.md) |
| `pipeline/e11_graficos` | [docs/11_graficos.md](docs/11_graficos.md) |
| `pipeline/avaliacao` (biblioteca) | [docs/avaliacao.md](docs/avaliacao.md) |
