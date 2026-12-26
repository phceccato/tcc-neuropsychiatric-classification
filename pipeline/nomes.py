"""Nomes dos 17 modelos do TCC.

Todos os identificadores estão em inglês e são os usados para ler e gravar resultados (pastas, arquivos e coluna
`modelo`). Etapa 07 (DTSF): DTSF_FA (principal, com Frequency Attention), DTSF (sem FA), DTSF_Lite (versão compacta)
e as ablações do DTSF_Lite. Etapa 08: LR, RF e KNN × {Temporal, Spectral, Combined}. Etapa 06: LR_PSD_Absolute e
LR_PSD_Relative.

Aqui `DTSF` é o nome do modelo sem FA com as dimensões do artigo. A arquitetura em geral (a família dos seis modelos
da etapa 07) continua sendo chamada de "DTSF" no texto; no código o modelo é sempre escrito `DTSF`.
"""
from __future__ import annotations

# modalidade das características dos clássicos (chaves internas, em português) -> sufixo do nome do modelo
MODALIDADES_EN = {"temporal": "Temporal", "espectral": "Spectral", "combinado": "Combined"}
MODALIDADE_DE_NOME = {en: pt for pt, en in MODALIDADES_EN.items()}
# conjunto de características da LR de 76 bandas (coluna `features` do resumo da etapa 06) -> nome do modelo
LR_PSD = {"absolutas": "LR_PSD_Absolute", "relativas": "LR_PSD_Relative"}


# identificador interno -> nome exibido nas figuras (só texto desenhado; pastas, arquivos e colunas usam o identificador)
DISPLAY_NAMES = {
    "DTSF_FA": "DTSF+FA",
    "DTSF": "DTSF",
    "DTSF_Lite": "DTSF-Lite",
    "DTSF_Lite_NoMixup": "DTSF-Lite (No Mixup)",
    "DTSF_Lite_SpectralOnly": "DTSF-Lite (Spectral)",
    "DTSF_Lite_TemporalOnly": "DTSF-Lite (Temporal)",
    "LR_Temporal": "LR (Temporal)",
    "LR_Spectral": "LR (Spectral)",
    "LR_Combined": "LR (Combined)",
    "RF_Temporal": "RF (Temporal)",
    "RF_Spectral": "RF (Spectral)",
    "RF_Combined": "RF (Combined)",
    "KNN_Temporal": "KNN (Temporal)",
    "KNN_Spectral": "KNN (Spectral)",
    "KNN_Combined": "KNN (Combined)",
    "LR_PSD_Absolute": "LR (Absolute PSD)",
    "LR_PSD_Relative": "LR (Relative PSD)",
}


def display_name(identificador: str) -> str:
    """O nome exibido de um modelo nas figuras (o próprio identificador, se não estiver em `DISPLAY_NAMES`)."""
    return DISPLAY_NAMES.get(identificador, identificador)


def nome_classico(classificador: str, modalidade: str) -> str:
    """O nome de um baseline clássico: `nome_classico("LR", "espectral")` → "LR_Spectral"."""
    return f"{classificador}_{MODALIDADES_EN[modalidade]}"

