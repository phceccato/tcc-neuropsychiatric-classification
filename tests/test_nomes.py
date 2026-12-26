"""Nomes dos 17 modelos (pipeline/nomes.py)."""
from pipeline import nomes
from pipeline.e07_DTSF.redes_dtsf import MODELOS, PRINCIPAL, TIPOS_DTSF
from pipeline.e08_classicos.treino import MODELOS as CLASSICOS


def test_os_17_modelos_com_os_nomes_novos():
    assert TIPOS_DTSF == ("DTSF_FA", "DTSF_Lite", "DTSF", "DTSF_Lite_NoMixup", "DTSF_Lite_SpectralOnly", "DTSF_Lite_TemporalOnly")
    assert PRINCIPAL == "DTSF_FA"
    assert len(CLASSICOS) == 9 and set(CLASSICOS) == {f"{c}_{m}" for c in ("LR", "RF", "KNN")
                                                      for m in ("Temporal", "Spectral", "Combined")}
    assert list(nomes.LR_PSD.values()) == ["LR_PSD_Absolute", "LR_PSD_Relative"]
    assert len(set(TIPOS_DTSF) | set(CLASSICOS) | set(nomes.LR_PSD.values())) == 17


def test_ablacoes_batem_com_o_que_cada_nome_diz():
    """SpectralOnly = sem o ramo temporal; TemporalOnly = sem o ramo espectral."""
    assert not MODELOS["DTSF_Lite_SpectralOnly"].temporal and MODELOS["DTSF_Lite_SpectralOnly"].espectral
    assert not MODELOS["DTSF_Lite_TemporalOnly"].espectral and MODELOS["DTSF_Lite_TemporalOnly"].temporal
    assert not MODELOS["DTSF_Lite_NoMixup"].mixup and MODELOS["DTSF_FA"].fa and not MODELOS["DTSF"].fa


def test_nome_classico():
    assert nomes.nome_classico("LR", "espectral") == "LR_Spectral"
