"""Um comando por etapa: `python -m pipeline.<etapa>` roda os passos em ordem (pipeline/executar.py)."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

from pipeline import executar as ex


def _capturar(monkeypatch, codigos=()):
    chamadas, codigos = [], list(codigos)

    def falso(comando, log):
        chamadas.append((comando[2], comando[3:], log))
        return codigos.pop(0) if codigos else 0

    monkeypatch.setattr(ex, "_rodar", falso)
    return chamadas


def test_opcoes_vao_so_para_os_passos_que_aceitam(monkeypatch):
    chamadas = _capturar(monkeypatch)
    ex.etapa("07", ["--dispositivo", "cuda", "--processos", "14"])
    args = {modulo.rsplit(".", 1)[1]: a for modulo, a, _ in chamadas}
    assert list(args) == ["dados", "dados_dtsf", "rodar", "avaliar"]
    assert args["rodar"] == ["--dispositivo", "cuda", "--processos", "14"]
    assert args["dados"] == args["avaliar"] == []


def test_sem_opcoes_cada_script_usa_o_proprio_padrao(monkeypatch):
    chamadas = _capturar(monkeypatch)
    ex.etapa("09", [])
    assert all(a == [] for _, a, _ in chamadas)


def test_para_no_primeiro_erro(monkeypatch):
    chamadas = _capturar(monkeypatch, codigos=[0, 3])
    with pytest.raises(SystemExit) as erro:
        ex.etapa("07", [])
    assert erro.value.code == 3 and len(chamadas) == 2


def test_opcao_que_a_etapa_nao_tem_e_erro(monkeypatch):
    chamadas = _capturar(monkeypatch)
    with pytest.raises(SystemExit):
        ex.etapa("01", ["--dispositivo", "cuda"])
    assert not chamadas


def test_todo_passo_existe():
    for passos in ex.ETAPAS.values():
        for p in passos:
                assert importlib.util.find_spec(p.modulo), p.modulo


def test_log_acumula_a_saida(tmp_path, capfd):
    log = tmp_path / "sub" / "log.txt"
    comando = [ex.sys.executable, "-c", "print('oi')"]
    assert ex._rodar(comando, log) == 0 and ex._rodar(comando, log) == 0
    assert log.read_text() == "oi\noi\n" and capfd.readouterr().out == "oi\noi\n"


def test_etapa_06_roda_a_lr_e_a_checagem_por_sessao(monkeypatch):
    chamadas = _capturar(monkeypatch)
    ex.etapa("06", [])
    assert [m.rsplit(".", 1)[1] for m, _, _ in chamadas] == ["lr", "checagem_lote"]


def test_passo_sem_o_arquivo_que_exige_e_pulado(monkeypatch, tmp_path, capsys):
    chamadas = _capturar(monkeypatch)
    monkeypatch.chdir(tmp_path)                       # clone sem os dados: não há manifesto da etapa 02
    ex.etapa("11", [])
    assert [m.rsplit(".", 1)[1] for m, _, _ in chamadas] == ["numeros", "graficos", "delong"]
    assert "pulado" in capsys.readouterr().out
