"""Um comando por etapa: `python -m pipeline.<etapa>` roda os passos da etapa em ordem e para no primeiro erro.

`--dispositivo` e `--processos` só existem nas etapas que têm um passo que os aceita, e só vão para esses passos.
Os passos com `log` acumulam a saída no arquivo (o que antes era `2>&1 | tee -a`). Cada script continua podendo
ser chamado sozinho, com as suas próprias opções.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


class Passo(NamedTuple):
    modulo: str
    opcoes: tuple[str, ...] = ()
    log: str | None = None
    requer: str | None = None   # arquivo de entrada; sem ele o passo é pulado, com aviso


TREINO = ("dispositivo", "processos")


def _passos(pacote: str, *passos) -> list[Passo]:
    return [Passo(f"pipeline.{pacote}.{p}") if isinstance(p, str) else Passo(f"pipeline.{pacote}.{p[0]}", *p[1:])
            for p in passos]


ETAPAS = {
    "01": _passos("e01_auditoria", "auditar_ec"),
    "02": _passos("e02_harmonizacao", "harmonizar"),
    "03": _passos("e03_janelas", "janelas"),
    "04": _passos("e04_features", "psd"),
    "05": _passos("e05_folds", "folds"),
    "06": _passos("e06_LR_psd", "lr", "checagem_lote"),
    "07": _passos("e07_DTSF", "dados", "dados_dtsf",
                  ("rodar", TREINO, "outputs/07_DTSF/log_dtsf.txt"),
                  ("avaliar", (), "outputs/07_DTSF/log_dtsf_avaliar.txt")),
    "08": _passos("e08_classicos", "caracteristicas",
                  ("rodar", ("processos",), "outputs/08_classicos/log_classicos.txt"),
                  ("avaliar", (), "outputs/08_classicos/log_classicos_avaliar.txt")),
    "09": _passos("e09_investigacao", "datas",
                  ("explicar", TREINO, "outputs/09_investigacao/log_explicacao.txt"),
                  "relatorio_explicacao", "erros",
                  ("lote", TREINO, "outputs/09_investigacao/log_lote.txt")),
    "10": _passos("e10_resultados", "exportar"),
    "11": _passos("e11_graficos", "numeros", "graficos", "delong",
                  ("sessoes", (), None, "outputs/02_harmonizacao/manifesto.csv")),
}


def _rodar(comando: list[str], log: Path | None) -> int:
    if log is None:
        return subprocess.call(comando)
    log.parent.mkdir(parents=True, exist_ok=True)
    ambiente = os.environ | {"PYTHONUNBUFFERED": "1"}
    with open(log, "ab") as arquivo, subprocess.Popen(comando, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                      env=ambiente) as processo:
        while bloco := processo.stdout.read1(65536):
            os.write(1, bloco)
            arquivo.write(bloco)
            arquivo.flush()
    return processo.returncode


def etapa(numero: str, argv: list[str] | None = None) -> None:
    passos = ETAPAS[numero]
    aceitas = {o for p in passos for o in p.opcoes}
    pacote = passos[0].modulo.rsplit(".", 1)[0]
    parser = argparse.ArgumentParser(prog=f"python -m {pacote}", allow_abbrev=False,
                                     description="Passos: " + ", ".join(p.modulo.rsplit(".", 1)[1] for p in passos))
    if "dispositivo" in aceitas:
        parser.add_argument("--dispositivo", choices=["cpu", "cuda"], help="onde treinar o DTSF")
    if "processos" in aceitas:
        parser.add_argument("--processos", type=int, help="processos em paralelo")
    args = vars(parser.parse_args(argv))
    for p in passos:
        opcoes = [x for o in p.opcoes if args.get(o) is not None for x in (f"--{o}", str(args[o]))]
        print(f"\n=== {p.modulo} ===", flush=True)
        if p.requer and not Path(p.requer).exists():
            print(f"pulado: falta {p.requer}", flush=True)
            continue
        codigo = _rodar([sys.executable, "-m", p.modulo, *opcoes], Path(p.log) if p.log else None)
        if codigo:
            sys.exit(codigo)
