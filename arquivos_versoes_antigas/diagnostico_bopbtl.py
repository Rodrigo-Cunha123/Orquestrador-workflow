"""
DIAGNÓSTICO DO BOPBTL (diagnostico_bopbtl.py)

O que faz: roda o BOPBTL em UMA imagem, de três formas, e mostra o erro completo:
    A) exatamente como o orquestrador chama (mostra o traceback inteiro);
    B) pela API de 'predictions', que devolve o status e os LOGS do próprio modelo;
    C) igual à B, mas sem a detecção de arranhões (with_scratch=False).
Por que: o orquestrador só guarda a frase do erro. O traceback diz se a falha é do modelo
(servidor) ou da biblioteca (seu computador); o log do modelo diz o motivo.
O que NÃO faz: não altera nenhum arquivo e não grava nada no seu log.

COMO USAR: coloque na mesma pasta do orquestrador.py (já com a versão preenchida) e rode:
    python diagnostico_bopbtl.py
"""
import traceback

import replicate
import orquestrador_v4 as o

IMAGEM = "entradas_padronizadas/brasiliana_0001.png"   # a que falhou
cfg = o.MODELOS["bopbtl"]
versao = cfg["referencia"].split(":")[1]


def rodar_como_predicao(parametros, rotulo):
    print(f"\n=== {rotulo} | parâmetros: {parametros} ===")
    try:
        with open(IMAGEM, "rb") as f:
            predicao = replicate.predictions.create(
                version=versao, input={cfg["campo_imagem"]: f, **parametros})
        predicao.wait()
        print("status:", predicao.status)
        print("erro  :", predicao.error)
        print("saída :", predicao.output)
        print("--- logs do modelo (últimas linhas) ---")
        print("\n".join((predicao.logs or "(sem logs)").splitlines()[-25:]))
    except Exception:
        traceback.print_exc()


print(f"=== A) como o orquestrador chama | parâmetros: {cfg['parametros']} ===")
try:
    with open(IMAGEM, "rb") as f:
        saida = replicate.run(cfg["referencia"], input={cfg["campo_imagem"]: f, **cfg["parametros"]})
    print("OK. Tipo da saída:", type(saida))
except Exception:
    traceback.print_exc()

rodar_como_predicao(cfg["parametros"], "B) predição, parâmetros atuais")
rodar_como_predicao({**cfg["parametros"], "with_scratch": False}, "C) predição, sem with_scratch")