"""
TESTE DE TAMANHO PARA O BOPBTL (diagnostico_tamanhos.py)

O que faz: reduz a MESMA imagem para 1024, 768 e 512 px (lado maior) e manda cada uma ao
BOPBTL com os parâmetros reais do orquestrador, mostrando se passou e, se falhou, o motivo.
Por que: o log mostrou falta de memória da GPU com a imagem de 1440 px. Queremos o MAIOR
tamanho que funciona, para perder o mínimo de detalhe.
O que NÃO faz: não altera o orquestrador nem o seu log. Custo: no máximo 3 chamadas (~US$0,03).
"""
import importlib.util
import os

import replicate
from PIL import Image

NOME_ORQUESTRADOR = "orquestrador_v4.py"     # use o nome real do seu arquivo
IMAGEM = "entradas_padronizadas/brasiliana_0001.png"
TAMANHOS = [1024, 768, 512]

espec = importlib.util.spec_from_file_location("orq", NOME_ORQUESTRADOR)
o = importlib.util.module_from_spec(espec)
espec.loader.exec_module(o)
cfg = o.MODELOS["bopbtl"]
versao = cfg["referencia"].split(":")[1]

for lado in TAMANHOS:
    img = Image.open(IMAGEM).convert("RGB")
    img.thumbnail((lado, lado), Image.Resampling.LANCZOS)
    caminho = f"teste_bopbtl_{lado}.png"
    img.save(caminho)
    print(f"\n=== lado máximo {lado}px | imagem {img.size[0]}x{img.size[1]} | {os.path.getsize(caminho)//1024} KB ===")
    try:
        with open(caminho, "rb") as f:
            p = replicate.predictions.create(version=versao, input={cfg["campo_imagem"]: f, **cfg["parametros"]})
        p.wait()
        print("status:", p.status, "| erro:", p.error)
        linhas = [l for l in (p.logs or "").splitlines() if "out of memory" in l or "Skip" in l]
        print("alertas no log:", linhas or "nenhum")
        if p.status == "succeeded":
            print("saída:", p.output)
    except Exception as erro:
        print("falhou antes de rodar:", erro)