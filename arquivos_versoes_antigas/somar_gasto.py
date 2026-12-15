# somar_gasto_replicate.py
# O que faz: lista as execuções da sua conta no Replicate e soma, por modelo,
# quantas execuções houve e quantos segundos de GPU foram cobrados.
# Por que: o painel não mostra o gasto por modelo.
# O que não faz: não converte em dólares, porque o preço por segundo depende da GPU de cada modelo.
import os, requests
from collections import defaultdict
from dotenv import load_dotenv

load_dotenv(override=True)
cabecalho = {"Authorization": f"Bearer {os.getenv('REPLICATE_API_TOKEN')}"}

DATA_INICIO = "2026-11-12"   # primeiro dia dos testes
DATA_FIM = "2026-12-13"    # dia seguinte ao último

execucoes = defaultdict(int)
segundos = defaultdict(float)
url = "https://api.replicate.com/v1/predictions"

while url:
    resposta = requests.get(url, headers=cabecalho).json()
    for p in resposta["results"]:
        dia = p["created_at"][:10]
        if not (DATA_INICIO <= dia < DATA_FIM):
            continue
        modelo = p.get("model", "?")
        execucoes[modelo] += 1
        segundos[modelo] += (p.get("metrics") or {}).get("predict_time", 0)
    url = resposta.get("next")

for modelo in execucoes:
    print(f"{modelo} | {execucoes[modelo]} execuções | {segundos[modelo]:.0f} s de GPU")