# gerar_lista_comparacao.py
# O que faz: acha as imagens que têm triagem da v3.2 (log antigo) E da v4 (log atual) e grava os nomes em lista_comparacao.txt.
# Por que: comparar as versões só nas mesmas imagens, para a diferença vir do prompt e não das imagens.
# O que não faz: não avalia nada e não chama a API.
import csv

LOG_V32 = "log_triagem_v3.2_antigo.csv"
LOG_V4 = "log_triagem.csv"
V32 = "v3.2_ancoras_severidade"
V4 = "v4.0_checklist__gpt-4o-mini__inteira"
IMAGENS_DE_AJUSTE = {"wikimedia_0046", "wikimedia_0077", "wikimedia_0081", "wikimedia_0185", "wikimedia_0186"}

def sem_extensao(nome):
    return nome.rsplit(".", 1)[0]

def imagens_da_versao(caminho, versao):
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        return {sem_extensao(l["arquivo"]) for l in csv.DictReader(f) if l["versao_prompt"] == versao}

na_v32 = imagens_da_versao(LOG_V32, V32)
na_v4 = imagens_da_versao(LOG_V4, V4)
em_comum = sorted((na_v32 & na_v4) - IMAGENS_DE_AJUSTE)

with open("lista_comparacao.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(em_comum))

print(f"v3.2: {len(na_v32)} | v4: {len(na_v4)} | em comum (sem as de ajuste): {len(em_comum)}")
print("Só na v3.2 (por exemplo, Kaggle):", len(na_v32 - na_v4))