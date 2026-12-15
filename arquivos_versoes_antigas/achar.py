import csv

# 1. Lê a planilha de forma robusta
planilha = set()
with open("planilha_curadoria_dataset_-_Curadoria.csv", newline="", encoding="utf-8-sig") as f:
    linhas = list(csv.reader(f))
    # Encontra a linha de cabeçalho
    posicao = next((i for i, l in enumerate(linhas[:10]) if "Nome do arquivo" in l), None)
    cabecalho = linhas[posicao]
    col_nome = cabecalho.index("Nome do arquivo")
    
    # Extrai apenas os nomes base
    for linha in linhas[posicao + 1:]:
        if len(linha) > col_nome and linha[col_nome].strip():
            nome_base = linha[col_nome].strip().split('.')[0]
            planilha.add(nome_base)

# 2. Lê o log da triagem
log = set()
with open("log_triagem.csv", newline="", encoding="utf-8-sig") as f:
    for linha in csv.DictReader(f):
        if linha["versao_prompt"] == "v4.0_checklist__gpt-4o-mini__inteira":
            nome_base = linha["arquivo"].strip().split('.')[0]
            log.add(nome_base)

# 3. Cruzamento
faltam = planilha - log
print(f"A imagem que falta é exatamente: {faltam}")