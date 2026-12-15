"""
AVALIAÇÃO DA TRIAGEM  -  compara o diagnóstico do VLM com os seus rótulos manuais

Dois modos (escolha em MODO ou na linha de comando):

  python avaliar_triagem.py sortear
      Sorteia a amostra de TESTE (estratificada por categoria, sem as imagens usadas para
      ajustar o prompt) e salva em amostra_teste.txt. Imprime a lista pronta para colar em
      IMAGENS_DO_TESTE no triagem.py.

  python avaliar_triagem.py avaliar
      Lê a planilha de curadoria (CSV) e o log da triagem e calcula:
        - cobertura dos danos que você rotulou (recall), no total e por categoria;
        - cobertura por GRUPO de roteamento (estrutura / cor / textura), que é o que de fato
          decide quais ferramentas o orquestrador chama;
        - acerto do dano principal (métrica secundária) e matriz de confusão;
        - quantas imagens acionam cada etapa, distribuição de severidade, tokens e custo.
      Tudo é calculado de duas formas: ESTRITA (desbotamento e descoloração separados) e
      FUNDIDA (tratados como o mesmo dano), já que ambos usam a mesma etapa de cor.

O que este script deliberadamente NÃO faz:
    - Não calcula PRECISÃO: seus rótulos são principal + secundários, não a lista completa
      de danos. Um dano apontado pelo VLM e ausente dos rótulos pode ser real. Por isso
      aparece só como "acionamentos sem rótulo correspondente" (informativo, não é erro).
    - Não chama nenhuma API e não gasta créditos.
    - Não altera a planilha nem o log.

Como a avaliação é honesta: as imagens usadas para ajustar o prompt (IMAGENS_DE_AJUSTE) ficam
FORA da avaliação, para não avaliar nas mesmas imagens em que o prompt foi calibrado.
"""

import os
import re
import csv
import sys
import json
import math
import random
import difflib
import unicodedata
from collections import Counter, defaultdict

# ------------------- EDITE AQUI -------------------
MODO = "avaliar"                       # "sortear" ou "avaliar"
ARQUIVO_PLANILHA = "planilha_curadoria_dataset_-_Curadoria.csv"   # exportada do Google Sheets
ARQUIVO_LOG_TRIAGEM = "log_triagem.csv"
VERSAO_PROMPT = "v4.0_checklist__gpt-4o-mini__inteira"
PASTA_DATASET = "dataset"              # usada só no sorteio, para descobrir a extensão dos arquivos

SEVERIDADE_MINIMA = 2                  # mesmo limiar do orquestrador: só danos >= 2 acionam etapas

# Imagens já usadas para calibrar o prompt (nomes SEM extensão). Ficam fora da avaliação.
IMAGENS_DE_AJUSTE = [
    "kaggle_rosto_0001", "kaggle_rosto_0011", "wikimedia_0046", "wikimedia_0077",
    "wikimedia_0081", "wikimedia_0185", "wikimedia_0186",
]
AVALIAR_TAMBEM_AJUSTE = False          # True = inclui as de ajuste (só para ver, não para relatar)

# Para COMPARAR versões nas MESMAS imagens (ex.: v3.2 x v4 nas 30 imagens estruturais), aponte
# para um arquivo com um nome por linha (com ou sem extensão). Vazio = avalia tudo que está no log.
ARQUIVO_SOMENTE_ESTAS = "lista_estruturais_30.txt"             # ex.: "lista_estruturais_30.txt"

N_TESTE = 40                           # tamanho da amostra de teste
SEMENTE = 2026                         # semente fixa: o sorteio é reproduzível
ARQUIVO_AMOSTRA = "amostra_teste.txt"

# ⚠️ CONFIRMAR no site da OpenAI (valores de memória, em US$ por milhão de tokens)
PRECO_ENTRADA_POR_MILHAO_USD = 0.15
PRECO_SAIDA_POR_MILHAO_USD = 0.60
# ----------------------------------------------------

CATEGORIAS = ["Rasgo", "Mancha", "Desbotamento", "Baixa resolução",
              "Ruído/Granulação", "Dobra/Vinco", "Descoloração", "Outro"]
MULTIPLOS = "Múltiplos danos"           # rótulo do dataset, não é um dano em si
NOME_FUNDIDO = "Tonal (desbotamento+descoloração)"
CATEGORIAS_FUNDIDAS = ("Desbotamento", "Descoloração")

# Mesmos grupos do orquestrador
GRUPOS = {
    "estrutura": {"Rasgo", "Dobra/Vinco", "Mancha"},
    "cor": {"Desbotamento", "Descoloração"},
    "textura": {"Ruído/Granulação", "Baixa resolução"},
}

EXTENSOES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")

# Variações que aparecem na planilha, já sem acento e em minúsculas.
# Se quiser mudar a interpretação de algum termo, é aqui.
SINONIMOS = {
    "ruido": "Ruído/Granulação", "granulacao": "Ruído/Granulação", "granulado": "Ruído/Granulação",
    "ruido/granulado": "Ruído/Granulação", "ruido/granulacao": "Ruído/Granulação",
    "dobra": "Dobra/Vinco", "vinco": "Dobra/Vinco", "vinco/dobra": "Dobra/Vinco",
    "desfoque/movimento": "Baixa resolução",   # ⚠️ decisão: desfoque tratado como falta de nitidez
}
# Termos que NÃO são mapeados (ex.: "baixa qualidade") são ignorados e listados no relatório.


# ----------------------------------------------------------------------
# UTILIDADES
# ----------------------------------------------------------------------
def simplificar(texto):
    """Minúsculas, sem acento, sem parênteses e sem espaços sobrando."""
    t = unicodedata.normalize("NFKD", texto or "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    t = re.sub(r"\(.*?\)", "", t)
    return re.sub(r"\s+", " ", t).strip()


_CHAVES = {simplificar(c): c for c in CATEGORIAS}


def normalizar_rotulo(texto):
    """Devolve a categoria oficial para um texto da planilha, ou None se não reconhecer."""
    t = simplificar(texto)
    if not t:
        return None
    if t in _CHAVES:
        return _CHAVES[t]
    if t in SINONIMOS:
        return SINONIMOS[t]
    parecidos = difflib.get_close_matches(t, list(_CHAVES) + list(SINONIMOS), n=1, cutoff=0.8)  # erros de digitação
    if parecidos:
        p = parecidos[0]
        return _CHAVES.get(p) or SINONIMOS.get(p)
    return None


def remover_extensao(nome):
    base, ext = os.path.splitext(nome.strip())
    return base if ext.lower() in EXTENSOES else nome.strip()


def intervalo_wilson(acertos, total, z=1.96):
    """Intervalo de confiança de 95% para uma proporção (adequado para amostras pequenas)."""
    if total == 0:
        return 0.0, 0.0
    p = acertos / total
    denominador = 1 + z * z / total
    centro = (p + z * z / (2 * total)) / denominador
    margem = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominador
    return max(0.0, centro - margem), min(1.0, centro + margem)


def formatar_proporcao(acertos, total):
    if total == 0:
        return "n/d (0 casos)"
    baixo, alto = intervalo_wilson(acertos, total)
    return f"{acertos}/{total} = {100 * acertos / total:.0f}%  (IC95%: {100 * baixo:.0f}–{100 * alto:.0f}%)"


def fundir(categoria, fundir_cor):
    return NOME_FUNDIDO if (fundir_cor and categoria in CATEGORIAS_FUNDIDAS) else categoria


# ----------------------------------------------------------------------
# LEITURA DOS DADOS
# ----------------------------------------------------------------------
def ler_rotulos():
    """
    Lê a planilha (a linha do cabeçalho é detectada sozinha) e devolve
    ({nome_sem_extensao: {"principal", "todos"}}, lista_de_termos_nao_reconhecidos).

    Para "Múltiplos danos", os danos reais estão na coluna de secundários; então o conjunto
    de rótulos é só o que está lá e o acerto do principal não se aplica.
    """
    with open(ARQUIVO_PLANILHA, newline="", encoding="utf-8-sig") as f:
        linhas = list(csv.reader(f))
    posicao = next((i for i, l in enumerate(linhas[:10]) if "Nome do arquivo" in l), None)
    if posicao is None:
        raise RuntimeError("Cabeçalho com 'Nome do arquivo' não encontrado nas 10 primeiras linhas.")

    cabecalho = linhas[posicao]
    col_nome = cabecalho.index("Nome do arquivo")
    col_principal = cabecalho.index("Tipo de dano predominante")
    col_secundarios = cabecalho.index("Danos secundários")

    rotulos, nao_reconhecidos = {}, Counter()
    for linha in linhas[posicao + 1:]:
        if len(linha) <= max(col_nome, col_principal, col_secundarios) or not linha[col_nome].strip():
            continue
        nome = remover_extensao(linha[col_nome])
        texto_principal = linha[col_principal].strip()

        secundarios = set()
        for parte in re.split(r"[,;]|\se\s", linha[col_secundarios]):
            if not parte.strip():
                continue
            categoria = normalizar_rotulo(parte)
            if categoria:
                secundarios.add(categoria)
            else:
                nao_reconhecidos[parte.strip()] += 1

        if simplificar(texto_principal) == simplificar(MULTIPLOS):
            principal, todos = MULTIPLOS, set(secundarios)
        else:
            principal = normalizar_rotulo(texto_principal)
            if principal is None:
                nao_reconhecidos[texto_principal] += 1
            todos = ({principal} if principal else set()) | secundarios
        rotulos[nome] = {"principal": principal, "todos": todos}
    return rotulos, nao_reconhecidos


def ler_triagem():
    """Devolve {nome_sem_extensao: linha} só da versão de prompt escolhida (a última linha vence)."""
    if not os.path.exists(ARQUIVO_LOG_TRIAGEM):
        raise FileNotFoundError(f"'{ARQUIVO_LOG_TRIAGEM}' não encontrado.")
    obrigatorias = {"arquivo", "versao_prompt", "danos_encontrados", "dano_predominante"}
    resultado = {}
    with open(ARQUIVO_LOG_TRIAGEM, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        faltando = obrigatorias - set(leitor.fieldnames or [])
        if faltando:
            raise RuntimeError(f"Colunas ausentes no log da triagem: {sorted(faltando)}")
        for linha in leitor:
            if linha["versao_prompt"] == VERSAO_PROMPT:
                resultado[remover_extensao(linha["arquivo"])] = linha
    return resultado


def montar_imagens(rotulos, triagem):
    """Une rótulo e diagnóstico por imagem, já aplicando a exclusão das imagens de ajuste."""
    imagens, sem_rotulo = [], []
    somente = None
    if ARQUIVO_SOMENTE_ESTAS:
        with open(ARQUIVO_SOMENTE_ESTAS, encoding="utf-8") as f:
            somente = {remover_extensao(l) for l in f if l.strip()}
    for nome, linha in sorted(triagem.items()):
        if somente is not None and nome not in somente:
            continue
        if not AVALIAR_TAMBEM_AJUSTE and nome in IMAGENS_DE_AJUSTE:
            continue
        if nome not in rotulos:
            sem_rotulo.append(nome)
            continue
        danos = json.loads(linha["danos_encontrados"])
        severidades = {}
        for d in danos:
            severidades[d["categoria"]] = max(severidades.get(d["categoria"], 0), int(d["severidade"]))
        imagens.append({
            "nome": nome,
            "principal": rotulos[nome]["principal"],
            "rotulados": rotulos[nome]["todos"],
            "vlm_severidades": severidades,
            "vlm_principal": linha["dano_predominante"],
            "prompt_tokens": int(linha.get("prompt_tokens") or 0),
            "completion_tokens": int(linha.get("completion_tokens") or 0),
        })
    return imagens, sem_rotulo


# ----------------------------------------------------------------------
# MÉTRICAS
# ----------------------------------------------------------------------
def calcular_metricas(imagens, fundir_cor):
    por_categoria = defaultdict(lambda: [0, 0])      # categoria -> [encontrados, rotulados]
    total_encontrados = total_rotulados = 0
    principal_cobertura = [0, 0]
    principal_exato = [0, 0]
    multiplos_principal_nos_rotulos = [0, 0]
    confusao = defaultdict(Counter)

    for img in imagens:
        vlm_acionados = {fundir(c, fundir_cor) for c, s in img["vlm_severidades"].items() if s >= SEVERIDADE_MINIMA}
        rotulados = {fundir(c, fundir_cor) for c in img["rotulados"]}

        for categoria in rotulados:
            achou = categoria in vlm_acionados
            por_categoria[categoria][1] += 1
            por_categoria[categoria][0] += int(achou)
            total_rotulados += 1
            total_encontrados += int(achou)

        principal = img["principal"]
        vlm_principal = fundir(img["vlm_principal"], fundir_cor)
        if principal == MULTIPLOS:
            multiplos_principal_nos_rotulos[1] += 1
            multiplos_principal_nos_rotulos[0] += int(vlm_principal in rotulados)
        elif principal:
            principal = fundir(principal, fundir_cor)
            principal_cobertura[1] += 1
            principal_cobertura[0] += int(principal in vlm_acionados)
            principal_exato[1] += 1
            principal_exato[0] += int(vlm_principal == principal)
            confusao[principal][vlm_principal] += 1

    return {
        "recall_total": (total_encontrados, total_rotulados),
        "por_categoria": dict(por_categoria),
        "principal_cobertura": principal_cobertura,
        "principal_exato": principal_exato,
        "multiplos": multiplos_principal_nos_rotulos,
        "confusao": confusao,
    }


def metricas_por_grupo(imagens):
    """
    Para cada grupo de roteamento: das imagens que você rotulou com algum dano do grupo,
    em quantas o VLM acionou o grupo? E quantas imagens acionam o grupo no total?
    """
    resultado = {}
    for grupo, categorias in GRUPOS.items():
        com_rotulo = acertou = acionadas = acionadas_sem_rotulo = 0
        for img in imagens:
            acionou = any(s >= SEVERIDADE_MINIMA and c in categorias for c, s in img["vlm_severidades"].items())
            tem_rotulo = bool(img["rotulados"] & categorias)
            acionadas += int(acionou)
            if tem_rotulo:
                com_rotulo += 1
                acertou += int(acionou)
            elif acionou:
                acionadas_sem_rotulo += 1
        resultado[grupo] = {"recall": (acertou, com_rotulo), "acionadas": acionadas,
                            "sem_rotulo": acionadas_sem_rotulo}
    return resultado


# ----------------------------------------------------------------------
# RELATÓRIO
# ----------------------------------------------------------------------
def imprimir_bloco_metricas(titulo, m):
    print(f"\n=== {titulo} ===")
    print(f"Danos rotulados encontrados (severidade >= {SEVERIDADE_MINIMA}): {formatar_proporcao(*m['recall_total'])}")
    print("Por categoria (cobertura dos danos rotulados):")
    for categoria, (achados, total) in sorted(m["por_categoria"].items(), key=lambda x: -x[1][1]):
        print(f"   {categoria:<36} {formatar_proporcao(achados, total)}")
    print(f"Seu dano principal aparece entre os acionados: {formatar_proporcao(*m['principal_cobertura'])}")
    print(f"Principal exato (métrica secundária, com viés para dano global): {formatar_proporcao(*m['principal_exato'])}")
    if m["multiplos"][1]:
        print(f"'Múltiplos danos': principal do VLM está entre os seus rótulos: {formatar_proporcao(*m['multiplos'])}")


def imprimir_matriz(confusao, caminho_csv):
    linhas_rotulo = sorted(confusao)
    colunas = sorted({c for cont in confusao.values() for c in cont})
    print("\nMatriz de confusão do dano principal (linhas = seu rótulo; colunas = principal do VLM):")
    cabecalho = ["rotulo \\ vlm"] + colunas
    print("   " + " | ".join(f"{c[:14]:<14}" for c in cabecalho))
    with open(caminho_csv, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow(cabecalho)
        for rotulo in linhas_rotulo:
            valores = [confusao[rotulo].get(c, 0) for c in colunas]
            escritor.writerow([rotulo] + valores)
            print("   " + " | ".join(f"{str(x)[:14]:<14}" for x in [rotulo] + valores))
    print(f"(salva em {caminho_csv})")


def salvar_detalhe_por_imagem(imagens, caminho_csv):
    """Uma linha por imagem, para você abrir no Excel e olhar os casos que o VLM errou."""
    with open(caminho_csv, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow(["arquivo", "rotulo_principal", "rotulos_todos", "vlm_principal",
                           "vlm_acionados_sev>=min", "vlm_todos_com_severidade",
                           "faltou_estrito", "faltou_fundido", "acerto_principal_estrito"])
        for img in imagens:
            acionados = {c for c, s in img["vlm_severidades"].items() if s >= SEVERIDADE_MINIMA}
            faltou_estrito = sorted(img["rotulados"] - acionados)
            acionados_f = {fundir(c, True) for c in acionados}
            faltou_fundido = sorted({fundir(c, True) for c in img["rotulados"]} - acionados_f)
            acerto = "" if img["principal"] in (MULTIPLOS, None) else int(img["vlm_principal"] == img["principal"])
            escritor.writerow([
                img["nome"], img["principal"], "; ".join(sorted(img["rotulados"])), img["vlm_principal"],
                "; ".join(sorted(acionados)),
                "; ".join(f"{c}:{s}" for c, s in sorted(img["vlm_severidades"].items())),
                "; ".join(faltou_estrito), "; ".join(faltou_fundido), acerto])
    print(f"Detalhe por imagem salvo em {caminho_csv}")


def avaliar():
    rotulos, nao_reconhecidos = ler_rotulos()
    triagem = ler_triagem()
    imagens, sem_rotulo = montar_imagens(rotulos, triagem)

    print(f"Planilha: {len(rotulos)} imagens rotuladas | triagem ({VERSAO_PROMPT}): {len(triagem)} imagens")
    print(f"Avaliadas agora: {len(imagens)}"
          f"{'' if AVALIAR_TAMBEM_AJUSTE else f' (excluídas as {len(IMAGENS_DE_AJUSTE)} imagens de ajuste)'}")
    if AVALIAR_TAMBEM_AJUSTE:
        print("⚠️ As imagens de ajuste estão incluídas: NÃO use estes números como resultado do TCC.")
    if sem_rotulo:
        print(f"⚠️ Sem rótulo na planilha: {sem_rotulo[:10]}{'...' if len(sem_rotulo) > 10 else ''}")
    if nao_reconhecidos:
        print(f"⚠️ Termos da planilha não reconhecidos (ignorados): {dict(nao_reconhecidos)}")
    if not imagens:
        print("Nenhuma imagem para avaliar.")
        return
    if len(imagens) < 30:
        print("⚠️ Menos de 30 imagens: os intervalos de confiança serão largos.")

    imprimir_bloco_metricas("ESTRITA (desbotamento e descoloração separados)", calcular_metricas(imagens, False))
    imprimir_bloco_metricas("FUNDIDA (desbotamento = descoloração)", calcular_metricas(imagens, True))

    print(f"\n=== COBERTURA POR GRUPO DE ROTEAMENTO (o que decide as ferramentas) ===")
    for grupo, r in metricas_por_grupo(imagens).items():
        print(f"{grupo:<10} rotulado e acionado: {formatar_proporcao(*r['recall'])}")
        print(f"{'':<10} imagens que acionam a etapa: {r['acionadas']}/{len(imagens)}"
              f" ({100 * r['acionadas'] / len(imagens):.0f}%) | sem rótulo correspondente: {r['sem_rotulo']}"
              f"  (informativo; os rótulos não são exaustivos)")

    severidades = Counter(s for img in imagens for s in img["vlm_severidades"].values())
    total_danos = sum(severidades.values())
    print("\nDistribuição de severidade dos danos apontados: " +
          ", ".join(f"nível {n}: {severidades.get(n, 0)} ({100 * severidades.get(n, 0) / max(total_danos, 1):.0f}%)"
                    for n in (1, 2, 3)))

    tokens_entrada = sum(i["prompt_tokens"] for i in imagens)
    tokens_saida = sum(i["completion_tokens"] for i in imagens)
    custo = tokens_entrada / 1e6 * PRECO_ENTRADA_POR_MILHAO_USD + tokens_saida / 1e6 * PRECO_SAIDA_POR_MILHAO_USD
    print(f"Tokens: {tokens_entrada} de entrada + {tokens_saida} de saída ≈ US$ {custo:.3f} "
          f"(preços a confirmar; média de {tokens_entrada // len(imagens)} tokens de entrada por imagem)")

    print()
    imprimir_matriz(calcular_metricas(imagens, False)["confusao"], f"matriz_confusao_{VERSAO_PROMPT}.csv")
    salvar_detalhe_por_imagem(imagens, f"avaliacao_por_imagem_{VERSAO_PROMPT}.csv")


# ----------------------------------------------------------------------
# SORTEIO DA AMOSTRA DE TESTE
# ----------------------------------------------------------------------
def mapa_nome_para_arquivo():
    """{nome_sem_extensao: nome_com_extensao} lido da pasta do dataset."""
    if not os.path.isdir(PASTA_DATASET):
        return {}
    return {os.path.splitext(f)[0]: f for f in os.listdir(PASTA_DATASET) if f.lower().endswith(EXTENSOES)}


def sortear():
    """
    Amostra estratificada: mesmo número de imagens por categoria do seu rótulo principal
    (as sobras do N_TESTE vão para categorias sorteadas). 'Outro' fica de fora, pois não é roteável.
    """
    rotulos, _ = ler_rotulos()
    candidatas = defaultdict(list)
    for nome, r in rotulos.items():
        if nome in IMAGENS_DE_AJUSTE or r["principal"] in (None, "Outro"):
            continue
        candidatas[r["principal"]].append(nome)

    gerador = random.Random(SEMENTE)
    categorias = sorted(candidatas)
    cota, sobra = divmod(N_TESTE, len(categorias))
    extras = set(gerador.sample(categorias, sobra))

    escolhidas = []
    print(f"Sorteio estratificado (semente {SEMENTE}):")
    for categoria in categorias:
        quantidade = min(cota + (1 if categoria in extras else 0), len(candidatas[categoria]))
        sorteadas = gerador.sample(sorted(candidatas[categoria]), quantidade)
        escolhidas.extend(sorteadas)
        print(f"   {categoria:<20} {quantidade} de {len(candidatas[categoria])} disponíveis")

    arquivos = mapa_nome_para_arquivo()
    if not arquivos:
        print(f"⚠️ Pasta '{PASTA_DATASET}' não encontrada: os nomes abaixo estão SEM extensão.")
    nomes_finais = sorted(arquivos.get(n, n) for n in escolhidas)

    with open(ARQUIVO_AMOSTRA, "w", encoding="utf-8") as f:
        f.write("\n".join(nomes_finais) + "\n")
    print(f"\n{len(nomes_finais)} imagens salvas em {ARQUIVO_AMOSTRA}")
    print("\nCole isto em IMAGENS_DO_TESTE no triagem.py (e use processar_lote(\"dataset\", IMAGENS_DO_TESTE)):")
    print("IMAGENS_DO_TESTE = [")
    for n in nomes_finais:
        print(f'    "{n}",')
    print("]")


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else MODO
    if modo == "sortear":
        sortear()
    elif modo == "avaliar":
        avaliar()
    else:
        print("Use:  python avaliar_triagem.py sortear   ou   python avaliar_triagem.py avaliar")
