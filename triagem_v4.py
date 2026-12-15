"""
TRIAGEM DE DANOS COM VLM  -  versão 4.0 (checklist por categoria)

O que este arquivo faz:
    1. Prepara a imagem (TIFF/16 bits/CMYK -> RGB sem esticar o contraste).
    2. Envia ao VLM e recebe o checklist em JSON.
    3. Valida a resposta e converte o checklist para o MESMO formato de log da v3.x
       (danos_encontrados = lista de {categoria, evidencia_curta, severidade}), então o
       orquestrador e o avaliar_triagem.py continuam funcionando sem mudanças.

O que ele NÃO faz:
    - Não restaura nada e não compara com os seus rótulos (isso é o avaliar_triagem.py).
    - Não esconde falhas: correções automáticas viram avisos no log.
    - Não mistura experimentos: a versão gravada no log inclui modelo e modo de imagem,
      então cada "braço" do experimento fica separado e nunca é pulado por engano.

COMO USAR:
    1. Escolha MODELO_VLM e MODO_IMAGEM abaixo (cada combinação é um braço do experimento).
    2. Deixe o arquivo lista_estruturais_30.txt na pasta (ou preencha IMAGENS_DO_TESTE).
    3. Rode:  python triagem_v4.py
    4. No avaliar_triagem.py, ponha VERSAO_PROMPT igual ao texto que este script imprime
       no início ("Versão registrada no log").

Se algumas imagens falharem:
    - Cada falha (tipo e mensagem do erro) é gravada em log_erros_triagem.csv.
    - Erro 429 (limite de taxa): o script espera e tenta de novo, e também freia ANTES de
      enviar para não passar do orçamento de tokens por minuto (TOKENS_POR_MINUTO_MAX).
    - Saldo esgotado: o lote para e avisa. Chave inválida: o lote para.
    - Para completar o que faltou, basta rodar de novo: imagens já feitas são puladas.
"""

import os
import csv
import json
import time
import base64
from io import BytesIO

import numpy as np
from dotenv import load_dotenv
from openai import (OpenAI, AuthenticationError, BadRequestError, RateLimitError,
                    APITimeoutError, APIConnectionError, APIStatusError)
from PIL import Image

# CONFIGURAÇÕES (mexa só aqui)

MODELO_VLM = "gpt-4o-mini"        
MODO_IMAGEM = "inteira"         
TEMPERATURA = 0                   

VERSAO_BASE = "v4.0_checklist"
VERSAO_PROMPT = f"{VERSAO_BASE}__{MODELO_VLM}__{MODO_IMAGEM}"   # é isso que vai para o log

PASTA_PREVIAS = "previas"
ARQUIVO_LOG = "log_triagem.csv"
ARQUIVO_LISTA = "lista_estruturais_30.txt"   # um nome por linha (com ou sem extensão)
IMAGENS_DO_TESTE = ["wikimedia_0037"]        # se preenchida, tem prioridade sobre o arquivo de lista
LADO_MAXIMO_API = 2048                       
SOBREPOSICAO_QUADRANTES = 0.10               

# Controle de falhas e de limite de taxa 
MAX_TENTATIVAS = 6                           # tentativas por imagem 
ESPERAS_RATE_LIMIT = [20, 40, 60, 90, 120, 120]   # segundos de espera após um erro 429 (limite de taxa)
TOKENS_POR_MINUTO_MAX = 1500000
ESTIMATIVA_INICIAL_TOKENS = 40000 * (5 if MODO_IMAGEM == "inteira_mais_quadrantes" else 1)
ARQUIVO_ERROS = "log_erros_triagem.csv"     

load_dotenv(override=True)
cliente_openai = OpenAI(max_retries=0, timeout=120)
os.makedirs(PASTA_PREVIAS, exist_ok=True)

EXTENSOES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")

ORDEM_CHECKLIST = ["Rasgo", "Dobra/Vinco", "Mancha", "Descoloração", "Desbotamento",
                   "Ruído/Granulação", "Baixa resolução", "Outro"]

DEFINICOES_CATEGORIAS = {
    "Rasgo": "Ruptura ou fenda física no papel, com separação de fibras e, às vezes, perda de fragmento. Costuma aparecer como linha irregular de borda, canto faltando ou área sem imagem.",
    "Dobra/Vinco": "Linha clara ou escura, reta ou levemente curva, causada por dobradura (às vezes em cruz ou várias paralelas), SEM separação de fibras. Pode ser fina e sutil.",
    "Mancha": "Área LOCALIZADA com tom diferente do entorno: sujeira, umidade, fungo, gordura ou respingo. Afeta só parte da fotografia e pode ser pequena.",
    "Descoloração": "Mudança do tom original em grande parte ou em toda a fotografia: amarelado, avermelhado, prateado ou viragem de cor.",
    "Desbotamento": "Imagem clara e 'lavada' em toda a extensão: pretos acinzentados, pouco contraste, detalhes esmaecidos.",
    "Ruído/Granulação": "Grão fotográfico grosso, pontos de sujeira ou ruído digital visíveis na imagem.",
    "Baixa resolução": "Falta de nitidez que impede ver com clareza os elementos principais (rostos, objetos, texto). NÃO use para a suavidade normal de fotografias antigas quando os elementos principais continuam bem distinguíveis.",
    "Outro": "Dano atípico que não se enquadra nas categorias anteriores.",
}
SEM_DANO = "Nenhum"

COLUNAS_LOG = [
    "data_hora", "arquivo", "versao_prompt", "modelo",
    "largura_orig", "altura_orig",
    "contem_rostos_visiveis", "imagem_preto_e_branco",
    "dano_predominante", "danos_encontrados", "avisos_validacao",
    "prompt_tokens", "completion_tokens", "resposta_bruta",
]


# 1) PREPARO DAS IMAGENS

def converter_para_rgb_sem_distorcer(img):
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        matriz = np.array(img, dtype=np.float32)
        maior_valor = float(matriz.max()) if matriz.size else 0.0
        if img.mode == "F" and maior_valor <= 1.0:
            maximo_do_tipo = 1.0
        elif maior_valor <= 255:
            maximo_do_tipo = 255.0
        elif maior_valor <= 65535:
            maximo_do_tipo = 65535.0
        else:
            maximo_do_tipo = maior_valor
        matriz = np.clip(matriz / maximo_do_tipo * 255.0, 0, 255)
        return Image.fromarray(matriz.astype("uint8")).convert("RGB")
    if img.mode not in ("L", "RGB"):
        return img.convert("RGB")
    return img


def codificar_em_base64(img):
    copia = img.copy()
    copia.thumbnail((LADO_MAXIMO_API, LADO_MAXIMO_API), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    copia.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("utf-8"), copia


def preparar_imagens_para_api(caminho_imagem):
    img = Image.open(caminho_imagem)
    img.load()
    tamanho_original = img.size
    img = converter_para_rgb_sem_distorcer(img)

    geral_b64, geral_reduzida = codificar_em_base64(img)
    nome_base = os.path.splitext(os.path.basename(caminho_imagem))[0]
    caminho_previa = os.path.join(PASTA_PREVIAS, f"previa_{nome_base}.jpg")
    geral_reduzida.save(caminho_previa, format="JPEG", quality=95)

    imagens = [("visão geral da fotografia", geral_b64)]
    return imagens, tamanho_original, caminho_previa


# 2) PROMPT E CHAMADA AO VLM

def montar_prompt_sistema():
    esqueleto = {
        "contem_rostos_visiveis": "true_ou_false",
        "imagem_preto_e_branco": "true_ou_false",
        "avaliacao_por_categoria": {
            categoria: {
                "presente": "true_ou_false",
                "evidencia_curta": "uma frase objetiva sobre o que você observa (vazio se ausente)",
                "severidade": "0 se ausente; 1, 2 ou 3 se presente",
            } for categoria in ORDEM_CHECKLIST
        },
        "justificativa_curta": "uma frase explicando a escolha do predominante",
        "dano_predominante": f"nome exato da categoria, ou '{SEM_DANO}'",
    }
    definicoes = json.dumps(DEFINICOES_CATEGORIAS, indent=2, ensure_ascii=False)
    return f"""
Você é um arquivista especialista em restauração de fotografias históricas.
Analise a fotografia fornecida. IGNORE completamente bordas, paspatur, passe-partout
ou molduras de papelão/cartão: foque só no campo da imagem histórica.

Categorias de dano e suas definições:
{definicoes}

Método (siga a ordem):
1. Percorra a superfície INTEIRA da fotografia, incluindo bordas e cantos. Rasgos, dobras e
   vincos costumam ser linhas finas e podem ser sutis: procure por elas ativamente ANTES de
   avaliar os danos de tom (descoloração, desbotamento).
2. Preencha o checklist abaixo para CADA categoria, na ordem dada, sem pular nenhuma.
   Marque "presente": true somente se houver evidência visível; não invente danos.
3. "severidade" (inteiro; 0 quando ausente), pela proporção da fotografia inteira afetada:
   1 = Leve: parte pequena da imagem ou só percebido com atenção; a leitura da cena não é prejudicada.
   2 = Moderado: parte considerável ou claramente visível, mas rostos/objetos/texto ainda reconhecíveis.
   3 = Grave: grande parte da imagem OU cobre/destrói elementos principais.
   Se o dano é discreto, use 1: não use 2 por padrão.
4. "dano_predominante": entre as categorias presentes, a de MAIOR severidade; em empate, a que
   afeta a MAIOR ÁREA. Se nenhuma estiver presente, use "{SEM_DANO}".
5. "contem_rostos_visiveis": true APENAS se houver ao menos um rosto humano visível, com feições
   restauráveis (false para paisagens, objetos, documentos, pessoas muito distantes ou silhuetas).
6. "imagem_preto_e_branco": true se a fotografia é monocromática (P&B ou sépia uniforme).

Retorne OBRIGATORIAMENTE um objeto JSON com esta estrutura (todas as categorias presentes):
{json.dumps(esqueleto, indent=2, ensure_ascii=False)}
"""


def validar_e_converter(dados):
    avaliacao = dados.get("avaliacao_por_categoria")
    if not isinstance(avaliacao, dict) or not avaliacao:
        raise ValueError("'avaliacao_por_categoria' ausente ou vazio")

    avisos, danos = [], []
    for categoria in ORDEM_CHECKLIST:
        item = avaliacao.get(categoria)
        if not isinstance(item, dict):
            avisos.append(f"categoria_ausente:{categoria}")
            continue
        presente = item.get("presente")
        if not isinstance(presente, bool):
            avisos.append(f"presente_invalido:{categoria}")
            continue
        if not presente:
            continue
        severidade = item.get("severidade")
        if not (isinstance(severidade, int) and not isinstance(severidade, bool) and 1 <= severidade <= 3):
            avisos.append(f"severidade_invalida:{categoria}={severidade}")
            continue
        danos.append({"categoria": categoria,
                      "evidencia_curta": str(item.get("evidencia_curta", "")),
                      "severidade": severidade})

    if len(avisos) == len(ORDEM_CHECKLIST):
        raise ValueError("nenhuma categoria do checklist pôde ser interpretada")

    categorias_presentes = [d["categoria"] for d in danos]
    predominante = dados.get("dano_predominante")
    if not danos:
        predominante_final = SEM_DANO
    elif predominante in categorias_presentes:
        predominante_final = predominante
    else:
        predominante_final = max(danos, key=lambda d: d["severidade"])["categoria"]
        avisos.append(f"predominante_recalculado:{predominante}->{predominante_final}")

    for campo in ("contem_rostos_visiveis", "imagem_preto_e_branco"):
        if not isinstance(dados.get(campo), bool):
            avisos.append(f"{campo}_invalido")
            dados[campo] = False

    dados["danos_encontrados"] = danos
    dados["dano_predominante"] = predominante_final
    return dados, avisos


class CotaEsgotada(Exception):
    """Saldo ou limite de gasto da conta acabou: repetir não adianta, o lote deve parar."""

COLUNAS_ERROS = ["data_hora", "arquivo", "versao_prompt", "tentativa", "tipo_erro", "mensagem", "trecho_resposta"]
_historico_tokens = []                  
_estimativa_tokens = ESTIMATIVA_INICIAL_TOKENS


def registrar_erro(nome_arquivo, tentativa, erro, trecho_resposta=""):
    arquivo_novo = not os.path.exists(ARQUIVO_ERROS)
    with open(ARQUIVO_ERROS, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_ERROS)
        if arquivo_novo:
            escritor.writeheader()
        escritor.writerow({
            "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"), "arquivo": nome_arquivo,
            "versao_prompt": VERSAO_PROMPT, "tentativa": tentativa,
            "tipo_erro": type(erro).__name__, "mensagem": str(erro)[:600],
            "trecho_resposta": (trecho_resposta or "")[:300],
        })


def esperar_orcamento_de_tokens():
    while True:
        agora = time.time()
        _historico_tokens[:] = [h for h in _historico_tokens if agora - h[0] < 60]
        usados = sum(h[1] for h in _historico_tokens)
        if not _historico_tokens or usados + _estimativa_tokens <= TOKENS_POR_MINUTO_MAX:
            return
        espera = 61 - (agora - _historico_tokens[0][0])
        print(f"      ⏳ Aguardando {max(espera, 1):.0f}s para respeitar o limite de tokens por minuto...")
        time.sleep(max(espera, 1))


def segundos_pedidos_pelo_servidor(erro):
    try:
        return float(erro.response.headers.get("retry-after", 0))
    except Exception:
        return 0.0


def analisar_danos_vlm(imagens_b64, tamanho_original, nome_arquivo=""):
    global _estimativa_tokens
    largura, altura = tamanho_original
    texto_usuario = (f"A imagem original possui {largura}x{altura} pixels. "
                     "Leve essa resolução em consideração ao avaliar 'Baixa resolução' e 'Ruído/Granulação'.")

    conteudo = [{"type": "text", "text": texto_usuario}]
    for descricao, b64 in imagens_b64:
        conteudo.append({"type": "text", "text": f"Imagem: {descricao}"})
        conteudo.append({"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}})

    parametros = {
        "model": MODELO_VLM,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": montar_prompt_sistema()},
                     {"role": "user", "content": conteudo}],
    }
    if TEMPERATURA is not None:
        parametros["temperature"] = TEMPERATURA

    for tentativa in range(1, MAX_TENTATIVAS + 1):
        bruto = ""
        try:
            esperar_orcamento_de_tokens()
            registro = [time.time(), _estimativa_tokens]   
            _historico_tokens.append(registro)
            resposta = cliente_openai.chat.completions.create(**parametros)
            bruto = resposta.choices[0].message.content or ""
            uso = resposta.usage
            registro[1] = uso.prompt_tokens                   
            _estimativa_tokens = uso.prompt_tokens
            bruto = bruto.replace('"true"', 'true').replace('"false"', 'false').replace('"True"', 'true').replace('"False"', 'false')
            dados, avisos = validar_e_converter(json.loads(bruto))
            return dados, avisos, bruto, uso.prompt_tokens, uso.completion_tokens

        except (AuthenticationError, BadRequestError) as erro:
            registrar_erro(nome_arquivo, tentativa, erro)
            raise
        except RateLimitError as erro:
            registrar_erro(nome_arquivo, tentativa, erro)
            if getattr(erro, "code", None) == "insufficient_quota" or "insufficient_quota" in str(erro):
                raise CotaEsgotada("Saldo ou limite de gasto da conta OpenAI esgotado. "
                                   "Verifique em platform.openai.com -> Billing.") from erro
            espera = max(ESPERAS_RATE_LIMIT[min(tentativa - 1, len(ESPERAS_RATE_LIMIT) - 1)],
                         segundos_pedidos_pelo_servidor(erro))
            print(f" Limite de taxa (429) na tentativa {tentativa}/{MAX_TENTATIVAS}. Esperando {espera:.0f}s...")
            time.sleep(espera)
        except (APITimeoutError, APIConnectionError, APIStatusError) as erro:
            registrar_erro(nome_arquivo, tentativa, erro)
            print(f" Falha de rede/servidor na tentativa {tentativa}/{MAX_TENTATIVAS}: {type(erro).__name__}")
            time.sleep(5 * tentativa)
        except Exception as erro:                              # JSON quebrado ou checklist inválido
            registrar_erro(nome_arquivo, tentativa, erro, bruto)
            print(f"Resposta inválida na tentativa {tentativa}/{MAX_TENTATIVAS}: {erro}")

    raise RuntimeError(f"sem resposta válida após {MAX_TENTATIVAS} tentativas (veja {ARQUIVO_ERROS})")


# 3) LOG 

def carregar_pares_ja_processados():
    """{(arquivo, versao_prompt)} já registrados: a mesma imagem não é cobrada duas vezes na mesma versão."""
    if not os.path.exists(ARQUIVO_LOG):
        return set()
    with open(ARQUIVO_LOG, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames != COLUNAS_LOG:
            raise RuntimeError(f"O cabeçalho de '{ARQUIVO_LOG}' não bate com as colunas esperadas.\n"
                               "Renomeie o log antigo e rode de novo.")
        return {(l["arquivo"], l["versao_prompt"]) for l in leitor}


def registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, bruto, p_tokens, c_tokens):
    arquivo_novo = not os.path.exists(ARQUIVO_LOG)
    linha = {
        "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"), "arquivo": nome_arquivo,
        "versao_prompt": VERSAO_PROMPT, "modelo": MODELO_VLM,
        "largura_orig": tamanho_orig[0], "altura_orig": tamanho_orig[1],
        "contem_rostos_visiveis": dados["contem_rostos_visiveis"],
        "imagem_preto_e_branco": dados["imagem_preto_e_branco"],
        "dano_predominante": dados["dano_predominante"],
        "danos_encontrados": json.dumps(dados["danos_encontrados"], ensure_ascii=False),
        "avisos_validacao": "; ".join(avisos),
        "prompt_tokens": p_tokens, "completion_tokens": c_tokens, "resposta_bruta": bruto,
    }
    with open(ARQUIVO_LOG, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_LOG)
        if arquivo_novo:
            escritor.writeheader()
        escritor.writerow(linha)


# 4) FLUXOS DE USO
def processar_imagem_unica(caminho_imagem, ja_processados=None):
    nome_arquivo = os.path.basename(caminho_imagem)
    if ja_processados is None:
        ja_processados = carregar_pares_ja_processados()
    if (nome_arquivo, VERSAO_PROMPT) in ja_processados:
        print(f" '{nome_arquivo}' já processada com esta versão. Ignorando.")
        return

    print(f"Triagem: {nome_arquivo}")
    imagens_b64, tamanho_orig, caminho_previa = preparar_imagens_para_api(caminho_imagem)
    print(f"{len(imagens_b64)} imagem(ns) preparada(s) | resolução original: {tamanho_orig}")

    dados, avisos, bruto, p_tok, c_tok = analisar_danos_vlm(imagens_b64, tamanho_orig, nome_arquivo)

    resumo = ", ".join(f"{d['categoria']}:{d['severidade']}" for d in dados["danos_encontrados"]) or "nenhum"
    print(f"Danos: {resumo} | principal: {dados['dano_predominante']} | tokens: {p_tok}+{c_tok}")
    if avisos:
        print(f"Avisos de validação: {avisos}")

    registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, bruto, p_tok, c_tok)
    ja_processados.add((nome_arquivo, VERSAO_PROMPT))


def resolver_arquivos(entradas, pasta_dataset):
    #Aceita nomes com ou sem extensão e devolve os nomes reais presentes na pasta.
    por_base = {os.path.splitext(f)[0]: f for f in os.listdir(pasta_dataset) if f.lower().endswith(EXTENSOES)}
    resolvidos, faltando = [], []
    for entrada in entradas:
        entrada = entrada.strip()
        if not entrada:
            continue
        nome = entrada if entrada in por_base.values() else por_base.get(os.path.splitext(entrada)[0])
        (resolvidos if nome else faltando).append(nome or entrada)
    return resolvidos, faltando


def processar_lote(pasta_dataset="dataset", arquivos_especificos=None):
    if arquivos_especificos:
        arquivos, faltando = resolver_arquivos(arquivos_especificos, pasta_dataset)
        if faltando:
            print(f"Não encontrados em '{pasta_dataset}': {faltando}")
    else:
        arquivos = sorted(f for f in os.listdir(pasta_dataset) if f.lower().endswith(EXTENSOES))

    ja_processados = carregar_pares_ja_processados()
    pendentes = [a for a in arquivos if (a, VERSAO_PROMPT) not in ja_processados]
    print(f"Lote: {len(arquivos)} imagens ({len(arquivos) - len(pendentes)} já feitas, {len(pendentes)} a processar)\n")

    falharam = []
    for indice, arquivo in enumerate(pendentes, start=1):
        print(f"[{indice}/{len(pendentes)}]", end=" ")
        try:
            processar_imagem_unica(os.path.join(pasta_dataset, arquivo), ja_processados)
        except CotaEsgotada as erro:
            print(f"{erro}")
            falharam.append(arquivo)
            falharam.extend(pendentes[indice:])
            break
        except (AuthenticationError, BadRequestError) as erro:
            print(f"Erro de configuração da API, interrompendo o lote: {erro}")
            falharam.extend(pendentes[indice - 1:])
            break
        except Exception as erro:
            print(f"Erro em '{arquivo}': {erro}")
            falharam.append(arquivo)

    print("\n=== RESUMO DO LOTE ===")
    print(f"Concluídas agora: {len(pendentes) - len(falharam)} | não concluídas: {len(falharam)}")
    if falharam:
        print(f"Não concluídas: {falharam}")
        print(f"Os motivos estão em '{ARQUIVO_ERROS}'. Rode o script de novo para tentar só as que faltam.")


if __name__ == "__main__":
    print(f"Versão registrada no log: {VERSAO_PROMPT}")
    print(f"Modelo: {MODELO_VLM} | modo de imagem: {MODO_IMAGEM}\n")

    #processar_lote("dataset")
    #processar_lote("dataset", ["brasiliana_0024.jpg"])

    entradas = list(IMAGENS_DO_TESTE)
    if not entradas and os.path.exists(ARQUIVO_LISTA):
        with open(ARQUIVO_LISTA, encoding="utf-8") as f:
            entradas = [linha.strip() for linha in f if linha.strip()]
    if not entradas:
        print("Nenhuma imagem indicada: preencha IMAGENS_DO_TESTE ou crie o arquivo de lista.")
    else:
        processar_lote("dataset", entradas)