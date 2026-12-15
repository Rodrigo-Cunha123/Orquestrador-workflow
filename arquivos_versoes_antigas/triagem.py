"""
TRIAGEM DE DANOS COM VLM  -  versão 3.1

O que este arquivo faz:
    1. Lê uma imagem do dataset e prepara uma versão segura para enviar à API
       (converte TIFF/16 bits/CMYK para RGB sem distorcer o contraste).
    2. Pede ao modelo de visão (VLM) um diagnóstico em JSON: quais danos existem,
       qual a severidade de cada um (1 a 3), qual é o predominante, se há rostos
       visíveis e se a foto é preto e branco.
    3. Valida a resposta (categorias permitidas, severidade inteira, predominante
       coerente) e registra tudo em um CSV, incluindo versão do prompt, modelo e tokens.

O que ele deliberadamente NÃO faz:
    - Não restaura nada. Só diagnostica.
    - Não compara com os seus rótulos manuais (isso será um script de avaliação à parte).
    - Não separa imagens de ajuste e de teste: quem escolhe a lista é você.
"""

import os
import csv
import json
import base64
import time
from io import BytesIO

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, BadRequestError
from PIL import Image

# ----------------------------------------------------------------------
# CONFIGURAÇÕES (mexa só aqui)
# ----------------------------------------------------------------------
MODELO_VLM = "gpt-4o-mini"
VERSAO_PROMPT = "v3.2_ancoras_severidade"   # mude sempre que alterar o prompt
PASTA_PREVIAS = "previas"            # prévias ficam FORA da pasta do dataset
ARQUIVO_LOG = "log_triagem.csv"
MAX_TENTATIVAS = 3

load_dotenv()
cliente_openai = OpenAI()
os.makedirs(PASTA_PREVIAS, exist_ok=True)

# Definições operacionais: descrevem o que o modelo DEVE VER na imagem
# (não a causa do dano, que ele não consegue observar).
# "Múltiplos danos" não entra aqui: é um rótulo do seu dataset, não um dano.
DEFINICOES_CATEGORIAS = {
    "Rasgo": "Ruptura ou fenda física no papel, com separação de fibras e, às vezes, perda de fragmento.",
    "Mancha": "Área LOCALIZADA com tom diferente do entorno: sujeira, umidade, fungo, gordura ou respingo. Afeta só parte da fotografia.",
    "Desbotamento": "Imagem clara e 'lavada' em toda a extensão: pretos acinzentados, pouco contraste, detalhes esmaecidos.",
    "Descoloração": "Mudança do tom original em grande parte ou em toda a fotografia: amarelado, avermelhado, prateado ou viragem de cor.",
    "Dobra/Vinco": "Linha clara ou escura, reta ou levemente curva, causada por dobradura, SEM separação de fibras.",
    "Baixa resolução": "Falta de nitidez que impede ver com clareza os elementos principais (rostos, objetos, texto). NÃO use para a suavidade normal de fotografias antigas quando os elementos principais continuam bem distinguíveis.",
    "Ruído/Granulação": "Grão fotográfico grosso, pontos de sujeira ou ruído digital visíveis na imagem.",
    "Outro": "Dano atípico que não se enquadra nas categorias anteriores.",
}
CATEGORIAS_PERMITIDAS = list(DEFINICOES_CATEGORIAS.keys())
SEM_DANO = "Nenhum"  # valor aceito para dano_predominante quando não há danos

# Ordem fixa das colunas do CSV. Se mudar, renomeie o log antigo antes de rodar.
COLUNAS_LOG = [
    "data_hora", "arquivo", "versao_prompt", "modelo",
    "largura_orig", "altura_orig",
    "contem_rostos_visiveis", "imagem_preto_e_branco",
    "dano_predominante", "danos_encontrados", "avisos_validacao",
    "prompt_tokens", "completion_tokens", "resposta_bruta",
]


# ----------------------------------------------------------------------
# 1) PREPARO DA IMAGEM
# ----------------------------------------------------------------------
def converter_para_rgb_sem_distorcer(img):
    """
    Converte qualquer modo do Pillow para RGB.

    Para TIFFs de 16 bits (ou inteiros/floats), divide pelo valor máximo do TIPO
    (255, 65535 ...) e NÃO pelo maior valor da imagem. Assim uma foto desbotada
    continua com cara de desbotada, e o VLM consegue diagnosticar o desbotamento.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        matriz = np.array(img, dtype=np.float32)
        maior_valor = float(matriz.max()) if matriz.size else 0.0

        if img.mode == "F" and maior_valor <= 1.0:
            valor_maximo_do_tipo = 1.0
        elif maior_valor <= 255:
            valor_maximo_do_tipo = 255.0
        elif maior_valor <= 65535:
            valor_maximo_do_tipo = 65535.0
        else:
            valor_maximo_do_tipo = maior_valor  # caso raro: 32 bits

        matriz = np.clip(matriz / valor_maximo_do_tipo * 255.0, 0, 255)
        return Image.fromarray(matriz.astype("uint8")).convert("RGB")

    if img.mode not in ("L", "RGB"):
        return img.convert("RGB")
    return img


def processar_imagem_para_api(caminho_imagem):
    """Abre, converte, salva a prévia em previas/ e devolve (base64, tamanho_original, caminho_previa)."""
    img = Image.open(caminho_imagem)
    img.load()
    tamanho_original = img.size  # (largura, altura) antes de qualquer redução

    img = converter_para_rgb_sem_distorcer(img)

    nome_base = os.path.splitext(os.path.basename(caminho_imagem))[0]
    caminho_previa = os.path.join(PASTA_PREVIAS, f"previa_{nome_base}.jpg")

    img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    img.save(caminho_previa, format="JPEG", quality=95)  # 95 para não criar falso ruído

    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=95)
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return img_base64, tamanho_original, caminho_previa


# ----------------------------------------------------------------------
# 2) PROMPT E CHAMADA AO VLM
# ----------------------------------------------------------------------
def montar_prompt_sistema():
    return f"""
Você é um arquivista especialista em restauração de fotografias históricas.
Analise a fotografia fornecida. IGNORE completamente bordas, paspatur, passe-partout
ou molduras de papelão/cartão: foque só no campo da imagem histórica.

Identifique os danos VISÍVEIS usando EXATAMENTE e APENAS estas categorias e definições:
{json.dumps(DEFINICOES_CATEGORIAS, indent=2, ensure_ascii=False)}

Regras de avaliação:
1. Liste somente danos que você realmente observa. Se não houver nenhum, devolva
   "danos_encontrados": [] e "dano_predominante": "{SEM_DANO}".
2. Atribua "severidade" inteira a cada dano, usando estes critérios visuais:
   1 = Leve: afeta uma parte pequena da imagem ou só é percebido com atenção;
       a leitura da cena não é prejudicada.
   2 = Moderado: afeta uma parte considerável da imagem ou é claramente visível,
       mas os elementos principais (rostos, objetos, texto) ainda são reconhecíveis.
   3 = Grave: afeta grande parte da imagem OU cobre/destrói elementos principais
       (rostos, objetos, texto), prejudicando de forma clara a leitura da cena.
   Use a escala inteira: não atribua 2 por padrão. Se o dano é discreto, use 1.
3. "dano_predominante": a categoria de MAIOR severidade. Em empate, a que afeta a MAIOR ÁREA.
   Ele deve ser uma das categorias listadas em "danos_encontrados".
4. "contem_rostos_visiveis": true APENAS se houver ao menos um rosto humano visível,
   com feições que possam ser restauradas. false para paisagens, objetos, documentos,
   pessoas muito distantes ou silhuetas.
5. "imagem_preto_e_branco": true se a fotografia é monocromática (preto e branco ou sépia
   uniforme), false se tem cores.

Retorne OBRIGATORIAMENTE um objeto JSON com esta estrutura:
{{
    "contem_rostos_visiveis": true_ou_false,
    "imagem_preto_e_branco": true_ou_false,
    "danos_encontrados": [
        {{
            "categoria": "Nome exato da categoria",
            "evidencia_curta": "Uma frase objetiva sobre o que você observa",
            "severidade": 1_2_ou_3
        }}
    ],
    "justificativa_curta": "Uma frase explicando a escolha do predominante",
    "dano_predominante": "Nome exato da categoria"
}}
"""


def validar_resposta(dados):
    """
    Confere a resposta do VLM e devolve (dados_limpos, avisos).
    Em vez de descartar itens em silêncio, cada correção vira um aviso no log.
    Levanta ValueError se a resposta for inutilizável (provoca nova tentativa).
    """
    avisos = []
    danos_brutos = dados.get("danos_encontrados", [])
    if not isinstance(danos_brutos, list):
        raise ValueError("'danos_encontrados' não é uma lista")

    danos_validos = []
    for dano in danos_brutos:
        categoria = dano.get("categoria") if isinstance(dano, dict) else None
        severidade = dano.get("severidade") if isinstance(dano, dict) else None
        severidade_ok = isinstance(severidade, int) and not isinstance(severidade, bool) and 1 <= severidade <= 3
        if categoria in CATEGORIAS_PERMITIDAS and severidade_ok:
            danos_validos.append(dano)
        else:
            avisos.append(f"dano_descartado:{categoria}/{severidade}")

    # Tinha itens, mas nenhum prestou: melhor tentar de novo do que registrar "sem danos".
    if danos_brutos and not danos_validos:
        raise ValueError("todos os danos retornados eram inválidos")

    # Predominante precisa existir entre os danos válidos; senão recalcula pela maior severidade.
    categorias_validas = [d["categoria"] for d in danos_validos]
    predominante = dados.get("dano_predominante")
    if not danos_validos:
        predominante_final = SEM_DANO
    elif predominante in categorias_validas:
        predominante_final = predominante
    else:
        predominante_final = max(danos_validos, key=lambda d: d["severidade"])["categoria"]
        avisos.append(f"predominante_recalculado:{predominante}->{predominante_final}")

    for campo in ("contem_rostos_visiveis", "imagem_preto_e_branco"):
        if not isinstance(dados.get(campo), bool):
            avisos.append(f"{campo}_invalido")
            dados[campo] = False

    dados["danos_encontrados"] = danos_validos
    dados["dano_predominante"] = predominante_final
    return dados, avisos


def analisar_danos_vlm(img_base64, tamanho_original):
    """Chama o VLM com tentativas e espera crescente. Erros de chave/requisição não são repetidos."""
    largura, altura = tamanho_original
    prompt_usuario = (
        f"A imagem original possui {largura}x{altura} pixels. "
        "Leve essa resolução em consideração ao avaliar 'Baixa resolução' e 'Ruído/Granulação'."
    )

    for tentativa in range(1, MAX_TENTATIVAS + 1):
        try:
            resposta = cliente_openai.chat.completions.create(
                model=MODELO_VLM,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": montar_prompt_sistema()},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt_usuario},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"}},
                    ]},
                ],
            )
            conteudo_bruto = resposta.choices[0].message.content
            dados, avisos = validar_resposta(json.loads(conteudo_bruto))
            uso = resposta.usage
            return dados, avisos, conteudo_bruto, uso.prompt_tokens, uso.completion_tokens

        except (AuthenticationError, BadRequestError):
            raise  # chave errada ou pedido inválido: repetir só gasta tempo
        except Exception as erro:
            print(f"⚠️ Tentativa {tentativa}/{MAX_TENTATIVAS} falhou: {erro}")
            if tentativa < MAX_TENTATIVAS:
                time.sleep(2 ** tentativa)

    raise RuntimeError("Falha ao obter resposta válida do VLM após várias tentativas.")


# ----------------------------------------------------------------------
# 3) LOG EM CSV
# ----------------------------------------------------------------------
def carregar_pares_ja_processados():
    """
    Devolve o conjunto {(arquivo, versao_prompt)} já registrado no log.
    Assim, a mesma imagem pode ser reprocessada com um prompt NOVO, mas não com o mesmo.
    """
    if not os.path.exists(ARQUIVO_LOG):
        return set()

    with open(ARQUIVO_LOG, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames != COLUNAS_LOG:
            raise RuntimeError(
                f"O cabeçalho de '{ARQUIVO_LOG}' não bate com as colunas atuais.\n"
                f"Renomeie o log antigo (ex.: log_triagem_v2.csv) e rode de novo."
            )
        return {(linha["arquivo"], linha["versao_prompt"]) for linha in leitor}


def registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, resposta_bruta, p_tokens, c_tokens):
    """Acrescenta uma linha ao CSV (cria o arquivo com cabeçalho se for o primeiro registro)."""
    arquivo_novo = not os.path.exists(ARQUIVO_LOG)
    linha = {
        "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arquivo": nome_arquivo,
        "versao_prompt": VERSAO_PROMPT,
        "modelo": MODELO_VLM,
        "largura_orig": tamanho_orig[0],
        "altura_orig": tamanho_orig[1],
        "contem_rostos_visiveis": dados["contem_rostos_visiveis"],
        "imagem_preto_e_branco": dados["imagem_preto_e_branco"],
        "dano_predominante": dados["dano_predominante"],
        "danos_encontrados": json.dumps(dados["danos_encontrados"], ensure_ascii=False),
        "avisos_validacao": "; ".join(avisos),
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "resposta_bruta": resposta_bruta,
    }
    with open(ARQUIVO_LOG, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_LOG)
        if arquivo_novo:
            escritor.writeheader()
        escritor.writerow(linha)
    print(f"📄 Registro salvo em {ARQUIVO_LOG}")


# ----------------------------------------------------------------------
# 4) FLUXOS DE USO
# ----------------------------------------------------------------------
def processar_imagem_unica(caminho_imagem, ja_processados=None):
    nome_arquivo = os.path.basename(caminho_imagem)
    if ja_processados is None:
        ja_processados = carregar_pares_ja_processados()

    if (nome_arquivo, VERSAO_PROMPT) in ja_processados:
        print(f"⏭️ '{nome_arquivo}' já processada com {VERSAO_PROMPT}. Ignorando para não gastar créditos.")
        return

    print(f"🚀 Triagem: {nome_arquivo}")
    img_base64, tamanho_orig, caminho_previa = processar_imagem_para_api(caminho_imagem)
    print(f"✅ Prévia em: {caminho_previa} | Resolução original: {tamanho_orig}")

    dados, avisos, bruto, p_tok, c_tok = analisar_danos_vlm(img_base64, tamanho_orig)

    print(f"\n🎯 RESULTADO ({VERSAO_PROMPT})")
    print(json.dumps(dados, indent=4, ensure_ascii=False))
    if avisos:
        print(f"⚠️ Avisos de validação: {avisos}")
    print(f"📊 Tokens -> prompt: {p_tok} | resposta: {c_tok}\n")

    registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, bruto, p_tok, c_tok)
    ja_processados.add((nome_arquivo, VERSAO_PROMPT))


def processar_lote(pasta_dataset="dataset", arquivos_especificos=None):
    """
    Processa as imagens da pasta. Se 'arquivos_especificos' for informada (lista de nomes),
    processa só essas, útil para o teste das 8 imagens e para o conjunto de ajuste.
    """
    extensoes_validas = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
    if arquivos_especificos:
        arquivos = list(arquivos_especificos)
    else:
        arquivos = sorted(f for f in os.listdir(pasta_dataset) if f.lower().endswith(extensoes_validas))

    ja_processados = carregar_pares_ja_processados()
    print(f"📦 Lote: {len(arquivos)} imagens ({VERSAO_PROMPT})")

    for indice, arquivo in enumerate(arquivos, start=1):
        print(f"\n[{indice}/{len(arquivos)}]")
        try:
            processar_imagem_unica(os.path.join(pasta_dataset, arquivo), ja_processados)
        except (AuthenticationError, BadRequestError) as erro:
            print(f"🛑 Erro de configuração da API, interrompendo o lote: {erro}")
            break
        except Exception as erro:
            print(f"❌ Erro em '{arquivo}': {erro}")


if __name__ == "__main__":
    # Teste das 8 imagens: coloque aqui os nomes dos arquivos (com extensão).
    IMAGENS_DO_TESTE = [
    "brasiliana_0008.jpg",
    "brasiliana_0012.jpg",
    "brasiliana_0013.jpg",
    "brasiliana_0038.jpg",
    "brasiliana_0039.jpg",
    "brasiliana_0040.jpg",
    "brasiliana_0043.jpg",
    "brasiliana_0047.jpg",
    "brasiliana_0053.jpg",
    "brasiliana_0054.jpg",
    "brasiliana_0066.jpg",
    "brasiliana_0083.jpg",
    "brasiliana_0085.jpg",
    "brasiliana_0093.jpg",
    "kaggle_rosto_0008.jpg",
    "kaggle_rosto_0024.jpg",
    "kaggle_rosto_0029.jpg",
    "kaggle_rosto_0122.jpg",
    "kaggle_rosto_0126.jpg",
    "kaggle_rosto_0132.jpg",
    "kaggle_rosto_0162.jpg",
    "kaggle_rosto_0200.jpg",
    "wikimedia_0041.jpg",
    "wikimedia_0060.jpg",
    "wikimedia_0066.jpg",
    "wikimedia_0070.jpg",
    "wikimedia_0075.jpg",
    "wikimedia_0086.jpg",
    "wikimedia_0088.jpg",
    "wikimedia_0103.jpg",
    "wikimedia_0106.jpg",
    "wikimedia_0110.jpg",
    "wikimedia_0120.jpg",
    "wikimedia_0122.jpg",
    "wikimedia_0124.jpg",
    "wikimedia_0126.jpg",
    "wikimedia_0128.jpg",
    "wikimedia_0129.jpg",
    "wikimedia_0138.jpg",
    "wikimedia_0145.jpg",
    "wikimedia_0146.jpg",
    "wikimedia_0147.jpg",
    "wikimedia_0150.jpg",
    "wikimedia_0152.jpg",
    "wikimedia_0157.jpg",
    "wikimedia_0158.jpg",
    "wikimedia_0160.jpg",
    "wikimedia_0169.tif",
    "wikimedia_0171.tif",
    "wikimedia_0175.tif",
    "wikimedia_0181.tif",
    "wikimedia_0182.tif",
    "wikimedia_0188.tif",
    "wikimedia_0189.tiff",
    "wikimedia_0190.jpg",
    "wikimedia_0193.jpg",
    "wikimedia_0195.jpg",
    "wikimedia_0198.jpg",
    "wikimedia_0202.jpg",
    "wikimedia_0203.png",
    "wikimedia_0204.tif",
    "wikimedia_0208.jpg",
    "wikimedia_0211.jpg",
    "wikimedia_0223.jpg",
    "wikimedia_0228.jpg",
    "wikimedia_0230.jpg",
    "wikimedia_0231.jpg",
    "wikimedia_0234.jpg",
    "wikimedia_0236.jpg",
    "wikimedia_0240.jpg",
    "wikimedia_0241.jpg",
    "wikimedia_0247.jpg",
    "wikimedia_0254.jpg",
    "wikimedia_0264.png",
    "wikimedia_0265.jpg",
    "wikimedia_0273.jpg",
    "wikimedia_0277.jpg",
    "wikimedia_0279.jpg",
    "wikimedia_0285.jpg",
    "wikimedia_0289.jpg",
    ]
    if IMAGENS_DO_TESTE:
        processar_lote("dataset", IMAGENS_DO_TESTE)
    # Lote completo (só depois de calibrar o prompt): processar_lote("dataset")







'''

"""
TRIAGEM DE DANOS COM VLM  -  versão 3.1

O que este arquivo faz:
    1. Lê uma imagem do dataset e prepara uma versão segura para enviar à API
       (converte TIFF/16 bits/CMYK para RGB sem distorcer o contraste).
    2. Pede ao modelo de visão (VLM) um diagnóstico em JSON: quais danos existem,
       qual a severidade de cada um (1 a 3), qual é o predominante, se há rostos
       visíveis e se a foto é preto e branco.
    3. Valida a resposta (categorias permitidas, severidade inteira, predominante
       coerente) e registra tudo em um CSV, incluindo versão do prompt, modelo e tokens.

O que ele deliberadamente NÃO faz:
    - Não restaura nada. Só diagnostica.
    - Não compara com os seus rótulos manuais (isso será um script de avaliação à parte).
    - Não separa imagens de ajuste e de teste: quem escolhe a lista é você.
"""

import os
import csv
import json
import base64
import time
from io import BytesIO

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, BadRequestError
from PIL import Image

# ----------------------------------------------------------------------
# CONFIGURAÇÕES (mexa só aqui)
# ----------------------------------------------------------------------
MODELO_VLM = "gpt-4o-mini"
VERSAO_PROMPT = "v3.1_operacional"   # mude sempre que alterar o prompt
PASTA_PREVIAS = "previas"            # prévias ficam FORA da pasta do dataset
ARQUIVO_LOG = "log_triagem.csv"
MAX_TENTATIVAS = 3

load_dotenv()
cliente_openai = OpenAI()
os.makedirs(PASTA_PREVIAS, exist_ok=True)

# Definições operacionais: descrevem o que o modelo DEVE VER na imagem
# (não a causa do dano, que ele não consegue observar).
# "Múltiplos danos" não entra aqui: é um rótulo do seu dataset, não um dano.
DEFINICOES_CATEGORIAS = {
    "Rasgo": "Ruptura ou fenda física no papel, com separação de fibras e, às vezes, perda de fragmento.",
    "Mancha": "Área LOCALIZADA com tom diferente do entorno: sujeira, umidade, fungo, gordura ou respingo. Afeta só parte da fotografia.",
    "Desbotamento": "Imagem clara e 'lavada' em toda a extensão: pretos acinzentados, pouco contraste, detalhes esmaecidos.",
    "Descoloração": "Mudança do tom original em grande parte ou em toda a fotografia: amarelado, avermelhado, prateado ou viragem de cor.",
    "Dobra/Vinco": "Linha clara ou escura, reta ou levemente curva, causada por dobradura, SEM separação de fibras.",
    "Baixa resolução": "Falta de nitidez nativa ou suavização excessiva de detalhes finos.",
    "Ruído/Granulação": "Grão fotográfico grosso, pontos de sujeira ou ruído digital visíveis na imagem.",
    "Outro": "Dano atípico que não se enquadra nas categorias anteriores.",
}
CATEGORIAS_PERMITIDAS = list(DEFINICOES_CATEGORIAS.keys())
SEM_DANO = "Nenhum"  # valor aceito para dano_predominante quando não há danos

# Ordem fixa das colunas do CSV. Se mudar, renomeie o log antigo antes de rodar.
COLUNAS_LOG = [
    "data_hora", "arquivo", "versao_prompt", "modelo",
    "largura_orig", "altura_orig",
    "contem_rostos_visiveis", "imagem_preto_e_branco",
    "dano_predominante", "danos_encontrados", "avisos_validacao",
    "prompt_tokens", "completion_tokens", "resposta_bruta",
]


# ----------------------------------------------------------------------
# 1) PREPARO DA IMAGEM
# ----------------------------------------------------------------------
def converter_para_rgb_sem_distorcer(img):
    """
    Converte qualquer modo do Pillow para RGB.

    Para TIFFs de 16 bits (ou inteiros/floats), divide pelo valor máximo do TIPO
    (255, 65535 ...) e NÃO pelo maior valor da imagem. Assim uma foto desbotada
    continua com cara de desbotada, e o VLM consegue diagnosticar o desbotamento.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        matriz = np.array(img, dtype=np.float32)
        maior_valor = float(matriz.max()) if matriz.size else 0.0

        if img.mode == "F" and maior_valor <= 1.0:
            valor_maximo_do_tipo = 1.0
        elif maior_valor <= 255:
            valor_maximo_do_tipo = 255.0
        elif maior_valor <= 65535:
            valor_maximo_do_tipo = 65535.0
        else:
            valor_maximo_do_tipo = maior_valor  # caso raro: 32 bits

        matriz = np.clip(matriz / valor_maximo_do_tipo * 255.0, 0, 255)
        return Image.fromarray(matriz.astype("uint8")).convert("RGB")

    if img.mode not in ("L", "RGB"):
        return img.convert("RGB")
    return img


def processar_imagem_para_api(caminho_imagem):
    """Abre, converte, salva a prévia em previas/ e devolve (base64, tamanho_original, caminho_previa)."""
    img = Image.open(caminho_imagem)
    img.load()
    tamanho_original = img.size  # (largura, altura) antes de qualquer redução

    img = converter_para_rgb_sem_distorcer(img)

    nome_base = os.path.splitext(os.path.basename(caminho_imagem))[0]
    caminho_previa = os.path.join(PASTA_PREVIAS, f"previa_{nome_base}.jpg")

    img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    img.save(caminho_previa, format="JPEG", quality=95)  # 95 para não criar falso ruído

    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=95)
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return img_base64, tamanho_original, caminho_previa


# ----------------------------------------------------------------------
# 2) PROMPT E CHAMADA AO VLM
# ----------------------------------------------------------------------
def montar_prompt_sistema():
    return f"""
Você é um arquivista especialista em restauração de fotografias históricas.
Analise a fotografia fornecida. IGNORE completamente bordas, paspatur, passe-partout
ou molduras de papelão/cartão: foque só no campo da imagem histórica.

Identifique os danos VISÍVEIS usando EXATAMENTE e APENAS estas categorias e definições:
{json.dumps(DEFINICOES_CATEGORIAS, indent=2, ensure_ascii=False)}

Regras de avaliação:
1. Liste somente danos que você realmente observa. Se não houver nenhum, devolva
   "danos_encontrados": [] e "dano_predominante": "{SEM_DANO}".
2. Atribua "severidade" inteira a cada dano:
   1 = Leve (superficial, preserva a informação visual principal)
   2 = Moderado (afeta visivelmente elementos visuais ou estruturais)
   3 = Grave (dano crítico que oculta ou destrói informação relevante)
3. "dano_predominante": a categoria de MAIOR severidade. Em empate, a que afeta a MAIOR ÁREA.
   Ele deve ser uma das categorias listadas em "danos_encontrados".
4. "contem_rostos_visiveis": true APENAS se houver ao menos um rosto humano visível,
   com feições que possam ser restauradas. false para paisagens, objetos, documentos,
   pessoas muito distantes ou silhuetas.
5. "imagem_preto_e_branco": true se a fotografia é monocromática (preto e branco ou sépia
   uniforme), false se tem cores.

Retorne OBRIGATORIAMENTE um objeto JSON com esta estrutura:
{{
    "contem_rostos_visiveis": true_ou_false,
    "imagem_preto_e_branco": true_ou_false,
    "danos_encontrados": [
        {{
            "categoria": "Nome exato da categoria",
            "evidencia_curta": "Uma frase objetiva sobre o que você observa",
            "severidade": 1_2_ou_3
        }}
    ],
    "justificativa_curta": "Uma frase explicando a escolha do predominante",
    "dano_predominante": "Nome exato da categoria"
}}
"""


def validar_resposta(dados):
    """
    Confere a resposta do VLM e devolve (dados_limpos, avisos).
    Em vez de descartar itens em silêncio, cada correção vira um aviso no log.
    Levanta ValueError se a resposta for inutilizável (provoca nova tentativa).
    """
    avisos = []
    danos_brutos = dados.get("danos_encontrados", [])
    if not isinstance(danos_brutos, list):
        raise ValueError("'danos_encontrados' não é uma lista")

    danos_validos = []
    for dano in danos_brutos:
        categoria = dano.get("categoria") if isinstance(dano, dict) else None
        severidade = dano.get("severidade") if isinstance(dano, dict) else None
        severidade_ok = isinstance(severidade, int) and not isinstance(severidade, bool) and 1 <= severidade <= 3
        if categoria in CATEGORIAS_PERMITIDAS and severidade_ok:
            danos_validos.append(dano)
        else:
            avisos.append(f"dano_descartado:{categoria}/{severidade}")

    # Tinha itens, mas nenhum prestou: melhor tentar de novo do que registrar "sem danos".
    if danos_brutos and not danos_validos:
        raise ValueError("todos os danos retornados eram inválidos")

    # Predominante precisa existir entre os danos válidos; senão recalcula pela maior severidade.
    categorias_validas = [d["categoria"] for d in danos_validos]
    predominante = dados.get("dano_predominante")
    if not danos_validos:
        predominante_final = SEM_DANO
    elif predominante in categorias_validas:
        predominante_final = predominante
    else:
        predominante_final = max(danos_validos, key=lambda d: d["severidade"])["categoria"]
        avisos.append(f"predominante_recalculado:{predominante}->{predominante_final}")

    for campo in ("contem_rostos_visiveis", "imagem_preto_e_branco"):
        if not isinstance(dados.get(campo), bool):
            avisos.append(f"{campo}_invalido")
            dados[campo] = False

    dados["danos_encontrados"] = danos_validos
    dados["dano_predominante"] = predominante_final
    return dados, avisos


def analisar_danos_vlm(img_base64, tamanho_original):
    """Chama o VLM com tentativas e espera crescente. Erros de chave/requisição não são repetidos."""
    largura, altura = tamanho_original
    prompt_usuario = (
        f"A imagem original possui {largura}x{altura} pixels. "
        "Leve essa resolução em consideração ao avaliar 'Baixa resolução' e 'Ruído/Granulação'."
    )

    for tentativa in range(1, MAX_TENTATIVAS + 1):
        try:
            resposta = cliente_openai.chat.completions.create(
                model=MODELO_VLM,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": montar_prompt_sistema()},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt_usuario},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{img_base64}", "detail": "high"}},
                    ]},
                ],
            )
            conteudo_bruto = resposta.choices[0].message.content
            dados, avisos = validar_resposta(json.loads(conteudo_bruto))
            uso = resposta.usage
            return dados, avisos, conteudo_bruto, uso.prompt_tokens, uso.completion_tokens

        except (AuthenticationError, BadRequestError):
            raise  # chave errada ou pedido inválido: repetir só gasta tempo
        except Exception as erro:
            print(f"⚠️ Tentativa {tentativa}/{MAX_TENTATIVAS} falhou: {erro}")
            if tentativa < MAX_TENTATIVAS:
                time.sleep(2 ** tentativa)

    raise RuntimeError("Falha ao obter resposta válida do VLM após várias tentativas.")


# ----------------------------------------------------------------------
# 3) LOG EM CSV
# ----------------------------------------------------------------------
def carregar_pares_ja_processados():
    """
    Devolve o conjunto {(arquivo, versao_prompt)} já registrado no log.
    Assim, a mesma imagem pode ser reprocessada com um prompt NOVO, mas não com o mesmo.
    """
    if not os.path.exists(ARQUIVO_LOG):
        return set()

    with open(ARQUIVO_LOG, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames != COLUNAS_LOG:
            raise RuntimeError(
                f"O cabeçalho de '{ARQUIVO_LOG}' não bate com as colunas atuais.\n"
                f"Renomeie o log antigo (ex.: log_triagem_v2.csv) e rode de novo."
            )
        return {(linha["arquivo"], linha["versao_prompt"]) for linha in leitor}


def registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, resposta_bruta, p_tokens, c_tokens):
    """Acrescenta uma linha ao CSV (cria o arquivo com cabeçalho se for o primeiro registro)."""
    arquivo_novo = not os.path.exists(ARQUIVO_LOG)
    linha = {
        "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arquivo": nome_arquivo,
        "versao_prompt": VERSAO_PROMPT,
        "modelo": MODELO_VLM,
        "largura_orig": tamanho_orig[0],
        "altura_orig": tamanho_orig[1],
        "contem_rostos_visiveis": dados["contem_rostos_visiveis"],
        "imagem_preto_e_branco": dados["imagem_preto_e_branco"],
        "dano_predominante": dados["dano_predominante"],
        "danos_encontrados": json.dumps(dados["danos_encontrados"], ensure_ascii=False),
        "avisos_validacao": "; ".join(avisos),
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "resposta_bruta": resposta_bruta,
    }
    with open(ARQUIVO_LOG, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_LOG)
        if arquivo_novo:
            escritor.writeheader()
        escritor.writerow(linha)
    print(f"📄 Registro salvo em {ARQUIVO_LOG}")


# ----------------------------------------------------------------------
# 4) FLUXOS DE USO
# ----------------------------------------------------------------------
def processar_imagem_unica(caminho_imagem, ja_processados=None):
    nome_arquivo = os.path.basename(caminho_imagem)
    if ja_processados is None:
        ja_processados = carregar_pares_ja_processados()

    if (nome_arquivo, VERSAO_PROMPT) in ja_processados:
        print(f"⏭️ '{nome_arquivo}' já processada com {VERSAO_PROMPT}. Ignorando para não gastar créditos.")
        return

    print(f"🚀 Triagem: {nome_arquivo}")
    img_base64, tamanho_orig, caminho_previa = processar_imagem_para_api(caminho_imagem)
    print(f"✅ Prévia em: {caminho_previa} | Resolução original: {tamanho_orig}")

    dados, avisos, bruto, p_tok, c_tok = analisar_danos_vlm(img_base64, tamanho_orig)

    print(f"\n🎯 RESULTADO ({VERSAO_PROMPT})")
    print(json.dumps(dados, indent=4, ensure_ascii=False))
    if avisos:
        print(f"⚠️ Avisos de validação: {avisos}")
    print(f"📊 Tokens -> prompt: {p_tok} | resposta: {c_tok}\n")

    registrar_log_csv(nome_arquivo, tamanho_orig, dados, avisos, bruto, p_tok, c_tok)
    ja_processados.add((nome_arquivo, VERSAO_PROMPT))


def processar_lote(pasta_dataset="dataset", arquivos_especificos=None):
    """
    Processa as imagens da pasta. Se 'arquivos_especificos' for informada (lista de nomes),
    processa só essas, útil para o teste das 8 imagens e para o conjunto de ajuste.
    """
    extensoes_validas = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
    if arquivos_especificos:
        arquivos = list(arquivos_especificos)
    else:
        arquivos = sorted(f for f in os.listdir(pasta_dataset) if f.lower().endswith(extensoes_validas))

    ja_processados = carregar_pares_ja_processados()
    print(f"📦 Lote: {len(arquivos)} imagens ({VERSAO_PROMPT})")

    for indice, arquivo in enumerate(arquivos, start=1):
        print(f"\n[{indice}/{len(arquivos)}]")
        try:
            processar_imagem_unica(os.path.join(pasta_dataset, arquivo), ja_processados)
        except (AuthenticationError, BadRequestError) as erro:
            print(f"🛑 Erro de configuração da API, interrompendo o lote: {erro}")
            break
        except Exception as erro:
            print(f"❌ Erro em '{arquivo}': {erro}")


if __name__ == "__main__":
    # Teste das 8 imagens: coloque aqui os nomes dos arquivos (com extensão).
    IMAGENS_DO_TESTE = [
        "kaggle_rosto_0001.jpg",
        "kaggle_rosto_0011.jpg",
        "wikimedia_0046.jpg",
        "wikimedia_0077.jpg",
        "wikimedia_0081.jpg",
        "wikimedia_0185.tif",
        "wikimedia_0186.tif"
    ]
    if IMAGENS_DO_TESTE:
        processar_lote("dataset", IMAGENS_DO_TESTE)
    # Lote completo (só depois de calibrar o prompt): processar_lote("dataset")

'''