"""
ORQUESTRADOR DE RESTAURAÇÃO  -  versão 4.0 (acompanha a triagem v4, checklist, imagem inteira)

O que mudou em relação à v3.0:
    - Gatilhos de severidade DIFERENTES por grupo (antes era um limite único, >= 2):
          estrutura (Rasgo, Dobra/Vinco, Mancha) -> aciona com severidade >= 1
          cor e textura                          -> aciona com severidade >= 2
      Motivo: a triagem v4 mostrou que o VLM subestima danos estruturais (muitas vezes os marca
      com severidade 1); como o BOPBTL é a única etapa para eles e vem primeiro, um limite mais
      baixo evita deixar um rasgo sem tratamento. Em cor e textura o VLM tende a exagerar
      (severidade 2 por padrão), então o limite continua mais alto para não acionar à toa.
    - Lê a versão da triagem v4 (sem quadrantes). A triagem já entrega os dados limpos
      (booleanos de verdade, severidade inteira), então aqui só lemos e roteamos.

O que este arquivo faz:
    1. Lê o diagnóstico do VLM (log_triagem.csv) de uma versão específica do prompt.
    2. Para cada imagem, decide QUAIS etapas rodar e em que ORDEM, usando regras fixas:
           estrutura (Rasgo, Dobra/Vinco, Mancha)      -> BOPBTL
           cor       (Desbotamento, Descoloração)      -> ajuste tonal em Python 
           textura   (Ruído/Granulação, Baixa resol.)  -> CodeFormer (com rostos) ou Real-ESRGAN
       Cada grupo só é acionado se algum dano dele atingir o limite de severidade DO PRÓPRIO GRUPO
       (SEVERIDADE_MINIMA_POR_GRUPO). Máximo de MAX_ETAPAS por imagem.
    3. Salva TODAS as etapas intermediárias e registra cada decisão em log_orquestrador.csv
       (ferramenta, parâmetros, status, tempo, custo estimado), para você medir depois.

O que ele não faz:
    - Não faz reversão automática nem avalia qualidade durante a execução (decisão de escopo:
      a degradação é medida depois, offline, usando as intermediárias salvas).
    - Não usa o dano "predominante" para rotear; ele só serve para comparar com o seu rótulo.
    - Não tem máscaras: por isso rasgos grandes e manchas ficam só parcialmente cobertos
      (limitação do BOPBTL a documentar no TCC).
    - Não esconde falhas: etapa que falha NÃO conta como intervenção e fica marcada no log.

COMO USAR:
    1. Preencha a seção "MODELOS DO REPLICATE" (procure por  <<< PREENCHER  e  <<< CONFIRMAR).
    2. Deixe MODO_SIMULACAO = True e rode: ele só mostra o roteamento e o custo estimado, sem
       chamar a API (não gasta nada). Confira se as decisões fazem sentido.
    3. Teste com poucas imagens (IMAGENS_ESPECIFICAS). Só depois use MODO_SIMULACAO = False.
"""

import os
import csv
import json
import time
import shutil
import hashlib

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image

load_dotenv()  # carrega REPLICATE_API_TOKEN do .env

# CONFIGURAÇÕES GERAIS (mexa só aqui)
MODO_SIMULACAO = True            # True = só planeja e estima custo; False = chama a API de verdade
# Qual versão do log de triagem usar. Deve ser IGUAL ao texto que a triagem v4 imprime e grava na
# coluna versao_prompt (confira no seu log_triagem.csv; se mudou modelo ou modo, ajuste aqui).
VERSAO_PROMPT_TRIAGEM = "v4.0_checklist__gpt-4o-mini__inteira"
VERSAO_PIPELINE = "dinamico_v4"       
IMAGENS_ESPECIFICAS = []
ARQUIVO_LOG_TRIAGEM = "log_triagem.csv"
ARQUIVO_LOG_ORQUESTRADOR = "log_orquestrador.csv"
ARQUIVO_SIMULACAO = "simulacao_roteamento.csv"
PASTA_DATASET = "dataset"
PASTA_ENTRADAS = "entradas_padronizadas"   
PASTA_SAIDA = "output_restauracao"          

SEVERIDADE_MINIMA_POR_GRUPO = {
    "estrutura": 1,   
    "cor": 2,
    "textura": 2,
}
SEVERIDADE_MINIMA_PADRAO = 2   
MAX_ETAPAS = 3
GRUPOS_DE_DANO = {
    "estrutura": {"Rasgo", "Dobra/Vinco", "Mancha"},
    "cor": {"Desbotamento", "Descoloração"},
    "textura": {"Ruído/Granulação", "Baixa resolução"},
}
ORDEM_DAS_ETAPAS = ["estrutura", "cor", "textura"]   

PULAR_TEXTURA_SE_BOPBTL_JA_RODOU = False


LADO_MAXIMO_ENTRADA = 1440

PIXELS_MAXIMOS_BOPBTL = 400_000


PRESERVAR_COR_APOS_BOPBTL = True


FORCA_DESBOTAMENTO = 0.6
FORCA_DESCOLORACAO = 0.6

MAX_TENTATIVAS_API = 3
TEMPO_LIMITE_DOWNLOAD_S = 120


MODELOS = {
    "bopbtl": {
        "referencia": "microsoft/bringing-old-photos-back-to-life:c75db81db6cbd809d93cc3b7e7a088a351a3349c9fa02b6d393e35e0d51ba799", 
        "campo_imagem": "image",                                                        
        "parametros": {
            "HR": False,         
            "with_scratch": True,   
        },
    },
    "codeformer": {
        "referencia": "sczhou/codeformer:7de2ea26c616d5bf2245ad0d5e24f0ff9a6204578a5c876db53142edd9d2cd56",                          
        "campo_imagem": "image",                                                   
        "parametros": {
            "codeformer_fidelity": 0.7,   
            "face_upsample": True,        
            "background_enhance": True,  
            "upscale": 2,                 
        },
    },
    "real_esrgan": {
        "referencia": "nightmareai/real-esrgan:f121d640bd286e1fdc67f9799164c1d5be36ff74576ee11c803ae5b665dd46aa",                      
        "campo_imagem": "image",                                                       
        "parametros": {
            "scale": 2,          
            "face_enhance": False,  
        },
    },
}


CUSTO_ESTIMADO_USD = {
    "bopbtl": 0.0092,      
    "codeformer": 0.0032,    
    "real_esrgan": 0.0012,    
    "python_local": 0.0,
}

COLUNAS_LOG = [
    "data_hora", "modo", "arquivo", "versao_prompt_triagem", "versao_pipeline",
    "etapas_planejadas", "etapas_ok", "status_final", "custo_estimado_total_usd",
    "danos_sem_ferramenta", "detalhes_etapas", "caminho_final",
]



# LEITURA DA TRIAGEM

def ler_triagem():
    if not os.path.exists(ARQUIVO_LOG_TRIAGEM):
        raise FileNotFoundError(f"'{ARQUIVO_LOG_TRIAGEM}' não encontrado. Rode a triagem primeiro.")

    obrigatorias = {"arquivo", "versao_prompt", "danos_encontrados", "contem_rostos_visiveis"}
    por_arquivo = {}
    with open(ARQUIVO_LOG_TRIAGEM, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        faltando = obrigatorias - set(leitor.fieldnames or [])
        if faltando:
            raise RuntimeError(f"Faltam colunas no log da triagem: {sorted(faltando)}")
        for linha in leitor:
            if linha["versao_prompt"] == VERSAO_PROMPT_TRIAGEM:
                por_arquivo[linha["arquivo"]] = linha

    if IMAGENS_ESPECIFICAS:
        por_arquivo = {a: l for a, l in por_arquivo.items() if a in IMAGENS_ESPECIFICAS}
    return list(por_arquivo.values())


def interpretar_linha(linha):
    raw_json = json.loads(linha["danos_encontrados"])
    
    if isinstance(raw_json, dict) and "avaliacao_por_categoria" in raw_json:
        danos_lista = [{"categoria": k, "severidade": v["severidade"]} 
                       for k, v in raw_json["avaliacao_por_categoria"].items()]
    else:
        danos_lista = raw_json

    return {
        "arquivo": linha["arquivo"],
        "danos": danos_lista,
        "contem_rostos": linha["contem_rostos_visiveis"].strip().lower() == "true",
        "preto_e_branco": linha.get("imagem_preto_e_branco", "").strip().lower() == "true",
    }


# DECISÃO

def montar_plano(danos, contem_rostos):
    plano = []
    for etapa in ORDEM_DAS_ETAPAS:
        # cada grupo usa o SEU limite de severidade (estrutura >= 1; cor e textura >= 2)
        limite = SEVERIDADE_MINIMA_POR_GRUPO[etapa]
        motivos = [d["categoria"] for d in danos
                   if d["categoria"] in GRUPOS_DE_DANO[etapa] and int(d["severidade"]) >= limite]
        if not motivos:
            continue
        if etapa == "estrutura":
            ferramenta = "bopbtl"
        elif etapa == "cor":
            ferramenta = "python_local"
        else:
            ferramenta = "codeformer" if contem_rostos else "real_esrgan"
        plano.append({"etapa": etapa, "motivos": motivos, "ferramenta": ferramenta})

    plano = plano[:MAX_ETAPAS]
    todas_as_categorias_roteaveis = set().union(*GRUPOS_DE_DANO.values())
    sem_ferramenta = [d["categoria"] for d in danos                        
                      if d["categoria"] not in todas_as_categorias_roteaveis
                      and int(d["severidade"]) >= SEVERIDADE_MINIMA_PADRAO]
    return plano, sem_ferramenta


# ENTRADA PADRONIZADA 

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
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def padronizar_entrada(caminho_original):
    os.makedirs(PASTA_ENTRADAS, exist_ok=True)
    nome_base = os.path.splitext(os.path.basename(caminho_original))[0]
    caminho_padronizado = os.path.join(PASTA_ENTRADAS, f"{nome_base}.png")
    if os.path.exists(caminho_padronizado):
        return caminho_padronizado

    img = Image.open(caminho_original)
    img.load()
    img = converter_para_rgb_sem_distorcer(img)
    if LADO_MAXIMO_ENTRADA:
        img.thumbnail((LADO_MAXIMO_ENTRADA, LADO_MAXIMO_ENTRADA), Image.Resampling.LANCZOS)
    img.save(caminho_padronizado, format="PNG")
    return caminho_padronizado


# FERRAMENTAS

def extrair_bytes_da_saida(saida):
    if not isinstance(saida, (str, bytes, dict)) and not hasattr(saida, "read") and hasattr(saida, "__iter__"):
        saida = list(saida)
    if isinstance(saida, (list, tuple)):
        if not saida:
            raise ValueError("o modelo devolveu uma lista vazia")
        return extrair_bytes_da_saida(saida[0])
    if isinstance(saida, dict):
        for valor in saida.values():
            if hasattr(valor, "read") or (isinstance(valor, str) and valor.startswith("http")):
                return extrair_bytes_da_saida(valor)
        raise ValueError("o dicionário devolvido não contém imagem")
    if hasattr(saida, "read"):
        return saida.read()
    if isinstance(saida, str) and saida.startswith("http"):
        resposta = requests.get(saida, timeout=TEMPO_LIMITE_DOWNLOAD_S)
        resposta.raise_for_status()
        return resposta.content
    raise TypeError(f"tipo de saída não reconhecido: {type(saida)}")


def detectar_extensao(dados):
    if dados[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if dados[:2] == b"\xff\xd8":
        return ".jpg"
    if dados[:4] == b"RIFF" and dados[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("formato de imagem desconhecido na saída do modelo")


def chamar_replicate(chave_modelo, caminho_entrada, caminho_saida_sem_extensao):
    import replicate  

    cfg = MODELOS[chave_modelo]
    ultimo_erro = None
    for tentativa in range(1, MAX_TENTATIVAS_API + 1):
        try:
            with open(caminho_entrada, "rb") as arquivo_imagem:
                entrada = {cfg["campo_imagem"]: arquivo_imagem, **cfg["parametros"]}
                saida = replicate.run(cfg["referencia"], input=entrada)
            dados = extrair_bytes_da_saida(saida)
            caminho_saida = caminho_saida_sem_extensao + detectar_extensao(dados)
            with open(caminho_saida, "wb") as f:
                f.write(dados)
            return caminho_saida
        except Exception as erro:
            ultimo_erro = erro
            print(f" {chave_modelo}: tentativa {tentativa}/{MAX_TENTATIVAS_API} falhou: {erro}")
            if tentativa < MAX_TENTATIVAS_API:
                time.sleep(2 ** tentativa)
    raise RuntimeError(f"{chave_modelo} falhou após {MAX_TENTATIVAS_API} tentativas: {ultimo_erro}")


def corrigir_desbotamento(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    luz = lab[:, :, 0].astype(np.float32)
    baixo, alto = np.percentile(luz, [1, 99])
    if alto - baixo < 10:     
        return img_bgr
    luz_esticada = np.clip((luz - baixo) / (alto - baixo) * 255.0, 0, 255).astype(np.uint8)
    lab_tratada = lab.copy()
    lab_tratada[:, :, 0] = luz_esticada
    tratada = cv2.cvtColor(lab_tratada, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(tratada, FORCA_DESBOTAMENTO, img_bgr, 1 - FORCA_DESBOTAMENTO, 0)


def corrigir_descoloracao(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    canal_a = lab[:, :, 1].astype(np.float32)
    canal_b = lab[:, :, 2].astype(np.float32)
    canal_a += (128.0 - canal_a.mean()) * FORCA_DESCOLORACAO
    canal_b += (128.0 - canal_b.mean()) * FORCA_DESCOLORACAO
    lab_tratada = lab.copy()
    lab_tratada[:, :, 1] = np.clip(canal_a, 0, 255).astype(np.uint8)
    lab_tratada[:, :, 2] = np.clip(canal_b, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab_tratada, cv2.COLOR_LAB2BGR)


def aplicar_ajuste_tonal(caminho_entrada, caminho_saida, motivos, preto_e_branco):
    img = cv2.imread(caminho_entrada, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"não consegui ler {caminho_entrada}")

    img = corrigir_desbotamento(img)
    img = corrigir_descoloracao(img)
    cv2.imwrite(caminho_saida, img)

    detectados = "+".join(m for m in motivos if m in ("Desbotamento", "Descoloração"))
    observacao = f"contraste+dominante_aplicados (detectado: {detectados})"
    if preto_e_branco:
        observacao += ";foto_monocromatica_tom_neutralizado"
    return observacao


def saida_identica_a_entrada(caminho_entrada, caminho_saida):
    a = np.array(Image.open(caminho_entrada).convert("RGB"))
    b = np.array(Image.open(caminho_saida).convert("RGB"))
    return a.shape == b.shape and np.array_equal(a, b)


def reduzir_para_bopbtl(caminho_entrada, caminho_saida):
    img = Image.open(caminho_entrada)
    largura, altura = img.size
    if largura * altura <= PIXELS_MAXIMOS_BOPBTL:
        return caminho_entrada, ""
    fator = (PIXELS_MAXIMOS_BOPBTL / (largura * altura)) ** 0.5
    nova = (int(largura * fator), int(altura * fator))
    img.convert("RGB").resize(nova, Image.Resampling.LANCZOS).save(caminho_saida, format="PNG")
    return caminho_saida, f"entrada_reduzida_{largura}x{altura}_para_{nova[0]}x{nova[1]}"


def preservar_cor_original(caminho_original, caminho_bopbtl, caminho_saida):
    original = cv2.imread(caminho_original, cv2.IMREAD_COLOR)
    restaurada = cv2.imread(caminho_bopbtl, cv2.IMREAD_COLOR)
    if original is None or restaurada is None:
        raise ValueError("não consegui ler as imagens para preservar a cor")
    altura, largura = restaurada.shape[:2]
    original = cv2.resize(original, (largura, altura), interpolation=cv2.INTER_AREA)
    lab_restaurada = cv2.cvtColor(restaurada, cv2.COLOR_BGR2LAB)
    lab_original = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)
    lab_final = lab_restaurada.copy()
    lab_final[:, :, 1:] = lab_original[:, :, 1:]      # troca só os canais de cor
    cv2.imwrite(caminho_saida, cv2.cvtColor(lab_final, cv2.COLOR_LAB2BGR))
    return caminho_saida


# EXECUÇÃO DE UMA IMAGEM

def executar_plano_da_imagem(info, plano, caminho_padronizado, nome_base):
    pasta_intermediarias = os.path.join(PASTA_SAIDA, "intermediarias", nome_base)
    os.makedirs(pasta_intermediarias, exist_ok=True)

    resultados = []
    caminho_atual = caminho_padronizado
    bopbtl_ja_rodou = False

    for passo in plano:
        etapa, ferramenta = passo["etapa"], passo["ferramenta"]
        numero = ORDEM_DAS_ETAPAS.index(etapa) + 1
        base_saida = os.path.join(pasta_intermediarias, f"{numero:02d}_{etapa}")
        resultado = {
            "etapa": etapa, "ferramenta": ferramenta, "motivos": passo["motivos"],
            "parametros": MODELOS[ferramenta]["parametros"] if ferramenta in MODELOS else {
                "forca_desbotamento": FORCA_DESBOTAMENTO, "forca_descoloracao": FORCA_DESCOLORACAO},
            "custo_estimado_usd": CUSTO_ESTIMADO_USD.get(ferramenta), "segundos": 0.0,
            "status": "", "observacao": "", "saida": "",
        }

        if etapa == "textura" and PULAR_TEXTURA_SE_BOPBTL_JA_RODOU and bopbtl_ja_rodou:
            resultado["status"] = "pulada_por_trava"
            resultado["custo_estimado_usd"] = 0.0
            resultados.append(resultado)
            continue

        inicio = time.time()
        try:
            if ferramenta == "python_local":
                caminho_saida = base_saida + ".png"
                resultado["observacao"] = aplicar_ajuste_tonal(
                    caminho_atual, caminho_saida, passo["motivos"], info["preto_e_branco"])
            else:
                entrada_do_modelo = caminho_atual
                if ferramenta == "bopbtl":
                    entrada_do_modelo, aviso_reducao = reduzir_para_bopbtl(
                        caminho_atual, base_saida + "_entrada_reduzida.png")
                    resultado["observacao"] = aviso_reducao   # fica registrado no log
                caminho_saida = chamar_replicate(ferramenta, entrada_do_modelo, base_saida)
                if ferramenta == "bopbtl" and PRESERVAR_COR_APOS_BOPBTL:
                    caminho_saida = preservar_cor_original(
                        caminho_atual, caminho_saida, base_saida + "_cor_preservada.png")
                    resultado["observacao"] = (resultado["observacao"] + ";cor_original_preservada").lstrip(";")



            if saida_identica_a_entrada(caminho_atual, caminho_saida):
                resultado["status"] = "suspeita_saida_igual_a_entrada"
            else:
                resultado["status"] = "ok"
                resultado["saida"] = caminho_saida
                caminho_atual = caminho_saida
                if ferramenta == "bopbtl":
                    bopbtl_ja_rodou = True
        except Exception as erro:
            resultado["status"] = "falhou"
            resultado["observacao"] = str(erro)[:300]
        resultado["segundos"] = round(time.time() - inicio, 1)
        print(f"   → {etapa:<9} [{ferramenta}] {resultado['status']} ({resultado['segundos']}s)")
        resultados.append(resultado)

    return resultados, caminho_atual


def calcular_status_final(plano, resultados):
    if not plano:
        return "nada_a_fazer"
    oks = sum(1 for r in resultados if r["status"] == "ok")
    pulos = sum(1 for r in resultados if r["status"] == "pulada_por_trava")
    if oks + pulos == len(plano):
        return "concluida"
    return "parcial" if oks > 0 else "falhou"


def somar_custos(itens):
    return round(sum(c for c in itens if c is not None), 5)


# LOGS
def carregar_ja_executados():
    if not os.path.exists(ARQUIVO_LOG_ORQUESTRADOR):
        return set()
    with open(ARQUIVO_LOG_ORQUESTRADOR, newline="", encoding="utf-8-sig") as f:
        leitor = csv.DictReader(f)
        if leitor.fieldnames != COLUNAS_LOG:
            raise RuntimeError(
                f"O cabeçalho de '{ARQUIVO_LOG_ORQUESTRADOR}' não bate com as colunas atuais.\n"
                "Renomeie o log antigo e rode de novo.")
        return {
            (l["arquivo"], l["versao_prompt_triagem"], l["versao_pipeline"])
            for l in leitor
            if l["modo"] == "real" and l["status_final"] in ("concluida", "nada_a_fazer")
        }


def registrar_log(linha):
    novo = not os.path.exists(ARQUIVO_LOG_ORQUESTRADOR)
    with open(ARQUIVO_LOG_ORQUESTRADOR, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_LOG)
        if novo:
            escritor.writeheader()
        escritor.writerow(linha)


def verificar_configuracao_modelos(ferramentas_necessarias):
    pendentes = [
        f for f in ferramentas_necessarias
        if f in MODELOS and "COLE_AQUI" in MODELOS[f]["referencia"]
    ]
    if pendentes:
        raise RuntimeError(
            f"Preencha a versão (referencia) em MODELOS para: {pendentes}.\n"
            "Procure por  <<< PREENCHER  no começo do arquivo.")



def executar_orquestrador():
    linhas = [interpretar_linha(l) for l in ler_triagem()]
    modo = "simulacao" if MODO_SIMULACAO else "real"
    print(f"⚙️ Orquestrador ({modo}) | triagem {VERSAO_PROMPT_TRIAGEM} | {len(linhas)} imagens\n")
    if not linhas:
        print("Nenhuma imagem encontrada para essa versão de triagem.")
        return

    planos = {i["arquivo"]: montar_plano(i["danos"], i["contem_rostos"]) for i in linhas}

    if not MODO_SIMULACAO:
        usadas = {p["ferramenta"] for plano, _ in planos.values() for p in plano}
        verificar_configuracao_modelos(usadas)

    ja_executados = set() if MODO_SIMULACAO else carregar_ja_executados()
    contagem_ferramentas = {}
    custos_conhecidos = []
    linhas_simulacao = []

    for indice, info in enumerate(linhas, start=1):
        arquivo = info["arquivo"]
        plano, sem_ferramenta = planos[arquivo]
        etapas_txt = " > ".join(f"{p['etapa']}[{p['ferramenta']}]" for p in plano) or "(nada a fazer)"
        print(f"[{indice}/{len(linhas)}] {arquivo}: {etapas_txt}")
        if sem_ferramenta:
            print(f"   ℹ️ Danos sem ferramenta: {sem_ferramenta}")

        if MODO_SIMULACAO:
            custo_img = [CUSTO_ESTIMADO_USD.get(p["ferramenta"]) for p in plano]
            for p in plano:
                contagem_ferramentas[p["ferramenta"]] = contagem_ferramentas.get(p["ferramenta"], 0) + 1
            custos_conhecidos.extend(custo_img)
            linhas_simulacao.append({
                "arquivo": arquivo, "plano": etapas_txt,
                "motivos": json.dumps({p["etapa"]: p["motivos"] for p in plano}, ensure_ascii=False),
                "danos_sem_ferramenta": ";".join(sem_ferramenta),
                "custo_estimado_usd": somar_custos(custo_img),
            })
            continue

        chave = (arquivo, VERSAO_PROMPT_TRIAGEM, VERSAO_PIPELINE)
        if chave in ja_executados:
            print(" Já executada com esta configuração. Ignorando para não gastar créditos.\n")
            continue

        caminho_original = os.path.join(PASTA_DATASET, arquivo)
        if not os.path.exists(caminho_original):
            print(" Arquivo não encontrado no dataset. Pulando.\n")
            continue

        nome_base = os.path.splitext(arquivo)[0]
        try:
            caminho_padronizado = padronizar_entrada(caminho_original)
            resultados, caminho_atual = executar_plano_da_imagem(info, plano, caminho_padronizado, nome_base)

            pasta_finais = os.path.join(PASTA_SAIDA, "finais")
            os.makedirs(pasta_finais, exist_ok=True)
            extensao_final = os.path.splitext(caminho_atual)[1]
            caminho_final = os.path.join(pasta_finais, f"{nome_base}{extensao_final}")
            shutil.copy(caminho_atual, caminho_final)

            # só conta custo de chamadas que de fato foram feitas (ok, suspeita ou falha após tentativas)
            custo_total = somar_custos(
                r["custo_estimado_usd"] for r in resultados if r["status"] != "pulada_por_trava")
            status_final = calcular_status_final(plano, resultados)
            registrar_log({
                "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"), "modo": "real", "arquivo": arquivo,
                "versao_prompt_triagem": VERSAO_PROMPT_TRIAGEM, "versao_pipeline": VERSAO_PIPELINE,
                "etapas_planejadas": etapas_txt,
                "etapas_ok": sum(1 for r in resultados if r["status"] == "ok"),
                "status_final": status_final, "custo_estimado_total_usd": custo_total,
                "danos_sem_ferramenta": ";".join(sem_ferramenta),
                "detalhes_etapas": json.dumps(resultados, ensure_ascii=False),
                "caminho_final": caminho_final,
            })
            print(f"   🏁 {status_final} | custo estimado: US$ {custo_total}\n")
        except Exception as erro:
            print(f"  Erro na imagem '{arquivo}': {erro}\n")

    if MODO_SIMULACAO:
        with open(ARQUIVO_SIMULACAO, "w", newline="", encoding="utf-8-sig") as f:
            escritor = csv.DictWriter(f, fieldnames=list(linhas_simulacao[0].keys()))
            escritor.writeheader()
            escritor.writerows(linhas_simulacao)
        print("\nRESUMO DA SIMULAÇÃO")
        for ferramenta, qtd in sorted(contagem_ferramentas.items()):
            print(f"   {ferramenta:<13} {qtd} chamada(s)")
        desconhecidas = [f for f in contagem_ferramentas if CUSTO_ESTIMADO_USD.get(f) is None]
        print(f" Custo estimado (só preços conhecidos): US$ {somar_custos(custos_conhecidos)}")
        if desconhecidas:
            print(f" Sem preço configurado para: {desconhecidas} (custo real será maior).")
        print(f"   Plano por imagem salvo em: {ARQUIVO_SIMULACAO}")


if __name__ == "__main__":
    executar_orquestrador()
