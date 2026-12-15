from dotenv import load_dotenv
import replicate
from openai import OpenAI
from PIL import Image  # Biblioteca Pillow para ler a imagem localmente

# 1. Carrega as variáveis de ambiente 
load_dotenv()

def testar_infraestrutura():
  
    #Testa a leitura do dataset local e a conexão com as duas APIs de forma isolada.
   
    print("🔍 Iniciando testes de infraestrutura e conexão...\n")
    
    # TESTE 1: LEITURA LOCAL DO DATASET
    # SUBSTITUA O NOME ABAIXO PELO NOME REAL DA SUA IMAGEM
    caminho_imagem = "dataset/wikimedia_0189.tiff" 
    
    try:
        print(f"Testando leitura da imagem: {caminho_imagem}...")
        imagem = Image.open(caminho_imagem)
        imagem.load() 
        print(f"✅ Sucesso Local: Imagem lida e decodificada! Formato: {imagem.format}, Tamanho: {imagem.size}")
    except Exception as erro:
        print(f"⚠️ Falha ao ler imagem local. Verifique o nome e se ela está na pasta 'dataset/'. Erro: {erro}")
        return 

    print("-" * 40)

    # TESTE 2: OPENAI 
    try:
        print("Testando conexão e saldo com a OpenAI...")
        cliente_openai = OpenAI() 
        resposta = cliente_openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Diga apenas a frase: 'Conexão com a OpenAI OK'."}]
        )
        print(f" Sucesso OpenAI: {resposta.choices[0].message.content}")
    except Exception as erro:
        print(f" Falha na OpenAI. Pode ser falta de saldo/crédito no cartão ou chave errada. Erro: {erro}")

    print("-" * 40)

    # TESTE 3: REPLICATE
    try:
        print("Testando conexão de API com o Replicate...")
        modelo = replicate.models.get("sczhou/codeformer")
        print(f" Sucesso Replicate: Conexão validada! Modelo encontrado: {modelo.name}")
        print(" Nota: O envio real da imagem pro Replicate faremos no pipeline final para economizar créditos.")
    except Exception as erro:
        print(f" Falha no Replicate. Verifique a sua REPLICATE_API_TOKEN. Erro: {erro}")

if __name__ == "__main__":
    testar_infraestrutura()