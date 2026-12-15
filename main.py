import os
from dotenv import load_dotenv

# 1. Ele carrega as variáveis de ambiente (como as futuras chaves da API)
# O orquestrador vai ler o arquivo .env de forma segura e invisível
configuracao_segura_carregada = load_dotenv()

def inicializar_orquestrador():
    
   # Função principal que inicia o orquestrador.
   # Nesta fase, apenas validamos se o ambiente de segurança está funcionando. 

    print("Iniciando o Agente Orquestrador.")

    if configuracao_segura_carregada:
        print("Arquivo de configuração (.env) carregado. Segurança ativada.")
    else:
        print("Atenção: Arquivo .env não encontrado. O orquestrador pode falhar ao conectar com a API.")

if __name__ == "__main__":
    inicializar_orquestrador()