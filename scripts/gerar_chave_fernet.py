"""Gera uma chave Fernet válida para usar em MEDIA_ENCRYPTION_KEY nos secrets do Streamlit."""

from cryptography.fernet import Fernet


if __name__ == "__main__":
    chave = Fernet.generate_key().decode("utf-8")
    print("\nCopie e cole a linha abaixo no seu .streamlit/secrets.toml (ou nos Secrets do Streamlit Cloud):\n")
    print(f'MEDIA_ENCRYPTION_KEY = "{chave}"\n')
    print("⚠️  Guarde esta chave em local seguro! Sem ela, não é possível descriptografar fotos já enviadas.")
