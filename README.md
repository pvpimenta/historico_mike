# 🐾 Relatório Pet (v3.0 — Arquitetura Modular)

Prontuário clínico veterinário pessoal em **Streamlit + Supabase**, com leitura de exames e rótulos por IA (Gemini + fallback Groq), **Diário de Comportamento & Álbum Criptografado (Fernet)**, **Lista de Exames a Solicitar**, **Dashboard evolutivo** e **Investigação Clínica Integrada (4 Pilares + Literatura Europe PMC/PubMed)**.

## 📁 Estrutura do Projeto

```text
.
├── app.py                        # Entrypoint enxuto com navegação das 11 abas
├── core/
│   ├── config.py                 # Constantes, datas BR, parsing numérico e SQL helpers
│   ├── db.py                     # CRUD Supabase (historico, perfil, eventos_comportamento, exames_solicitados)
│   ├── crypto_media.py           # Compressão WebP + criptografia Fernet (AES-128 + HMAC) + lazy loading Storage
│   ├── ocr.py                    # OCR local (Tesseract) e leitura de PDF (pdfplumber)
│   ├── exams.py                  # Normalização de parâmetros, tendências, tratamentos e duplicados
│   ├── charts.py                 # Gráficos Plotly (evolução, mini-gráficos, timeline, tratamentos, FRR, dietas)
│   ├── reports.py                # Exportação de relatórios clínicos e checklists em PDF (fpdf2)
│   ├── ai_client.py              # Cliente Gemini + fallback automático Groq + pré-triagem econômica
│   ├── literature.py             # Busca científica na API Europe PMC / PubMed + sínteses
│   ├── clinical_engine.py        # Dossiê dos 4 Pilares, detecção local de sinais vermelhos e investigação integrada
│   └── debug_report.py           # Painel de diagnóstico protegido por senha admin
├── ui/                           # Módulos visuais independentes (sidebar + 10 abas + painel hoje)
├── sql/setup_supabase.sql        # Script idempotente para criar tabelas, índices e bucket Storage
├── scripts/gerar_chave_fernet.py # Gerador de chave MEDIA_ENCRYPTION_KEY
├── requirements.txt
├── packages.txt                  # Instala tesseract-ocr no Streamlit Cloud
└── .streamlit/
    ├── config.toml
    └── secrets.toml.example
```

## 🚀 Passo a Passo para Deploy (GitHub + Streamlit Cloud + Supabase)

1. **Banco de Dados e Storage (Supabase):**
   - Abra o **SQL Editor** do seu projeto no Supabase.
   - Cole e execute todo o conteúdo de `sql/setup_supabase.sql`.
   - Em **Storage**, confirme que o bucket privado `eventos-media` foi criado (se usar chave `anon`, configure uma policy permitindo upload/download/remove ou utilize a chave `service_role` apenas nos Secrets privados do app).

2. **Chave de Criptografia das Fotos (Fernet):**
   - Rode localmente `python scripts/gerar_chave_fernet.py` (ou gere uma chave Fernet em Python) e guarde-a em local seguro.
   - Sem `MEDIA_ENCRYPTION_KEY`, as fotos já salvas no Storage não podem ser descriptografadas.

3. **Subir para o GitHub:**
   - Extraia este `.zip`, inicialize/envie para o seu repositório GitHub.
   - **Nunca** envie `.streamlit/secrets.toml` (já protegido pelo `.gitignore`).

4. **Configurar no Streamlit Community Cloud:**
   - Aponte o deploy para `app.py`.
   - Em **Settings → Secrets**, cole o conteúdo preenchido baseado em `.streamlit/secrets.toml.example`.

## 🧪 Rodar Localmente

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Preencha .streamlit/secrets.toml com suas chaves
streamlit run app.py
```

## ⚠️ Aviso Clínico
As análises e hipóteses geradas pela aba **Investigação** têm caráter exclusivamente informativo e de apoio para organizar perguntas e exames a discutir com o **médico-veterinário**. Não substituem consulta, diagnóstico nem prescrição profissional.
