import streamlit as st
import plotly.express as px
import pandas as pd
from PIL import Image, ImageOps
from google import genai
from google.genai import types
from openai import OpenAI
import plotly.graph_objects as go
import time
import json
import datetime
import urllib.parse
import urllib.request
import urllib.error
import base64
from io import BytesIO
from supabase import create_client, Client
import re
import html
import math
import copy
import hashlib
import hmac
import difflib
import unicodedata
import xml.etree.ElementTree as ET
from plotly.subplots import make_subplots

# Bibliotecas de extração local
import pdfplumber
import pytesseract

# Tenta importar fpdf2 para gerar PDF (se instalado)
try:
    from fpdf import FPDF
    FPDF_DISPONIVEL = True
except ImportError:
    FPDF_DISPONIVEL = False

st.set_page_config(page_title="Relatório do Pet", page_icon="🐕", layout="wide")

st.markdown("""
<style>
/* Layout clínico limpo e compatível com tema claro e escuro */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.3);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 14px;
    font-weight: 500;
}
.clin-card {
    background: var(--secondary-background-color, #ffffff);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-top: 3px solid #3b82f6;
    border-radius: 10px;
    padding: 14px 16px;
    min-height: 126px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}
.clin-card.amber { border-top-color: #f59e0b; }
.clin-card.red   { border-top-color: #ef4444; }
.clin-card.teal  { border-top-color: #0d9488; }
.clin-card.slate { border-top-color: #6366f1; }

.clin-card-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.75;
    margin-bottom: 8px;
}
.clin-card-body {
    font-size: 0.9rem;
    color: var(--text-color, #0f172a);
    line-height: 1.48;
}
.clin-empty {
    opacity: 0.62;
    font-size: 0.86rem;
}
.clin-item {
    margin-bottom: 4px;
}
.clin-badge {
    display: inline-block;
    background: rgba(239, 68, 68, 0.12);
    color: #dc2626;
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 2px 4px 2px 0;
}
.clin-badge-more {
    background: rgba(148, 163, 184, 0.18);
    color: var(--text-color, #475569);
    border-color: rgba(148, 163, 184, 0.4);
}
</style>
""", unsafe_allow_html=True)

VERSAO_APP = "2.4 - Prontuário Clínico Integrado"

# ==========================================
# DATAS: PADRÃO BRASILEIRO (DD/MM/AAAA)
# ==========================================
# No banco as datas são guardadas SEMPRE em ISO (AAAA-MM-DD).
# Na tela, nos relatórios, tabelas e gráficos aparecem SEMPRE como DD/MM/AAAA.
FORMATO_DATA_BR = "%d/%m/%Y"
_FORMATOS_ENTRADA = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y")

def _hoje_br():
    """Data de hoje no horário de Brasília (o servidor costuma estar em UTC)."""
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3))).date()

def parse_data(valor):
    """Converte ISO, DD/MM/AAAA, date, datetime ou Timestamp em datetime.date (ou None)."""
    if valor is None:
        return None
    try:
        if pd.isna(valor):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(valor, datetime.datetime):
        return valor.date()
    if isinstance(valor, datetime.date):
        return valor
    texto = re.split(r"[T\s]", str(valor).strip())[0]
    for fmt in _FORMATOS_ENTRADA:
        try:
            return datetime.datetime.strptime(texto, fmt).date()
        except ValueError:
            continue
    return None

def formatar_data_br(valor, vazio="—"):
    """Devolve a data como DD/MM/AAAA; se não der para ler, devolve o texto original."""
    d = parse_data(valor)
    if d:
        return d.strftime(FORMATO_DATA_BR)
    texto = "" if valor is None else str(valor).strip()
    return texto if texto and texto.lower() not in ("nan", "nat", "none") else vazio

def converter_coluna_data(serie):
    """Converte uma coluna com formatos misturados (ISO e DD/MM/AAAA) para datetime."""
    return pd.to_datetime(serie.map(parse_data), errors="coerce")

# ==========================================
# CONFIGURAÇÃO DO BANCO DE DADOS (SUPABASE)
# ==========================================
supabase_url = st.secrets["SUPABASE_URL"]
supabase_key = st.secrets["SUPABASE_KEY"]
supabase: Client = create_client(supabase_url, supabase_key)

# ==========================================
# PROVEDORES DE IA E SISTEMA DE FALLBACK
# ==========================================

# Modelo padrão (pode ser trocado em Secrets: GEMINI_MODEL = "...").
# Se o nome configurado não existir (erro 404), o app tenta automaticamente os modelos ativos abaixo.
MODELO_GEMINI_PADRAO = "gemini-3.8-flash"
MODELO_GEMINI_RESERVA = "gemini-3.5-flash-lite"
MODELOS_GROQ_RESERVA = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")

def _modelo_gemini():
    return st.secrets.get("GEMINI_MODEL", MODELO_GEMINI_PADRAO)


def _erro_transitorio(e):
    t = str(e).lower()
    if "resource_exhausted" in t or "quota" in t:      # cota esgotada: repetir não adianta
        return False
    return any(s in t for s in ("client has been closed", "503", "429", "unavailable",
                                "overloaded", "timeout", "timed out", "connection"))


def _erro_modelo_inexistente(e):
    t = str(e).lower()
    return any(s in t for s in ("404", "not_found", "not found", "no longer available", "decommissioned", "model_not_found"))


def _gemini_generate(contents, config=None, tentativas=3):
    """Chama o Gemini com um cliente NOVO e MANTIDO VIVO durante toda a chamada.
    (O erro 'client has been closed' acontece quando o Client é criado e usado numa
    única linha: o Python o descarta, o __del__ fecha a conexão e a requisição falha.)
    Se o modelo configurado nos Secrets não existir (404), tenta automaticamente os modelos ativos."""
    api_key = st.secrets.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Chave GEMINI_API_KEY não encontrada nos Secrets.")

    modelos = []
    for m in (_modelo_gemini(), MODELO_GEMINI_PADRAO, MODELO_GEMINI_RESERVA):
        if m and m not in modelos:
            modelos.append(m)

    ultimo_erro = None
    for modelo in modelos:
        for i in range(tentativas):
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
            try:
                return client.models.generate_content(model=modelo, contents=contents, config=config)
            except Exception as e:
                ultimo_erro = e
                if _erro_modelo_inexistente(e):
                    break                       # nome de modelo inválido: passa para o próximo
                if not _erro_transitorio(e) or i == tentativas - 1:
                    raise
                time.sleep(1.5 * (i + 1))
            finally:
                try:
                    client.close()
                except Exception:
                    pass
    raise ultimo_erro


def _chamar_gemini(prompt, json_mode=False):
    config = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    return _gemini_generate(prompt, config).text


def _chamar_groq(prompt, json_mode=False):
    api_key = st.secrets.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Chave GROQ_API_KEY não encontrada nos Secrets.")

    groq_secret = st.secrets.get("GROQ_MODEL", MODELOS_GROQ_RESERVA[0])
    modelos_groq = []
    for m in (groq_secret, *MODELOS_GROQ_RESERVA):
        if m and m not in modelos_groq:
            modelos_groq.append(m)

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key
    )

    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
        if "json" not in prompt.lower():
            prompt += "\nResponda estritamente no formato JSON."

    ultimo_erro = None
    for groq_model in modelos_groq:
        try:
            response = client.chat.completions.create(
                model=groq_model,
                messages=[{"role": "user", "content": prompt}],
                timeout=30,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            ultimo_erro = e
            if _erro_modelo_inexistente(e):
                continue
            raise
    raise ultimo_erro


@st.cache_resource
def _cache_ia():
    """Cache de respostas da IA (vale para todas as sessões enquanto o app estiver no ar)."""
    return {}

def _chave_cache(prompt, json_mode, extra=""):
    return hashlib.sha256(f"{json_mode}|{extra}|{prompt}".encode("utf-8")).hexdigest()

def _guardar_cache(chave, valor, limite=200):
    cache = _cache_ia()
    cache[chave] = copy.deepcopy(valor)
    while len(cache) > limite:
        cache.pop(next(iter(cache)))

def _carregar_json(texto):
    """Lê JSON mesmo que a IA devolva cercas ```json ou texto extra ao redor."""
    if isinstance(texto, (dict, list)):
        return texto
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(texto).strip(), flags=re.I)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            return json.loads(m.group(0))
        raise

def executar_ia_com_fallback(prompt, json_mode=False, usar_cache=True):
    chave = _chave_cache(prompt, json_mode)
    cache = _cache_ia()
    if usar_cache and chave in cache:
        st.toast("♻️ Resposta reaproveitada — nenhuma chamada nova à IA.", icon="💾")
        return copy.deepcopy(cache[chave])

    provedores = [
        (f"Gemini ({_modelo_gemini()})", _chamar_gemini, "GEMINI_API_KEY"),
        (f"Groq ({st.secrets.get('GROQ_MODEL', 'openai/gpt-oss-120b')})", _chamar_groq, "GROQ_API_KEY"),
    ]
    erros = []
    for nome_provedor, funcao_provedor, secret in provedores:
        if not st.secrets.get(secret):          # sem chave: nem tenta
            erros.append(f"{nome_provedor}: chave {secret} ausente")
            continue
        try:
            st.toast(f"Analisando com {nome_provedor}...", icon="🔄")
            texto_resposta = funcao_provedor(prompt, json_mode=json_mode)
            resultado = _carregar_json(texto_resposta) if json_mode else texto_resposta
            _guardar_cache(chave, resultado)
            st.toast(f"✅ Sucesso via {nome_provedor}!", icon="🎉")
            return resultado
        except Exception as e:
            erros.append(f"{nome_provedor}: {e}")
            st.toast(f"⚠️ {nome_provedor} indisponível, tentando próximo...", icon="⏳")

    raise RuntimeError("Todos os provedores de IA falharam:\n" + "\n".join(erros))

# ==========================================
# FUNÇÕES DE EXTRAÇÃO LOCAL DE TEXTO (SEM IA)
# ==========================================
def extrair_texto_pdf(arquivo_pdf):
    texto_completo = ""
    try:
        arquivo_pdf.seek(0)
        with pdfplumber.open(arquivo_pdf) as pdf:
            for pagina in pdf.pages:
                texto_pagina = pagina.extract_text()
                if texto_pagina and len(texto_pagina.strip()) > 20:
                    texto_completo += texto_pagina + "\n"
                else:
                    # página escaneada (sem texto digital): OCR local
                    try:
                        texto_completo += extrair_texto_imagem(pagina.to_image(resolution=200).original) + "\n"
                    except Exception:
                        pass
    except Exception as e:
        st.error(f"Erro ao ler PDF: {e}")
    return texto_completo

def _preparar_imagem_ocr(imagem):
    """Cinza + ampliação + contraste: melhora bastante o OCR de fotos de exames."""
    img = ImageOps.exif_transpose(imagem).convert("L")
    maior = max(img.size)
    if maior < 2000:
        fator = 2000 / maior
        img = img.resize((int(img.width * fator), int(img.height * fator)), Image.LANCZOS)
    return ImageOps.autocontrast(img)

def extrair_texto_imagem(imagem):
    try:
        # preserve_interword_spaces mantém as colunas das tabelas de exame separadas
        return pytesseract.image_to_string(_preparar_imagem_ocr(imagem), lang='por',
                                           config='--psm 6 -c preserve_interword_spaces=1')
    except Exception as e:
        st.error(f"Erro no OCR da imagem: {e}")
        return ""

def _foto_para_part(img, lado_max=2400, qualidade=92):
    """Envia a foto à IA como JPEG de alta qualidade. (Ao passar o objeto PIL direto, a biblioteca
    recomprime com qualidade baixa e as letras pequenas de exames e rótulos ficam ilegíveis.)"""
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((lado_max, lado_max))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=qualidade)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

# ==========================================
# FUNÇÕES DO BANCO DE DADOS (HISTÓRICO)
# ==========================================
# SQL que cria a coluna dos itens estruturados (medicamentos, achados, retornos). Rode uma vez no Supabase.
SQL_COLUNA_ITENS = "alter table historico add column if not exists itens jsonb default '{}'::jsonb;"

# Catálogo permanente de parâmetros personalizados por paciente.
# Rode uma única vez no SQL Editor do Supabase antes de usar o cadastro permanente.
SQL_COLUNA_PARAMETROS_PERSONALIZADOS = (
    "alter table perfil add column if not exists parametros_personalizados jsonb "
    "not null default '[]'::jsonb; "
    "notify pgrst, 'reload schema';"
)

def _erro_coluna_itens(e):
    t = str(e).lower()
    return "itens" in t and any(k in t for k in ("column", "schema cache", "pgrst204", "42703"))

def _marcar_coluna_itens_ausente():
    st.session_state["coluna_itens_ausente"] = True
    st.toast("Guardado SEM o tratamento estruturado: falta a coluna 'itens' no Supabase.", icon="⚠️")

def _registro_identico_no_banco(dados):
    """Pergunta ao BANCO (sem usar o cache) se já existe um registro igual: mesmo paciente, data, tipo,
    clínica, resumo e valores. Protege contra duplo clique, reenvio após erro de rede e rerun do Streamlit."""
    try:
        linhas = (supabase.table("historico").select("*").eq("paciente", dados["paciente"])
                  .eq("data", dados["data"]).eq("tipo_documento", dados["tipo_documento"]).execute().data or [])
    except Exception:
        return False                                  # na dúvida, deixa gravar (o aviso de semelhança continua valendo)
    novos, resumo, medico = _assinatura_valores(dados.get("parametros")), _s(dados.get("resumo")), _s(dados.get("medico"))
    if not novos and not resumo:
        return False                                  # registro vazio não prova repetição
    return any(_s(r.get("resumo")) == resumo and _s(r.get("medico")) == medico
               and _assinatura_valores(r.get("parametros")) == novos for r in linhas)

def salvar_registro(paciente, data, medico, tipo_documento, resumo, parametros, itens=None, forcar=False):
    try:
        dados = {
            "paciente": paciente,
            "data": data,
            "medico": medico,
            "tipo_documento": tipo_documento,
            "resumo": resumo,
            "parametros": parametros
        }
        if not forcar and _registro_identico_no_banco(dados):
            _buscar_historico.clear()
            st.toast("Este registo já estava guardado — não foi duplicado.", icon="♻️")
            return True
        itens_ok = normalizar_itens(itens)
        if itens_ok:
            dados["itens"] = itens_ok
        try:
            supabase.table("historico").insert(dados).execute()
        except Exception as e:
            if "itens" in dados and _erro_coluna_itens(e):      # tabela ainda sem a coluna: guarda o resto
                dados.pop("itens")
                supabase.table("historico").insert(dados).execute()
                _marcar_coluna_itens_ausente()
            else:
                raise
        _buscar_historico.clear()
        return True
    except Exception as e:
        _buscar_historico.clear()      # o insert pode ter sido aceito mesmo com erro na resposta: força reler o banco
        st.error(f"Erro ao salvar no Supabase: {e}")
        return False

TAMANHO_PAGINA = 1000          # limite de linhas por consulta do Supabase

def _ler_tabela_historico(pagina=TAMANHO_PAGINA, max_paginas=200):
    """Lê a tabela inteira em páginas (o Supabase devolve no máximo 1000 linhas por consulta)."""
    linhas, inicio = [], 0
    for _ in range(max_paginas):
        lote = supabase.table("historico").select("*").order("id").range(inicio, inicio + pagina - 1).execute().data or []
        linhas += lote
        if len(lote) < pagina:
            break
        inicio += pagina
    return linhas

@st.cache_data(ttl=300, show_spinner=False)
def _buscar_historico():
    linhas = _ler_tabela_historico()
    return pd.DataFrame(linhas) if linhas else pd.DataFrame()

def carregar_historico():
    try:
        return _buscar_historico()
    except Exception as e:
        st.error(f"Erro ao carregar dados do Supabase: {e}")
        return pd.DataFrame()

def excluir_registro(id_registro):
    try:
        supabase.table("historico").delete().eq("id", id_registro).execute()
        _buscar_historico.clear()
        return True
    except Exception as e:
        st.error(f"Erro ao excluir do Supabase: {e}")
        return False

def atualizar_registro(id_registro, paciente, data, medico, tipo_documento, resumo, parametros, itens=None):
    try:
        dados = {
            "paciente": paciente,
            "data": data,
            "medico": medico,
            "tipo_documento": tipo_documento,
            "resumo": resumo,
            "parametros": parametros
        }
        if itens is not None:
            dados["itens"] = normalizar_itens(itens)
        try:
            supabase.table("historico").update(dados).eq("id", id_registro).execute()
        except Exception as e:
            if "itens" in dados and _erro_coluna_itens(e):
                dados.pop("itens")
                supabase.table("historico").update(dados).eq("id", id_registro).execute()
                _marcar_coluna_itens_ausente()
            else:
                raise
        _buscar_historico.clear()
        return True
    except Exception as e:
        st.error(f"Erro ao atualizar no Supabase: {e}")
        return False

def gerar_backup_json(df=None):
    if df is None:
        df = carregar_historico()
    if not df.empty:
        return df.to_json(orient="records", indent=2, force_ascii=False)
    return None

_COLUNAS_BACKUP = ("paciente", "data", "medico", "tipo_documento", "resumo", "parametros", "itens", "created_at")

def _chave_registro(r):
    """Identidade de um registro para não restaurar o mesmo duas vezes."""
    data = parse_data(r.get("data"))
    return (_s(r.get("paciente")), data.isoformat() if data else _s(r.get("data")), _s(r.get("tipo_documento")),
            _s(r.get("medico")), _s(r.get("resumo")), tuple(sorted(_assinatura_valores(r.get("parametros")))))

def registros_a_restaurar(texto_backup, df_atual):
    """Lê um backup (JSON) e devolve só os registros que ainda não estão no banco."""
    lista = json.loads(texto_backup)
    if not isinstance(lista, list):
        raise ValueError("O arquivo não é um backup do Relatório do Pet (esperava uma lista de registros).")
    existentes = set() if df_atual is None or df_atual.empty else {_chave_registro(r) for _, r in df_atual.iterrows()}
    novos = []
    for r in lista:
        if not isinstance(r, dict) or not _s(r.get("paciente")) or not parse_data(r.get("data")):
            continue
        chave = _chave_registro(r)
        if chave in existentes:
            continue
        existentes.add(chave)
        dados = {k: r[k] for k in _COLUNAS_BACKUP if r.get(k) is not None}
        dados["data"] = parse_data(dados["data"]).isoformat()
        if not isinstance(dados.get("created_at", ""), str):
            dados.pop("created_at")
        novos.append(dados)
    return novos

def restaurar_registros(novos):
    """Insere um a um; devolve (quantos entraram, erros)."""
    ok, erros = 0, []
    for dados in novos:
        try:
            try:
                supabase.table("historico").insert(dados).execute()
            except Exception as e:
                if "itens" not in dados or not _erro_coluna_itens(e):
                    raise
                supabase.table("historico").insert({k: v for k, v in dados.items() if k != "itens"}).execute()
                _marcar_coluna_itens_ausente()
            ok += 1
        except Exception as e:
            erros.append(str(e)[:150])
    _buscar_historico.clear()
    return ok, erros

def gerar_ics(titulo, inicio, descricao=""):
    """Evento com alarme, que abre no calendário do iPhone, Android ou computador."""
    def esc(t):
        return str(t).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\r", "").replace("\n", "\\n")
    fmt = "%Y%m%dT%H%M%S"
    uid = hashlib.sha1(f"{titulo}{inicio}".encode("utf-8")).hexdigest()
    linhas = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Relatorio do Pet//PT", "BEGIN:VEVENT", f"UID:{uid}@relatoriodopet",
              f"DTSTAMP:{datetime.datetime.now(datetime.timezone.utc).strftime(fmt)}Z", f"DTSTART:{inicio.strftime(fmt)}",
              f"DTEND:{(inicio + datetime.timedelta(minutes=30)).strftime(fmt)}", f"SUMMARY:{esc(titulo)}",
              f"DESCRIPTION:{esc(descricao)}", "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:{esc(titulo)}",
              "TRIGGER:PT0M", "END:VALARM", "END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(linhas) + "\r\n"

def link_google_agenda(titulo, inicio, descricao=""):
    fmt = "%Y%m%dT%H%M%S"
    q = urllib.parse.urlencode({"action": "TEMPLATE", "text": titulo, "details": descricao, "ctz": "America/Sao_Paulo",
                                "dates": f"{inicio.strftime(fmt)}/{(inicio + datetime.timedelta(minutes=30)).strftime(fmt)}"})
    return "https://calendar.google.com/calendar/render?" + q

def lembretes_do_paciente(df, paciente):
    """Lembretes salvos, com data e hora (a hora fica no começo das observações)."""
    saida = []
    if df is None or df.empty or not {"paciente", "tipo_documento"}.issubset(df.columns):
        return saida
    for _, r in df.iterrows():
        tipo, data = _s(r.get("tipo_documento")), parse_data(r.get("data"))
        if _s(r.get("paciente")) != paciente or not tipo.startswith("Lembrete:") or not data:
            continue
        notas = _s(r.get("resumo"))
        m = re.match(r"⏰ (\d{2}):(\d{2})(?: · )?", notas)
        hora = datetime.time(int(m.group(1)), int(m.group(2))) if m else datetime.time(12, 0)
        saida.append({"id": r.get("id"), "item": tipo[len("Lembrete:"):].strip(), "data": data, "hora": hora,
                      "notas": notas[m.end():] if m else notas})
    return sorted(saida, key=lambda x: (x["data"], x["hora"]))

# ==========================================
# FUNÇÕES DE GERAR RELATÓRIO (PDF / TEXTO)
# ==========================================
def construir_texto_relatorio(paciente, data_inicio, data_fim, incluir_resumo, incluir_detalhes, resumo_ia, df_periodo):
    linhas = []
    linhas.append("==================================================")
    linhas.append(f"       RELATÓRIO CLÍNICO VETERINÁRIO - {paciente.upper()}")
    linhas.append("==================================================")
    linhas.append(f"Período: {formatar_data_br(data_inicio)} até {formatar_data_br(data_fim)}")
    linhas.append(f"Data de Emissão: {formatar_data_br(_hoje_br())}")
    linhas.append("--------------------------------------------------\n")

    if incluir_resumo and resumo_ia:
        linhas.append("📌 RESUMO CLÍNICO (SÍNTESE DA IA):")
        linhas.append(resumo_ia)
        linhas.append("\n--------------------------------------------------\n")

    if incluir_detalhes:
        linhas.append(f"📋 HISTÓRICO DE REGISTROS E CONSULTAS ({len(df_periodo)} registro(s)):")
        linhas.append("")
        if not df_periodo.empty:
            for idx, row in df_periodo.iterrows():
                linhas.append(f"🗓️ Data: {formatar_data_br(row['data'])} | Tipo: {row['tipo_documento']}")
                linhas.append(f"🏥 Local/Médico: {_s(row['medico']) or '—'}")
                linhas.append(f"📝 Detalhes: {_s(row['resumo']) or '—'}")

                params = row.get("parametros")
                if isinstance(params, str):
                    try:
                        params = json.loads(params)
                    except Exception:
                        params = {}
                if isinstance(params, dict) and len(params) > 0:
                    linhas.append("📊 Parâmetros:")
                    for k, v in params.items():
                        if isinstance(v, dict) and "valor" in v:
                            ref = f" (Ref: {v.get('ref_min')} a {v.get('ref_max')})" if v.get('ref_min') is not None and v.get('ref_max') is not None else ""
                            linhas.append(f"   - {k}: {v['valor']} {v.get('unidade', '')}{ref}")
                        else:
                            linhas.append(f"   - {k}: {v}")
                itens_row = normalizar_itens(row.get("itens")) if "itens" in row.index else {}
                comp_row = itens_row.get("comportamento") if isinstance(itens_row.get("comportamento"), dict) else {}
                if comp_row:
                    if comp_row.get("descricao_visual_ia"):
                        linhas.append(f"   - Descrição visual (IA): {comp_row['descricao_visual_ia']}")
                    fotos_row = itens_row.get("fotos") or []
                    if fotos_row:
                        linhas.append(f"   - Álbum do evento: {len(fotos_row)} mídia(s) salva(s) no aplicativo")
                sol_row = itens_row.get("exame_solicitado") if isinstance(itens_row.get("exame_solicitado"), dict) else {}
                if sol_row:
                    if sol_row.get("preparo"):
                        linhas.append(f"   - Preparo: {sol_row['preparo']}")
                    if sol_row.get("prazo"):
                        linhas.append(f"   - Prazo alvo: {formatar_data_br(sol_row['prazo'])}")
                linhas.append("-" * 40)
        else:
            linhas.append("Nenhum registro encontrado no período selecionado.")

    return "\n".join(linhas)

def limpar_texto_pdf(texto):
    substituicoes = {
        "📌": "-> ", "📋": "-> ", "🗓️ ": "", "🏥 ": "",
        "📝 ": "", "📊 ": "", "🐶": "", "🩺": "", "☁️": "", "✨": ""
    }
    substituicoes.update({"–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "•": "-",
                          "→": "->", "≥": ">=", "≤": "<=", "…": "...", "**": ""})
    for emoji, text_sub in substituicoes.items():
        texto = str(texto).replace(emoji, text_sub)
    return re.sub(r'[^\x00-\xFF]', '', texto)

def gerar_pdf_bytes(texto_relatorio):
    if not FPDF_DISPONIVEL:
        return None

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    texto_limpo = limpar_texto_pdf(texto_relatorio)

    # Garantir que a cor da fonte é preta (R=0, G=0, B=0), sem azul!
    pdf.set_text_color(0, 0, 0)

    for linha in texto_limpo.split('\n'):
        linha_str = linha.strip()
        if not linha_str:
            pdf.ln(3)
            continue

        # Títulos principais maiores para destacar bem no telemóvel
        if "RELATORIO CLINICO" in linha_str or "RELATÓRIO CLÍNICO" in linha_str:
            pdf.set_font("Helvetica", style="B", size=14)
            try:
                pdf.cell(pdf.epw, 8, linha_str, align="C", new_x="LMARGIN", new_y="NEXT")
            except Exception:
                pdf.cell(0, 8, linha_str, ln=True, align="C")
            pdf.set_font("Helvetica", size=12)

        # Subtítulos
        elif any(t in linha_str for t in ("RESUMO CLINICO", "RESUMO CLÍNICO", "HISTORICO DE REGISTROS", "HISTÓRICO DE REGISTROS")):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=12)
            try:
                pdf.multi_cell(pdf.epw, 7, linha_str, new_x="LMARGIN", new_y="NEXT")
            except Exception:
                pdf.multi_cell(0, 7, linha_str)
            pdf.set_font("Helvetica", size=12)

        elif linha_str.startswith("===") or linha_str.startswith("---"):
            pdf.ln(1)

        # Texto normal
        else:
            try:
                pdf.multi_cell(pdf.epw, 6, linha_str, new_x="LMARGIN", new_y="NEXT")
            except Exception:
                pdf.multi_cell(0, 6, linha_str)

    return bytes(pdf.output())

# ==========================================
# FUNÇÕES DO PERFIL (FOTO E DATA NASCIMENTO)
# ==========================================
def image_to_base64(image):
    buffered = BytesIO()
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode()

def calcular_idade(data_nascimento):
    if not data_nascimento:
        return ""
    hoje = _hoje_br()
    anos = hoje.year - data_nascimento.year
    meses = hoje.month - data_nascimento.month
    dias = hoje.day - data_nascimento.day

    if dias < 0:
        meses -= 1
    if meses < 0:
        anos -= 1
        meses += 12

    partes = []
    if anos > 0:
        partes.append(f"{anos} {'ano' if anos == 1 else 'anos'}")
    if meses > 0:
        partes.append(f"{meses} {'mês' if meses == 1 else 'meses'}")
    if not partes:
        partes.append("Menos de 1 mês")

    return " e ".join(partes)

def salvar_perfil(nome_pet, foto_base64=None, data_nascimento=None, raca=None):
    dados = {"nome_pet": nome_pet}
    if foto_base64 is not None:
        dados["foto_base64"] = foto_base64
    if data_nascimento is not None:
        dados["data_nascimento"] = str(data_nascimento)
    if raca is not None:
        dados["raca"] = raca

    try:
        res = supabase.table("perfil").select("*").eq("nome_pet", nome_pet).execute()
        if res.data:
            supabase.table("perfil").update(dados).eq("nome_pet", nome_pet).execute()
        else:
            supabase.table("perfil").insert(dados).execute()
        _buscar_perfil.clear()
        return True
    except Exception as e:
        st.sidebar.error(f"Erro ao salvar perfil: {e}")
        return False

@st.cache_data(ttl=300, show_spinner=False)
def _buscar_perfil(nome_pet):
    res = supabase.table("perfil").select("*").eq("nome_pet", nome_pet).execute()
    return res.data[0] if res.data else {}

def carregar_perfil(nome_pet):
    try:
        return _buscar_perfil(nome_pet)
    except Exception:
        return {}


def especie_do_paciente(nome_pet):
    """Espécie pelo perfil do PRÓPRIO paciente (não pelo que está aberto na barra lateral)."""
    perfil = carregar_perfil(nome_pet)
    return detectar_especie(perfil.get("raca", "") if isinstance(perfil, dict) else "")


def carregar_catalogo_parametros(nome_pet):
    """Lê o catálogo permanente de parâmetros do perfil do paciente."""
    perfil = carregar_perfil(nome_pet)
    bruto = perfil.get("parametros_personalizados", []) if isinstance(perfil, dict) else []
    if isinstance(bruto, str):
        try:
            bruto = json.loads(bruto)
        except Exception:
            bruto = []
    return bruto if isinstance(bruto, list) else []


def salvar_catalogo_parametros(nome_pet, catalogo):
    """Guarda o catálogo no próprio perfil, preservando foto, raça e nascimento."""
    try:
        nome_pet = str(nome_pet or "").strip()
        if not nome_pet:
            raise ValueError("Informe o nome do paciente para salvar o catálogo.")
        existentes = supabase.table("perfil").select("nome_pet").eq("nome_pet", nome_pet).execute().data or []
        if existentes:
            supabase.table("perfil").update({"parametros_personalizados": catalogo}).eq("nome_pet", nome_pet).execute()
        else:
            supabase.table("perfil").insert({
                "nome_pet": nome_pet,
                "parametros_personalizados": catalogo,
            }).execute()
        _buscar_perfil.clear()
        return True, ""
    except Exception as e:
        return False, str(e)

# ==========================================
# ANÁLISE LOCAL DOS EXAMES (SEM IA)
# ==========================================
def _chave(txt):
    txt = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", txt.lower()).strip(" .:;-_")

def _chave_param(txt):
    """Como _chave, mas '_' vale espaço e espaços em volta de '/' são ignorados
    (assim 'peso_kg' = 'peso kg' e 'Albumina / Globulina' = 'albumina/globulina')."""
    return re.sub(r"\s*/\s*", "/", _chave(str(txt).replace("_", " ")))

def para_numero(valor, ponto_decimal=False):
    """Converte '12,5', '7.500', '< 0,5', 12 ou '14.2 g/dL' em float (ou None)."""
    if valor is None or isinstance(valor, bool):
        return None
    if isinstance(valor, (int, float)):
        return None if (isinstance(valor, float) and math.isnan(valor)) else float(valor)
    m = re.search(r"-?\d+(?:[.,]\d+)*", str(valor))
    if not m:
        return None
    t = m.group(0)
    if "." in t and "," in t:
        t = t.replace(".", "").replace(",", ".")
    elif "," in t:
        t = t.replace(",", ".")
    elif (not ponto_decimal and re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", t)
          and not t.lstrip("-").startswith("0.")):
        t = t.replace(".", "")          # 7.500 -> 7500 (milhar no padrão brasileiro)
    try:
        return float(t)
    except ValueError:
        return None

_CHAVES_NOME_PARAM = ("parametro", "nome", "name", "exame")

def _como_dict(params):
    """Aceita dict, texto JSON ou lista de itens ({"parametro": "...", "valor": ...}).
    (Algumas IAs devolvem lista em vez de dict; antes isso era descartado em silêncio.)"""
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            return {}
    if isinstance(params, list):
        convertido = {}
        for item in params:
            if not isinstance(item, dict):
                continue
            nome = next((item[k] for k in _CHAVES_NOME_PARAM if item.get(k)), None)
            if nome:
                # Mantém a primeira ocorrência exata; a função de validação separada
                # informa ao utilizador quando a lista contém o mesmo nome mais de uma vez.
                convertido.setdefault(str(nome), {k: v for k, v in item.items() if k not in _CHAVES_NOME_PARAM})
        params = convertido
    return params if isinstance(params, dict) else {}

def detectar_especie(raca):
    """Identifica 'gato' ou 'cao' a partir do texto do campo Espécie / Raça."""
    txt = _chave(raca or "")
    termos_gato = (
        "gato", "gata", "felin", "cat", "siames", "persa",
        "maine coon", "ragdoll", "sphynx", "bengal", "angora",
    )
    return "gato" if any(t in txt for t in termos_gato) else "cao"


def _iterar_parametros(params):
    """Itera sobre pares (nome, bruto) preservando eventuais repetições em listas."""
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            return
    if isinstance(params, list):
        for item in params:
            if not isinstance(item, dict):
                continue
            nome = next((item[k] for k in _CHAVES_NOME_PARAM if item.get(k)), None)
            if nome:
                yield str(nome), {k: v for k, v in item.items() if k not in _CHAVES_NOME_PARAM}
    elif isinstance(params, dict):
        for nome, bruto in params.items():
            yield str(nome), bruto


def _normalizar_faixa(rmin, rmax):
    """Devolve (min, max) como floats válidos quando max > min; caso contrário (None, None)."""
    a = para_numero(rmin)
    b = para_numero(rmax)
    if a is None or b is None or math.isnan(a) or math.isnan(b) or b <= a:
        return None, None
    return float(a), float(b)


def ref_valida(rmin, rmax):
    a, b = _normalizar_faixa(rmin, rmax)
    return a is not None and b is not None


def classificar_valor(valor, rmin, rmax):
    a, b = _normalizar_faixa(rmin, rmax)
    v = para_numero(valor)
    if a is None or v is None:
        return "sem_ref"
    if v < a:
        return "abaixo"
    if v > b:
        return "acima"
    return "normal"


ROTULO_STATUS = {
    "acima": "⬆️ Acima",
    "abaixo": "⬇️ Abaixo",
    "normal": "✅ Normal",
    "sem_ref": "⚪ Sem referência",
}
_ORDEM_STATUS = {"acima": 0, "abaixo": 1, "normal": 2, "sem_ref": 3}

# ==============================================================================
# CATÁLOGO CLÍNICO MESTRE (FONTE ÚNICA DE VERDADE)
# ==============================================================================
# Cada parâmetro define: grupo, unidade canônica, faixas genéricas (cão/gato),
# apelidos aceitos, regra de conversão ("regra_unid") e termo de literatura.
# A partir deste catálogo são gerados automaticamente REFERENCIAS_PADRAO,
# _APELIDOS, _UNIDADE_PADRAO, _GRUPO_HEMOGRAMA, _GRUPO_BIOQUIMICA e
# _TERMOS_LITERATURA_VET (eliminando divergências entre módulos).

CATALOGO_CLINICO_PADRAO = {
    # ==================== ACOMPANHAMENTO / SINAIS VITAIS ====================
    "Peso": {
        "grupo": "Acompanhamento",
        "unidade": "kg",
        "regra_unid": "peso",
        "apelidos": [
            "peso", "peso corporal", "peso vivo", "weight", "peso kg",
            "peso g", "massa corporal",
        ],
        "literatura": "body weight loss weight gain body condition",
    },
    "Pressão Arterial Sistólica": {
        "grupo": "Acompanhamento",
        "unidade": "mmHg",
        "cao": (90.0, 140.0),
        "gato": (90.0, 140.0),
        "regra_unid": "pressao",
        "apelidos": [
            "pressao arterial sistolica", "pressao sistolica", "pas", "sistolica",
            "pa sistolica", "sbp", "systolic blood pressure", "pressao arterial",
            "pressao arterial doppler", "pa doppler",
        ],
        "literatura": "systemic arterial hypertension systolic blood pressure",
    },
    "Pressão Arterial Diastólica": {
        "grupo": "Acompanhamento",
        "unidade": "mmHg",
        "cao": (60.0, 90.0),
        "gato": (60.0, 90.0),
        "regra_unid": "pressao",
        "apelidos": [
            "pressao arterial diastolica", "pressao diastolica", "pad", "diastolica",
            "pa diastolica", "dbp", "diastolic blood pressure",
        ],
        "literatura": "diastolic blood pressure hypertension veterinary",
    },
    "Pressão Arterial Média": {
        "grupo": "Acompanhamento",
        "unidade": "mmHg",
        "cao": (70.0, 110.0),
        "gato": (70.0, 110.0),
        "regra_unid": "pressao",
        "apelidos": [
            "pressao arterial media", "pressao media", "pam", "pa media",
            "map", "mean arterial pressure",
        ],
        "literatura": "systemic arterial hypertension mean arterial pressure",
    },
    "Pressão Arterial Máxima": {
        "grupo": "Acompanhamento",
        "unidade": "mmHg",
        "cao": (90.0, 140.0),
        "gato": (90.0, 140.0),
        "regra_unid": "pressao",
        "apelidos": [
            "pressao arterial maxima", "pressao maxima", "pa maxima",
            "sistolica maxima", "pas maxima",
        ],
        "literatura": "systemic arterial hypertension systolic blood pressure",
    },
    "Pressão Arterial Mínima": {
        "grupo": "Acompanhamento",
        "unidade": "mmHg",
        "cao": (90.0, 140.0),
        "gato": (90.0, 140.0),
        "regra_unid": "pressao",
        "apelidos": [
            "pressao arterial minima", "pressao minima", "pa minima",
            "sistolica minima", "pas minima",
        ],
        "literatura": "blood pressure veterinary hypertension hypotension",
    },
    "Temperatura": {
        "grupo": "Acompanhamento",
        "unidade": "°C",
        "cao": (37.5, 39.2),
        "gato": (38.0, 39.2),
        "regra_unid": "temperatura",
        "apelidos": ["temperatura", "temperatura retal", "temperatura corporal", "temp"],
        "literatura": "fever hypothermia body temperature",
    },
    "Frequência Cardíaca": {
        "grupo": "Acompanhamento",
        "unidade": "bpm",
        "cao": (60.0, 140.0),
        "gato": (140.0, 220.0),
        "regra_unid": "fc",
        "apelidos": ["frequencia cardiaca", "fc", "batimentos cardiacos", "pulso", "heart rate"],
        "literatura": "tachycardia bradycardia heart rate",
    },
    "Frequência Respiratória": {
        "grupo": "Acompanhamento",
        "unidade": "mpm",
        "cao": (10.0, 35.0),
        "gato": (10.0, 30.0),
        "regra_unid": "fr",
        "apelidos": [
            "frequencia respiratoria", "fr", "frr",
            "frequencia respiratoria em repouso", "respiratory rate",
        ],
        "literatura": "tachypnea respiratory rate",
    },

    # ==================== HEMOGRAMA ====================
    "Hemácias": {
        "grupo": "Hemograma",
        "unidade": "milhões/µL",
        "cao": (5.5, 8.5),
        "gato": (5.0, 10.0),
        "regra_unid": "hemacias",
        "apelidos": [
            "hemacias", "eritrocitos", "rbc", "hemacias totais",
            "contagem de hemacias", "globulos vermelhos",
        ],
        "literatura": "erythrocyte count anemia erythrocytosis",
    },
    "Hemoglobina": {
        "grupo": "Hemograma",
        "unidade": "g/dL",
        "cao": (12.0, 18.0),
        "gato": (8.0, 15.0),
        "regra_unid": "hemoglobina",
        "apelidos": ["hemoglobina", "hgb", "hb"],
        "literatura": "hemoglobin anemia erythrocytosis",
    },
    "Hematócrito": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (37.0, 55.0),
        "gato": (24.0, 45.0),
        "regra_unid": "hematocrito",
        "apelidos": ["hematocrito", "ht", "hct", "volume globular", "vg", "pcv"],
        "literatura": "hematocrit anemia erythrocytosis",
    },
    "VCM": {
        "grupo": "Hemograma",
        "unidade": "fL",
        "cao": (60.0, 77.0),
        "gato": (39.0, 55.0),
        "regra_unid": "fl",
        "apelidos": ["vcm", "mcv", "volume corpuscular medio"],
        "literatura": "mean corpuscular volume microcytosis macrocytosis",
    },
    "HCM": {
        "grupo": "Hemograma",
        "unidade": "pg",
        "cao": (19.5, 24.5),
        "gato": (13.0, 17.0),
        "regra_unid": "pg",
        "apelidos": ["hcm", "mch", "hemoglobina corpuscular media"],
        "literatura": "mean corpuscular hemoglobin",
    },
    "CHCM": {
        "grupo": "Hemograma",
        "unidade": "g/dL",
        "cao": (32.0, 36.0),
        "gato": (30.0, 36.0),
        "regra_unid": "chcm",
        "apelidos": ["chcm", "mchc", "concentracao de hemoglobina corpuscular media"],
        "literatura": "mean corpuscular hemoglobin concentration hypochromia",
    },
    "RDW": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (12.0, 15.0),
        "gato": (14.0, 18.0),
        "regra_unid": "percentual",
        "apelidos": ["rdw", "rdw cv", "indice de anisocitose"],
        "literatura": "red cell distribution width RDW anisocytosis",
    },
    "Reticulócitos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (0.0, 1.5),
        "gato": (0.0, 0.5),
        "regra_unid": "percentual",
        "apelidos": ["reticulocitos (%)", "reticulocitos relativo", "reticulocitos %"],
        "literatura": "reticulocyte count regenerative anemia",
    },
    "Reticulócitos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (0.0, 60000.0),
        "gato": (0.0, 50000.0),
        "milhar": True,
        "regra_unid": "contagem_celulas",
        "apelidos": ["reticulocitos", "reticulocitos (absoluto)", "reticulocitos absoluto"],
        "literatura": "reticulocyte count regenerative anemia",
    },
    "Leucócitos": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (6000.0, 17000.0),
        "gato": (5500.0, 19500.0),
        "milhar": True,
        "regra_unid": "contagem_celulas",
        "apelidos": [
            "leucocitos", "leucocitos totais", "wbc", "global de leucocitos",
            "globulos brancos", "contagem de leucocitos",
        ],
        "literatura": "leukocytosis leukopenia leukogram",
    },
    "Plaquetas": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (200000.0, 500000.0),
        "gato": (300000.0, 800000.0),
        "milhar": True,
        "regra_unid": "contagem_celulas",
        "apelidos": ["plaquetas", "plt", "contagem de plaquetas", "trombocitos"],
        "literatura": "thrombocytopenia thrombocytosis platelet count",
    },
    # --- Diferencial leucocitário: (absoluto) e (%) sempre padronizados e separados ---
    "Neutrófilos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (3000.0, 11500.0),
        "gato": (2500.0, 12500.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": ["neutrofilos", "neutrofilos totais", "neutrofilos (absoluto)", "neutrofilos absoluto"],
        "literatura": "neutrophilia neutropenia leukogram",
    },
    "Neutrófilos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (60.0, 77.0),
        "gato": (35.0, 75.0),
        "regra_unid": "percentual",
        "apelidos": ["neutrofilos (%)", "neutrofilos %", "neutrofilos relativo", "neutrofilos totais (%)"],
        "literatura": "neutrophilia neutropenia leukogram",
    },
    "Neutrófilos Segmentados (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (3000.0, 11500.0),
        "gato": (2500.0, 12500.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": [
            "segmentados", "neutrofilos segmentados", "segmentados (absoluto)",
            "segmentados absoluto", "neutrofilos segmentados (absoluto)",
            "neutrofilos segmentados absoluto",
        ],
        "literatura": "neutrophilia neutropenia leukogram",
    },
    "Neutrófilos Segmentados (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (60.0, 77.0),
        "gato": (35.0, 75.0),
        "regra_unid": "percentual",
        "apelidos": [
            "segmentados (%)", "segmentados %", "segmentados relativo",
            "neutrofilos segmentados (%)", "neutrofilos segmentados %",
            "neutrofilos segmentados relativo",
        ],
        "literatura": "neutrophilia neutropenia leukogram",
    },
    "Neutrófilos Bastonetes (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (0.0, 300.0),
        "gato": (0.0, 300.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": [
            "bastonetes", "neutrofilos bastonetes", "bastonetes (absoluto)",
            "bastonetes absoluto", "neutrofilos bastonetes (absoluto)",
            "neutrofilos bastonetes absoluto",
        ],
        "literatura": "band neutrophils left shift",
    },
    "Neutrófilos Bastonetes (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (0.0, 3.0),
        "gato": (0.0, 3.0),
        "regra_unid": "percentual",
        "apelidos": [
            "bastonetes (%)", "bastonetes %", "bastonetes relativo",
            "neutrofilos bastonetes (%)", "neutrofilos bastonetes %",
        ],
        "literatura": "band neutrophils left shift",
    },
    "Linfócitos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (1000.0, 4800.0),
        "gato": (1500.0, 7000.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": ["linfocitos", "linfocitos totais", "linfocitos (absoluto)", "linfocitos absoluto"],
        "literatura": "lymphocytosis lymphopenia leukogram",
    },
    "Linfócitos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (12.0, 30.0),
        "gato": (20.0, 55.0),
        "regra_unid": "percentual",
        "apelidos": ["linfocitos (%)", "linfocitos %", "linfocitos relativo"],
        "literatura": "lymphocytosis lymphopenia leukogram",
    },
    "Monócitos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (150.0, 1350.0),
        "gato": (0.0, 850.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": ["monocitos", "monocitos (absoluto)", "monocitos absoluto"],
        "literatura": "monocytosis leukogram",
    },
    "Monócitos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (3.0, 10.0),
        "gato": (1.0, 4.0),
        "regra_unid": "percentual",
        "apelidos": ["monocitos (%)", "monocitos %", "monocitos relativo"],
        "literatura": "monocytosis leukogram",
    },
    "Eosinófilos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (100.0, 1250.0),
        "gato": (0.0, 1500.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": ["eosinofilos", "eosinofilos (absoluto)", "eosinofilos absoluto"],
        "literatura": "eosinophilia eosinopenia",
    },
    "Eosinófilos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (2.0, 10.0),
        "gato": (2.0, 12.0),
        "regra_unid": "percentual",
        "apelidos": ["eosinofilos (%)", "eosinofilos %", "eosinofilos relativo"],
        "literatura": "eosinophilia eosinopenia",
    },
    "Basófilos (absoluto)": {
        "grupo": "Hemograma",
        "unidade": "/µL",
        "cao": (0.0, 100.0),
        "gato": (0.0, 100.0),
        "milhar": True,
        "regra_unid": "contagem_diferencial",
        "apelidos": ["basofilos", "basofilos (absoluto)", "basofilos absoluto"],
        "literatura": "basophilia",
    },
    "Basófilos (%)": {
        "grupo": "Hemograma",
        "unidade": "%",
        "cao": (0.0, 1.0),
        "gato": (0.0, 1.0),
        "regra_unid": "percentual",
        "apelidos": ["basofilos (%)", "basofilos %", "basofilos relativo"],
        "literatura": "basophilia",
    },
    "Proteínas Totais Plasmáticas": {
        "grupo": "Hemograma",
        "unidade": "g/dL",
        "cao": (6.0, 8.0),
        "gato": (6.0, 8.0),
        "regra_unid": "proteina_serica",
        "apelidos": [
            "proteinas totais plasmaticas", "proteina plasmatica",
            "proteinas plasmaticas", "ppt", "ptp",
        ],
        "literatura": "plasma total protein hyperproteinemia hypoproteinemia",
    },

    # ==================== BIOQUÍMICA SÉRICA ====================
    "Ureia": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (21.0, 60.0),
        "gato": (42.0, 64.0),
        "regra_unid": "ureia",
        "apelidos": ["ureia", "urea", "ureia serica", "bun", "nitrogenio ureico", "blood urea nitrogen"],
        "literatura": "blood urea nitrogen urea azotemia",
    },
    "Creatinina": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (0.5, 1.5),
        "gato": (0.8, 1.8),
        "regra_unid": "creatinina",
        "apelidos": ["creatinina", "creatinina serica", "crea", "creatinine", "serum creatinine"],
        "literatura": "serum creatinine azotemia renal function",
    },
    "SDMA": {
        "grupo": "Bioquímica",
        "unidade": "µg/dL",
        "cao": (0.0, 14.0),
        "gato": (0.0, 14.0),
        "regra_unid": "sdma",
        "apelidos": ["sdma", "dimetilarginina simetrica"],
        "literatura": "symmetric dimethylarginine SDMA kidney function",
    },
    "ALT (TGP)": {
        "grupo": "Bioquímica",
        "unidade": "U/L",
        "cao": (10.0, 100.0),
        "gato": (10.0, 100.0),
        "regra_unid": "enzima",
        "apelidos": ["alt", "tgp", "alanina aminotransferase", "alt tgp", "tgp alt"],
        "literatura": "alanine aminotransferase ALT liver enzyme",
    },
    "AST (TGO)": {
        "grupo": "Bioquímica",
        "unidade": "U/L",
        "cao": (10.0, 66.0),
        "gato": (10.0, 60.0),
        "regra_unid": "enzima",
        "apelidos": ["ast", "tgo", "aspartato aminotransferase", "ast tgo", "tgo ast"],
        "literatura": "aspartate aminotransferase AST liver muscle",
    },
    "Fosfatase Alcalina": {
        "grupo": "Bioquímica",
        "unidade": "U/L",
        "cao": (20.0, 150.0),
        "gato": (10.0, 100.0),
        "regra_unid": "enzima",
        "apelidos": ["fosfatase alcalina", "fa", "alp", "fal", "alkp"],
        "literatura": "alkaline phosphatase ALP liver enzyme",
    },
    "GGT": {
        "grupo": "Bioquímica",
        "unidade": "U/L",
        "cao": (0.0, 10.0),
        "gato": (0.0, 5.0),
        "regra_unid": "enzima",
        "apelidos": ["ggt", "gama gt", "gamaglutamiltransferase", "gama glutamil transferase"],
        "literatura": "gamma-glutamyl transferase GGT cholestasis liver",
    },
    "Bilirrubina Total": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (0.0, 0.6),
        "gato": (0.0, 0.4),
        "regra_unid": "bilirrubina",
        "apelidos": ["bilirrubina total", "bt", "tbil", "total bilirubin"],
        "literatura": "hyperbilirubinemia bilirubin liver disease",
    },
    "Bilirrubina Direta": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (0.0, 0.3),
        "gato": (0.0, 0.2),
        "regra_unid": "bilirrubina",
        "apelidos": ["bilirrubina direta", "bd", "bilirrubina conjugada"],
        "literatura": "direct bilirubin conjugated hyperbilirubinemia",
    },
    "Bilirrubina Indireta": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (0.0, 0.3),
        "gato": (0.0, 0.2),
        "regra_unid": "bilirrubina",
        "apelidos": ["bilirrubina indireta", "bi", "bilirrubina nao conjugada"],
        "literatura": "indirect bilirubin unconjugated hyperbilirubinemia hemolysis",
    },
    "Glicose": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (70.0, 120.0),
        "gato": (70.0, 150.0),
        "regra_unid": "glicose",
        "apelidos": ["glicose", "glicemia", "glucose", "glu"],
        "literatura": "hyperglycemia hypoglycemia glucose",
    },
    "Proteínas Totais": {
        "grupo": "Bioquímica",
        "unidade": "g/dL",
        "cao": (5.5, 7.5),
        "gato": (6.0, 8.0),
        "regra_unid": "proteina_serica",
        "apelidos": ["proteinas totais", "proteina total", "proteinas totais sericas", "tp"],
        "literatura": "hyperproteinemia OR hypoproteinemia OR total serum protein",
    },
    "Albumina": {
        "grupo": "Bioquímica",
        "unidade": "g/dL",
        "cao": (2.3, 3.8),
        "gato": (2.5, 3.9),
        "regra_unid": "proteina_serica",
        "apelidos": ["albumina", "alb", "albumin"],
        "literatura": "hypoalbuminemia OR hyperalbuminemia OR serum albumin",
    },
    "Globulina": {
        "grupo": "Bioquímica",
        "unidade": "g/dL",
        "cao": (2.5, 4.5),
        "gato": (2.8, 5.1),
        "regra_unid": "proteina_serica",
        "apelidos": ["globulina", "globulinas", "glob", "globulin"],
        "literatura": "hyperglobulinemia OR hypergammaglobulinemia OR serum globulin",
    },
    "Relação Albumina/Globulina": {
        "grupo": "Bioquímica",
        "unidade": "",
        "cao": (0.6, 1.4),
        "gato": (0.5, 1.2),
        "regra_unid": "adimensional",
        "apelidos": [
            "relacao albumina/globulina", "relacao a/g", "relacao albumina globulina",
            "a/g", "razao a/g", "indice a/g",
        ],
        "literatura": "albumin globulin ratio OR A:G ratio",
    },
    "Fósforo": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (2.5, 6.8),
        "gato": (3.0, 7.0),
        "regra_unid": "fosforo",
        "apelidos": ["fosforo", "fosforo inorganico", "phos", "phosphorus"],
        "literatura": "hyperphosphatemia hypophosphatemia phosphorus kidney disease",
    },
    "Cálcio": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (9.0, 11.8),
        "gato": (8.5, 11.5),
        "regra_unid": "calcio_total",
        "apelidos": ["calcio", "calcio total", "calcio serico", "ca total"],
        "literatura": "hypercalcemia hypocalcemia calcium",
    },
    "Cálcio Iônico": {
        "grupo": "Bioquímica",
        "unidade": "mmol/L",
        "cao": (1.20, 1.45),
        "gato": (1.15, 1.35),
        "regra_unid": "calcio_ionico",
        "apelidos": ["calcio ionico", "calcio ionizado", "ica", "ca++", "ionized calcium"],
        "literatura": "ionized calcium hypercalcemia hypocalcemia",
    },
    "Colesterol": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (110.0, 320.0),
        "gato": (65.0, 225.0),
        "regra_unid": "colesterol",
        "apelidos": ["colesterol", "colesterol total", "chol"],
        "literatura": "hypercholesterolemia hypocholesterolemia cholesterol",
    },
    "Triglicerídeos": {
        "grupo": "Bioquímica",
        "unidade": "mg/dL",
        "cao": (20.0, 150.0),
        "gato": (25.0, 160.0),
        "regra_unid": "triglicerideos",
        "apelidos": ["triglicerideos", "triglicerides", "trig", "triglycerides"],
        "literatura": "hypertriglyceridemia triglycerides hyperlipidemia",
    },
    "Sódio": {
        "grupo": "Bioquímica",
        "unidade": "mEq/L",
        "cao": (141.0, 152.0),
        "gato": (147.0, 156.0),
        "regra_unid": "eletrolito_monovalente",
        "apelidos": ["sodio", "na", "na+", "sodium"],
        "literatura": "hypernatremia hyponatremia sodium",
    },
    "Potássio": {
        "grupo": "Bioquímica",
        "unidade": "mEq/L",
        "cao": (3.6, 5.6),
        "gato": (3.6, 5.5),
        "regra_unid": "eletrolito_monovalente",
        "apelidos": ["potassio", "k", "k+", "potassium"],
        "literatura": "hyperkalemia hypokalemia potassium",
    },
    "Cloreto": {
        "grupo": "Bioquímica",
        "unidade": "mEq/L",
        "cao": (105.0, 118.0),
        "gato": (115.0, 126.0),
        "regra_unid": "eletrolito_monovalente",
        "apelidos": ["cloreto", "cloro", "cl", "cl-", "chloride"],
        "literatura": "hyperchloremia hypochloremia chloride",
    },

    # ==================== URINÁLISE ====================
    "pH Urinário": {
        "grupo": "Urina",
        "unidade": "",
        "cao": (5.5, 7.5),
        "gato": (5.5, 7.5),
        "regra_unid": "adimensional",
        "apelidos": ["ph", "ph urinario", "ph urina", "ph da urina"],
        "literatura": "urine pH",
    },
    "Densidade Urinária": {
        "grupo": "Urina",
        "unidade": "",
        "cao": (1.015, 1.045),
        "gato": (1.035, 1.060),
        "regra_unid": "densidade_urinaria",
        "apelidos": ["densidade", "densidade urinaria", "du", "usg", "urine specific gravity"],
        "literatura": "urine specific gravity renal concentrating ability",
    },
    "Volume Urinário": {
        "grupo": "Urina",
        "unidade": "mL",
        "regra_unid": "volume_ml",
        "apelidos": [
            "volume", "volume ml", "volume urinario", "volume urinario ml",
            "volume urinario (ml)",
        ],
        "literatura": "urine volume polyuria oliguria",
    },
    "Proteína Urinária": {
        "grupo": "Urina",
        "unidade": "mg/dL",
        "cao": (0.0, 30.0),
        "gato": (0.0, 30.0),
        "regra_unid": "proteina_urinaria",
        "apelidos": [
            "proteina urinaria", "proteinas urinarias", "proteina na urina",
            "proteina (urina)", "proteina urinaria mg dl", "proteinas urinarias mg dl",
            "proteina urinaria g dl", "proteinas urinarias g dl",
        ],
        "literatura": "proteinuria urine protein dogs cats",
    },
    "Creatinina Urinária": {
        "grupo": "Urina",
        "unidade": "mg/dL",
        "regra_unid": "creatinina_urinaria",
        "apelidos": [
            "creatinina urinaria", "creatinina na urina", "creatinina (urina)",
            "creatinina urina", "creatinina urinaria mg dl", "creatinina urinaria g dl",
            "creatinina urinaria mmol l",
        ],
        "literatura": "urine creatinine protein creatinine ratio",
    },
    "Relação Proteína/Creatinina Urinária": {
        "grupo": "Urina",
        "unidade": "",
        "cao": (0.0, 0.2),
        "gato": (0.0, 0.2),
        "regra_unid": "upc",
        "apelidos": [
            "relacao proteina/creatinina", "relacao proteina creatinina",
            "relacao proteina/creatinina urinaria", "relacao p/c urinaria",
            "upc", "rpc", "pu/cu", "indice proteina/creatinina",
        ],
        "literatura": "urine protein creatinine ratio proteinuria UPC",
    },
    "Hemácias na Urina": {
        "grupo": "Urina",
        "unidade": "/campo",
        "cao": (0.0, 5.0),
        "gato": (0.0, 5.0),
        "regra_unid": "campo_urina",
        "apelidos": [
            "hemacias na urina", "hemacias urinarias", "hemacias (urina)",
            "hemacias na urina (por ml)", "hemacias por ml", "eritrocitos na urina",
        ],
        "literatura": "hematuria urine sediment erythrocytes",
    },
    "Leucócitos na Urina": {
        "grupo": "Urina",
        "unidade": "/campo",
        "cao": (0.0, 5.0),
        "gato": (0.0, 5.0),
        "regra_unid": "campo_urina",
        "apelidos": [
            "leucocitos na urina", "leucocitos urinarios", "leucocitos (urina)",
            "piocitos", "piocitos na urina",
        ],
        "literatura": "pyuria urine sediment leukocytes urinary tract infection",
    },
    "Cilindros Hialinos": {
        "grupo": "Urina",
        "unidade": "/campo",
        "regra_unid": "campo_urina",
        "apelidos": [
            "cilindros hialinos", "cilindros hialinos (por campo)",
            "cilindros hialinos por cpa",
        ],
        "literatura": "hyaline casts cylindruria urinalysis",
    },
    "Células Caudadas": {
        "grupo": "Urina",
        "unidade": "/campo",
        "regra_unid": "campo_urina",
        "apelidos": [
            "celulas caudadas", "celulas caudadas (por campo)", "celulas caudadas por cga",
        ],
        "literatura": "urine sediment epithelial cells urinalysis",
    },
    "Células de Transição": {
        "grupo": "Urina",
        "unidade": "/campo",
        "regra_unid": "campo_urina",
        "apelidos": [
            "celulas de transicao", "celulas de transicao (por campo)",
            "celulas transicionais", "celulas transicionais por cga",
        ],
        "literatura": "transitional epithelial cells urinalysis",
    },
}

# ==============================================================================
# DERIVADOS AUTOMÁTICOS (RETROCOMPATIBILIDADE TOTAL COM O RESTANTE DO APP)
# ==============================================================================
_APELIDOS = {nome: cfg.get("apelidos", []) for nome, cfg in CATALOGO_CLINICO_PADRAO.items()}

REFERENCIAS_PADRAO = {
    nome: {
        "cao": cfg["cao"],
        "gato": cfg["gato"],
        "unidade": cfg["unidade"],
        **({"milhar": True} if cfg.get("milhar") else {}),
    }
    for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if "cao" in cfg and "gato" in cfg
}

_PARAMS_ACOMPANHAMENTO = tuple(
    nome for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if cfg["grupo"] == "Acompanhamento"
)

_UNIDADE_PADRAO = {
    nome: cfg["unidade"] for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
}

_GRUPO_HEMOGRAMA = {
    nome for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if cfg["grupo"] == "Hemograma"
}

_GRUPO_BIOQUIMICA = {
    nome for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if cfg["grupo"] == "Bioquímica"
}

_ORDEM_GRUPOS = ["Acompanhamento", "Hemograma", "Bioquímica", "Urina", "Citologia", "Outros"]

_CONTAGENS_ABSOLUTAS = {
    nome for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if cfg.get("regra_unid") == "contagem_diferencial"
}

_TERMOS_LITERATURA_VET = {
    nome: cfg["literatura"] for nome, cfg in CATALOGO_CLINICO_PADRAO.items()
    if cfg.get("literatura")
}

_RE_PARAM_IGNORADO = re.compile(r"^(idade( |$)|numero (de )?afericoes)")

_ALIAS_MAP = {}
for _nome, _lista in _APELIDOS.items():
    _ALIAS_MAP[_chave_param(_nome)] = _nome
    for _ap in _lista:
        _ALIAS_MAP[_chave_param(_ap)] = _nome

_CATALOGO_ALIAS_ATIVO = {}
_CATALOGO_UNIDADES_ATIVO = {}
_CATALOGO_GRUPOS_ATIVO = {}


def configurar_catalogo_parametros(catalogo):
    """Ativa aliases, unidade padrão e grupo definidos pelo utilizador para o paciente."""
    global _CATALOGO_ALIAS_ATIVO, _CATALOGO_UNIDADES_ATIVO, _CATALOGO_GRUPOS_ATIVO
    aliases, unidades, grupos = {}, {}, {}
    for item in catalogo or []:
        if not isinstance(item, dict):
            continue
        nome = str(item.get("nome_padrao") or "").strip()
        if not nome:
            continue
        chave_nome = _chave_param(nome)
        aliases[chave_nome] = nome
        unidades[chave_nome] = str(item.get("unidade_padrao") or "").strip()
        grupos[chave_nome] = str(item.get("grupo") or "Outros").strip() or "Outros"
        for apelido in item.get("aliases") or []:
            chave_alias = _chave_param(apelido)
            if chave_alias:
                aliases.setdefault(chave_alias, nome)
    _CATALOGO_ALIAS_ATIVO = aliases
    _CATALOGO_UNIDADES_ATIVO = unidades
    _CATALOGO_GRUPOS_ATIVO = grupos


# Qualificadores que NUNCA podem ser descartados ao limpar parênteses
# (evita misturar Creatinina sérica com Creatinina Urinária, Cálcio com Cálcio Iônico, etc.)
_RE_QUALIFICADOR_PROIBIDO = re.compile(
    r"\(\s*(%|abs|relat|urin|ionic|ioniz|plasm|diret|indiret|livre|total)",
    re.I,
)


def normalizar_nome_parametro(nome, unidade=""):
    """Padroniza nomes preservando a distinção entre soro/urina, total/iônico e %/absoluto."""
    original = str(nome).strip()
    chave_full = _chave_param(original)

    # 1) Se o nome vier sem "(%)" mas a unidade for "%", redireciona diferenciais para a versão "(%)"
    u_limpa = re.sub(r"\s+", "", str(unidade or "")).lower()
    if u_limpa == "%" and "(%)" not in original and not re.search(r"abs", chave_full):
        sem_parenteses = re.sub(r"\(.*?\)", "", original).strip()
        cand_pct = _chave_param(f"{sem_parenteses} (%)")
        if cand_pct in _ALIAS_MAP:
            return _ALIAS_MAP[cand_pct]

    # 2) Se tiver qualificador crítico nos parênteses, não testa a versão sem parênteses
    if _RE_QUALIFICADOR_PROIBIDO.search(original):
        candidatos = [chave_full]
    else:
        sem_par = _chave_param(re.sub(r"\(.*?\)", "", original))
        dentro_par = [_chave_param(m) for m in re.findall(r"\((.*?)\)", original)]
        candidatos = [chave_full, sem_par] + dentro_par

    for c in candidatos:
        if c in _CATALOGO_ALIAS_ATIVO:
            return _CATALOGO_ALIAS_ATIVO[c]
        if c in _ALIAS_MAP:
            return _ALIAS_MAP[c]

    if "_" in original and " " not in original:
        return original.replace("_", " ").strip().capitalize()
    return original


def grupo_parametro(nome):
    nome_pad = normalizar_nome_parametro(nome)
    # Remove sufixo "[unidade]" caso algum parâmetro desconhecido tenha sido separado
    nome_sem_colchete = re.sub(r"\s+\[[^]]+\]$", "", str(nome_pad)).strip()
    grupo_personalizado = _CATALOGO_GRUPOS_ATIVO.get(_chave_param(nome_sem_colchete))
    if grupo_personalizado:
        return grupo_personalizado
    cfg = CATALOGO_CLINICO_PADRAO.get(nome_sem_colchete)
    if cfg:
        return cfg["grupo"]
    if "citolog" in _chave_param(nome_sem_colchete):
        return "Citologia"
    if re.search(r"urin|por campo|na urina", _chave_param(nome_sem_colchete)):
        return "Urina"
    return "Outros"


def motivo_parametro_ignorado(nome_pad, tipo=""):
    """Texto do motivo se o parâmetro NÃO é uma medida clínica (dose, idade...) e não deve ir aos gráficos."""
    if _RE_PARAM_IGNORADO.search(_chave_param(nome_pad)):
        return "não é medida clínica (idade / nº de aferições)"
    if re.search(r"receita|atestado|fatura", str(tipo), re.I) and nome_pad not in _PARAMS_ACOMPANHAMENTO:
        return "valor de receita (dose, quantidade etc.): só peso e sinais vitais entram"
    return ""


# ==============================================================================
# MOTOR ÚNICO DE CANONICALIZAÇÃO E CONVERSÃO DE UNIDADES
# ==============================================================================
def _normalizar_token_unidade(unidade):
    """Normaliza grafias equivalentes de unidades para facilitar a conversão."""
    u = str(unidade or "").strip()
    if not u or u in ("-", "—", "n/a", "N/A", "none", "None"):
        return ""
    u = (
        u.replace("μ", "µ")
        .replace("uL", "µL")
        .replace("ul", "µL")
        .replace("umol", "µmol")
        .replace("ug", "µg")
        .replace("ukat", "µkat")
        .replace("×", "x")
        .replace("*", "x")
        .replace("³", "^3")
        .replace("⁶", "^6")
        .replace("⁹", "^9")
        .replace("¹²", "^12")
        .replace("mm3", "mm^3")
    )
    u = re.sub(r"\s+", "", u).lower()
    # Equivalências universais de grafia
    mapa_canon = {
        "mg/dl": "mg/dL", "mgdl": "mg/dL",
        "g/dl": "g/dL", "gdl": "g/dL",
        "g/l": "g/L", "gl": "g/L",
        "mg/l": "mg/L", "mgl": "mg/L",
        "µg/dl": "µg/dL", "mcg/dl": "µg/dL",
        "µg/l": "µg/L", "mcg/l": "µg/L", "ng/ml": "µg/L",
        "µmol/l": "µmol/L", "mcmol/l": "µmol/L",
        "mmol/l": "mmol/L",
        "meq/l": "mEq/L",
        "u/l": "U/L", "ui/l": "U/L", "iu/l": "U/L",
        "µkat/l": "µkat/L", "nkat/l": "nkat/L",
        "mmhg": "mmHg", "cmhg": "cmHg", "kpa": "kPa",
        "kg": "kg", "g": "g", "gr": "g", "gramas": "g", "lb": "lb", "lbs": "lb",
        "ml": "mL", "l": "L", "dl": "dL",
        "fl": "fL", "pg": "pg", "%": "%",
        "l/l": "L/L", "v/v": "L/L",
        "c": "°C", "°c": "°C", "ºc": "°C",
        "f": "°F", "°f": "°F", "ºf": "°F",
        "bpm": "bpm", "bat/min": "bpm", "b/min": "bpm",
        "mpm": "mpm", "mrpm": "mpm", "irpm": "mpm", "rpm": "mpm", "mov/min": "mpm",
        "/µl": "/µL", "µl": "/µL", "cel/µl": "/µL", "células/µl": "/µL", "celulas/µl": "/µL",
        "/mm^3": "/µL", "mm^3": "/µL", "cel/mm^3": "/µL", "células/mm^3": "/µL", "celulas/mm^3": "/µL",
        "x10^3/µl": "x10³/µL", "10^3/µl": "x10³/µL", "x10^3/mm^3": "x10³/µL", "10^3/mm^3": "x10³/µL",
        "mil/µl": "x10³/µL", "mil/mm^3": "x10³/µL", "k/µl": "x10³/µL",
        "x10^9/l": "x10³/µL", "10^9/l": "x10³/µL", "g/l_cel": "x10³/µL",
        "x10^6/µl": "milhões/µL", "10^6/µl": "milhões/µL",
        "x10^6/mm^3": "milhões/µL", "10^6/mm^3": "milhões/µL",
        "milhoes/µl": "milhões/µL", "milhões/µl": "milhões/µL",
        "milhoes/mm^3": "milhões/µL", "milhões/mm^3": "milhões/µL",
        "m/µl": "milhões/µL", "x10^12/l": "milhões/µL", "10^12/l": "milhões/µL", "t/l": "milhões/µL",
        "g/g": "adimensional", "mg/mg": "adimensional",
        "mg/g": "mg/g", "mg/mmol": "mg/mmol", "g/mol": "mg/mmol", "g/mmol": "g/mmol",
        "g/ml": "g/mL", "g/cm^3": "g/mL",
        "/campo": "/campo", "porcampo": "/campo", "/cga": "/campo", "/cpa": "/campo", "cga": "/campo", "cpa": "/campo",
    }
    return mapa_canon.get(u, str(unidade).strip())


def _inferir_unidade_de_chave(nome_original):
    """Recupera unidade embutida em nomes antigos (ex.: creatinina_urinaria_mg_dl, peso_kg)."""
    chave = _chave_param(nome_original)
    if re.search(r"\bmg\s*/?\s*dl\b", chave):
        return "mg/dL"
    if re.search(r"\bg\s*/?\s*dl\b", chave):
        return "g/dL"
    if re.search(r"\bmmol\s*/?\s*l\b", chave):
        return "mmol/L"
    if re.search(r"\bumol\s*/?\s*l\b", chave):
        return "µmol/L"
    if re.search(r"\bmmhg\b", chave):
        return "mmHg"
    if re.search(r"\bcmhg\b", chave):
        return "cmHg"
    if re.search(r"\bpeso kg\b", chave) or chave.endswith(" kg"):
        return "kg"
    if re.search(r"\bvolume ml\b", chave) or chave.endswith(" ml"):
        return "mL"
    return ""


# Tabela declarativa de fatores multiplicativos (valor_padrao = valor_origem * fator)
# Cada entrada mapeia regra_unid -> {unidade_origem_canonica: fator}
_FATORES_CONVERSAO = {
    "peso": {"kg": 1.0, "g": 0.001, "lb": 0.45359237},
    "pressao": {"mmHg": 1.0, "cmHg": 10.0, "kPa": 7.5006168},
    "fc": {"bpm": 1.0},
    "fr": {"mpm": 1.0},
    "fl": {"fL": 1.0},
    "pg": {"pg": 1.0},
    "percentual": {"%": 1.0},
    "adimensional": {"": 1.0, "adimensional": 1.0},
    "volume_ml": {"mL": 1.0, "L": 1000.0, "dL": 100.0},
    "campo_urina": {"/campo": 1.0},
    "hemacias": {"milhões/µL": 1.0, "x10³/µL": 0.001, "/µL": 1e-6},
    "hemoglobina": {"g/dL": 1.0, "g/L": 0.1, "mmol/L": 1.6114},
    "hematocrito": {"%": 1.0, "L/L": 100.0},
    "chcm": {"g/dL": 1.0, "%": 1.0, "g/L": 0.1},
    "contagem_celulas": {"/µL": 1.0, "x10³/µL": 1000.0, "milhões/µL": 1e6},
    "contagem_diferencial": {"/µL": 1.0, "x10³/µL": 1000.0, "milhões/µL": 1e6},
    "proteina_serica": {"g/dL": 1.0, "g/L": 0.1, "mg/dL": 0.001, "mg/L": 0.0001},
    "proteina_urinaria": {"mg/dL": 1.0, "g/dL": 1000.0, "g/L": 100.0, "mg/L": 0.1},
    "creatinina": {"mg/dL": 1.0, "µmol/L": 1.0 / 88.4, "mmol/L": 11.312, "mg/L": 0.1, "g/L": 100.0, "g/dL": 1000.0},
    "creatinina_urinaria": {"mg/dL": 1.0, "g/dL": 1000.0, "g/L": 100.0, "mg/L": 0.1, "mmol/L": 11.312, "µmol/L": 1.0 / 88.4},
    "ureia": {"mg/dL": 1.0, "mmol/L": 6.006, "g/L": 100.0, "mg/L": 0.1},
    "sdma": {"µg/dL": 1.0, "µmol/L": 20.225, "µg/L": 0.1, "mg/dL": 1000.0, "mg/L": 100.0},
    "enzima": {"U/L": 1.0, "µkat/L": 60.0, "nkat/L": 0.06},
    "bilirrubina": {"mg/dL": 1.0, "µmol/L": 1.0 / 17.104, "mg/L": 0.1},
    "glicose": {"mg/dL": 1.0, "mmol/L": 18.0182, "g/L": 100.0, "g/dL": 1000.0},
    "fosforo": {"mg/dL": 1.0, "mmol/L": 3.097},
    "calcio_total": {"mg/dL": 1.0, "mmol/L": 4.008, "mEq/L": 2.004},
    "calcio_ionico": {"mmol/L": 1.0, "mg/dL": 1.0 / 4.008, "mEq/L": 0.5},
    "colesterol": {"mg/dL": 1.0, "mmol/L": 38.67, "g/L": 100.0},
    "triglicerideos": {"mg/dL": 1.0, "mmol/L": 88.57, "g/L": 100.0},
    "eletrolito_monovalente": {"mEq/L": 1.0, "mmol/L": 1.0},
    "densidade_urinaria": {"": 1.0, "adimensional": 1.0, "g/mL": 1.0},
    "upc": {"": 1.0, "adimensional": 1.0, "mg/g": 0.001, "mg/mmol": 1.0 / 113.12, "g/mmol": 8.84},
}


def _arredondar_clinico(v, regra):
    if v is None:
        return None
    casas = 3 if regra in ("densidade_urinaria", "peso", "upc", "calcio_ionico") else 2
    if regra in ("contagem_celulas", "contagem_diferencial", "pressao", "fc", "fr"):
        return round(v, 1) if abs(v - round(v)) > 1e-4 else float(round(v))
    return round(float(v), casas)


def converter_para_unidade_padrao(nome_original, nome_pad, valor, unidade="", ref_min=None, ref_max=None):
    """Converte valor, ref_min e ref_max para a unidade canônica única do parâmetro.

    Devolve (valor_conv, unidade_padrao, ref_min_conv, ref_max_conv, convertido_bool).
    """
    if valor is None:
        return None, str(unidade or "").strip(), ref_min, ref_max, False

    cfg = CATALOGO_CLINICO_PADRAO.get(nome_pad)
    u_orig = _normalizar_token_unidade(unidade) or _inferir_unidade_de_chave(nome_original)

    if not cfg:
        # Parâmetro personalizado ou fora do catálogo: apenas canonicaliza a grafia da unidade
        u_cat = _CATALOGO_UNIDADES_ATIVO.get(_chave_param(nome_pad), "")
        u_final = u_orig or _normalizar_token_unidade(u_cat) or u_cat
        return float(valor), u_final, ref_min, ref_max, (u_final != str(unidade or "").strip())

    unid_alvo = cfg["unidade"]
    regra = cfg.get("regra_unid", "")
    v = float(valor)
    rmin = None if ref_min is None or pd.isna(ref_min) else float(ref_min)
    rmax = None if ref_max is None or pd.isna(ref_max) else float(ref_max)
    convertido = False

    # --- Caso especial 1: BUN -> Ureia (mg/dL) ---
    eh_bun = bool(re.search(r"\b(bun|nitrogenio ureico|blood urea nitrogen)\b", _chave_param(nome_original)))
    if nome_pad == "Ureia" and eh_bun:
        fator_bun = 6.006 if u_orig == "mmol/L" else 2.1428
        v = v * fator_bun
        rmin = rmin * fator_bun if rmin is not None else None
        rmax = rmax * fator_bun if rmax is not None else None
        return _arredondar_clinico(v, regra), unid_alvo, _arredondar_clinico(rmin, regra), _arredondar_clinico(rmax, regra), True

    # --- Caso especial 2: Temperatura (°F -> °C) ---
    if regra == "temperatura":
        eh_f = (u_orig == "°F") or (not u_orig and 95.0 <= v <= 112.0)
        if eh_f:
            f2c = lambda x: (x - 32.0) * 5.0 / 9.0
            v = f2c(v)
            rmin = f2c(rmin) if rmin is not None else None
            rmax = f2c(rmax) if rmax is not None else None
            convertido = True
        return _arredondar_clinico(v, regra), unid_alvo, _arredondar_clinico(rmin, regra), _arredondar_clinico(rmax, regra), convertido

    # --- Caso especial 3: Densidade Urinária sem ponto (1035 -> 1.035) ---
    if regra == "densidade_urinaria":
        if 1000.0 <= v <= 1090.0:
            v = v / 1000.0
            convertido = True
        if rmin is not None and 1000.0 <= rmin <= 1090.0:
            rmin = rmin / 1000.0
        if rmax is not None and 1000.0 <= rmax <= 1090.0:
            rmax = rmax / 1000.0
        return _arredondar_clinico(v, regra), unid_alvo, _arredondar_clinico(rmin, regra), _arredondar_clinico(rmax, regra), convertido

    # --- Conversão multiplicativa explícita por unidade conhecida ---
    tabela_fatores = _FATORES_CONVERSAO.get(regra, {})
    fator = tabela_fatores.get(u_orig) if u_orig in tabela_fatores else None

    if fator is not None:
        if fator != 1.0:
            v = v * fator
            # Só converte referência se ela parecer estar na mesma escala de origem
            rmin = rmin * fator if rmin is not None else None
            rmax = rmax * fator if rmax is not None else None
            convertido = True
    else:
        # --- Heurísticas seguras quando a unidade veio vazia ou ambígua ---
        fator_h = 1.0
        if regra == "pressao" and not u_orig and 5.0 <= v <= 30.0:
            # Ex.: anotação "14" ou "14.5" em cmHg -> 140 / 145 mmHg
            fator_h = 10.0
        elif regra == "hematocrito" and not u_orig and 0.0 < v <= 1.0:
            # Ex.: 0.42 L/L -> 42 %
            fator_h = 100.0
        elif regra == "hemacias" and v > 100000.0:
            # Ex.: 6500000 /µL -> 6.5 milhões/µL
            fator_h = 1e-6
        elif regra == "hemacias" and v > 100.0:
            # Ex.: 6500 mil/µL -> 6.5 milhões/µL
            fator_h = 0.001
        elif regra == "contagem_celulas" and 0.0 < v < 1000.0:
            # Ex.: Leucócitos 12.4 ou Plaquetas 310 (x10³/µL) -> /µL
            fator_h = 1000.0
        elif regra == "contagem_diferencial" and 0.0 < v < 100.0:
            # Ponto de milhar lido como decimal: 2.496 -> 2496 /µL
            milesimos = round(v * 1000)
            if abs(v * 1000 - milesimos) < 1e-6 and milesimos % 10 != 0:
                fator_h = 1000.0
        elif regra == "creatinina" and not u_orig and v > 25.0:
            # Creatinina sérica > 25 sem unidade é praticamente certo µmol/L
            fator_h = 1.0 / 88.4
        elif regra == "calcio_ionico" and not u_orig and 3.0 <= v <= 8.0:
            # Cálcio iônico entre 3 e 8 sem unidade está em mg/dL -> mmol/L
            fator_h = 1.0 / 4.008
        elif regra == "proteina_serica" and not u_orig and v > 20.0:
            # Proteínas totais / Albumina / Globulina > 20 sem unidade está em g/L -> g/dL
            fator_h = 0.1
        elif regra == "hemoglobina" and not u_orig and v > 30.0:
            # Hemoglobina > 30 sem unidade está em g/L -> g/dL
            fator_h = 0.1

        if fator_h != 1.0:
            v = v * fator_h
            # Na heurística de milhar, só escala a referência se também estiver na escala reduzida
            if rmin is not None:
                rmin = rmin * fator_h if not (fator_h == 1000.0 and abs(rmin) >= 1000.0) else rmin
            if rmax is not None:
                rmax = rmax * fator_h if not (fator_h == 1000.0 and abs(rmax) >= 1000.0) else rmax
            convertido = True

    return (
        _arredondar_clinico(v, regra),
        unid_alvo,
        _arredondar_clinico(rmin, regra),
        _arredondar_clinico(rmax, regra),
        convertido,
    )


def _inferir_unidade_parametro(nome_original, unidade, nome_pad):
    """Mantida por retrocompatibilidade: devolve a unidade canônica do parâmetro."""
    cfg = CATALOGO_CLINICO_PADRAO.get(nome_pad)
    if cfg:
        return cfg["unidade"]
    u = _normalizar_token_unidade(unidade) or _inferir_unidade_de_chave(nome_original)
    if u:
        return u
    return _CATALOGO_UNIDADES_ATIVO.get(_chave_param(nome_pad), "")


def _ajustar_escala(nome, valor, unid):
    """Mantida por retrocompatibilidade: delega ao motor unificado."""
    v, u, _, _, conv = converter_para_unidade_padrao(nome, nome, valor, unid)
    fator = (v / valor) if (conv and valor) else 1.0
    return v, u, fator


# ==============================================================================
# NORMALIZAÇÃO E DETECÇÃO DE DUPLICIDADES (JÁ COM CONVERSÃO DE UNIDADE)
# ==============================================================================
_RE_PONTO_DECIMAL = re.compile(r"densidade|relacao|creatinina|albumina|globulina|calcio|\bph\b|\bu?pc\b|\brpc\b|sdma")


def extrair_valor_param(bruto, nome=""):
    """Aceita {'valor':..,'unidade':..,'ref_min':..,'ref_max':..} ou um número simples."""
    dec = bool(nome) and bool(_RE_PONTO_DECIMAL.search(_chave_param(nome)))
    if isinstance(bruto, dict):
        return (
            para_numero(bruto.get("valor"), dec),
            str(bruto.get("unidade") or "").strip(),
            para_numero(bruto.get("ref_min"), dec),
            para_numero(bruto.get("ref_max"), dec),
        )
    return para_numero(bruto, dec), "", None, None


def detectar_duplicidades_parametros(params):
    """Identifica nomes diferentes que representam o mesmo parâmetro no mesmo documento."""
    vistos, duplicados = {}, []
    for nome, bruto in _iterar_parametros(params):
        valor, unid, _, _ = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome, unid)
        if motivo_parametro_ignorado(nome_pad):
            continue
        chave = _chave_param(nome_pad)
        if chave in vistos:
            duplicados.append({
                "Nome encontrado": str(nome),
                "Já encontrado como": vistos[chave],
                "Parâmetro padronizado": nome_pad,
            })
        else:
            vistos[chave] = str(nome)
    return duplicados

def calcular_pam_hemodinamica(pas, pad):
    """Calcula a PAM fisiológica em mmHg: (PAS + 2 * PAD) / 3."""
    s = para_numero(pas)
    d = para_numero(pad)
    if s is None or d is None or s <= 0 or d <= 0:
        return None
    return round((float(s) + 2.0 * float(d)) / 3.0, 1)


def calcular_media_afericoes(valores, descartar_primeira=False):
    """Calcula a média aritmética de múltiplas aferições de pressão.
    Se descartar_primeira=True e houver 3+ aferições, ignora a 1ª leitura (protocolo ACVIM).
    """
    nums = [float(v) for v in valores if para_numero(v) is not None]
    if not nums:
        return None
    if descartar_primeira and len(nums) >= 3:
        nums = nums[1:]
    return round(sum(nums) / len(nums), 1)


def aplicar_calculos_pressao_parametros(params_norm):
    """Recalcula em Python a Pressão Arterial Média dentro de um dicionário já normalizado."""
    if not isinstance(params_norm, dict):
        return params_norm

    pas = params_norm.get("Pressão Arterial Sistólica")
    pad = params_norm.get("Pressão Arterial Diastólica")
    if isinstance(pas, dict) and isinstance(pad, dict):
        pam = calcular_pam_hemodinamica(pas.get("valor"), pad.get("valor"))
        if pam is not None:
            ref_atual = params_norm.get("Pressão Arterial Média") or {}
            params_norm["Pressão Arterial Média"] = {
                "valor": pam,
                "unidade": "mmHg",
                "ref_min": ref_atual.get("ref_min"),
                "ref_max": ref_atual.get("ref_max"),
            }
    return params_norm

def normalizar_parametros(params):
    """Padroniza nomes, números, unidades e referências para uma única unidade canônica."""
    saida, vistos = {}, set()
    for nome, bruto in _iterar_parametros(params):
        valor, unid, rmin, rmax = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome, unid)
        if motivo_parametro_ignorado(nome_pad):
            continue
        chave = _chave_param(nome_pad)
        if chave in vistos:
            continue
        vistos.add(chave)
        v_conv, u_pad, rmin_conv, rmax_conv, _ = converter_para_unidade_padrao(
            nome, nome_pad, valor, unid, rmin, rmax
        )
        saida[nome_pad] = {
            "valor": v_conv,
            "unidade": u_pad,
            "ref_min": rmin_conv,
            "ref_max": rmax_conv,
        }
    return saida



_GRUPOS_PARAMETROS_CATALOGO = ["Hemograma", "Bioquímica", "Urina", "Citologia", "Acompanhamento", "Outros"]


def registrar_parametro_personalizado(nome, aliases, unidade, grupo, nome_pet):
    """Insere ou atualiza a definição permanente no perfil do paciente."""
    nome_original = str(nome or "").strip()
    if not nome_original:
        raise ValueError("Informe o nome oficial do parâmetro.")
    nome_pad = normalizar_nome_parametro(nome_original)
    chave_nome = _chave_param(nome_pad)
    if chave_nome in _ALIAS_MAP:
        raise ValueError(f"'{nome_original}' já pertence ao catálogo padrão ({_ALIAS_MAP[chave_nome]}).")
    if grupo not in _GRUPOS_PARAMETROS_CATALOGO:
        raise ValueError("Selecione um grupo válido.")

    lista_aliases = []
    for alias in aliases or []:
        alias = str(alias).strip()
        chave_alias = _chave_param(alias)
        if alias and chave_alias and chave_alias != chave_nome:
            if chave_alias in _ALIAS_MAP and _ALIAS_MAP[chave_alias] != nome_pad:
                raise ValueError(f"A abreviação '{alias}' já é reconhecida como {_ALIAS_MAP[chave_alias]}.")
            if chave_alias in _CATALOGO_ALIAS_ATIVO and _CATALOGO_ALIAS_ATIVO[chave_alias] != nome_pad:
                raise ValueError(f"A abreviação '{alias}' já está associada a {_CATALOGO_ALIAS_ATIVO[chave_alias]}.")
            if all(_chave_param(x) != chave_alias for x in lista_aliases):
                lista_aliases.append(alias)

    catalogo = carregar_catalogo_parametros(nome_pet)
    # Não permite que um alias de outra definição seja reutilizado por engano.
    for item in catalogo:
        outro_nome = str(item.get("nome_padrao") or "").strip()
        if _chave_param(outro_nome) == chave_nome:
            continue  # atualização da definição já existente
        chaves_outro = {_chave_param(outro_nome)} | {_chave_param(x) for x in (item.get("aliases") or [])}
        conflito = next((x for x in [nome_pad] + lista_aliases if _chave_param(x) in chaves_outro), None)
        if conflito:
            raise ValueError(f"'{conflito}' já está vinculado ao parâmetro '{outro_nome}'.")

    registro = {
        "nome_padrao": nome_pad,
        "aliases": lista_aliases,
        "unidade_padrao": str(unidade or "").strip(),
        "grupo": grupo,
    }
    atualizado = False
    for i, item in enumerate(catalogo):
        if _chave_param(item.get("nome_padrao", "")) == chave_nome:
            catalogo[i] = registro
            atualizado = True
            break
    if not atualizado:
        catalogo.append(registro)
    ok, erro = salvar_catalogo_parametros(nome_pet, catalogo)
    if not ok:
        raise RuntimeError(
            "Não foi possível persistir o catálogo no Supabase. Confira se a coluna "
            "'parametros_personalizados' foi criada na tabela perfil. Detalhe: " + erro
        )
    configurar_catalogo_parametros(catalogo)
    return registro, catalogo


def remover_parametro_personalizado(nome, nome_pet):
    """Remove uma definição do catálogo, sem apagar medições já registradas."""
    chave = _chave_param(nome)
    catalogo = carregar_catalogo_parametros(nome_pet)
    novo = [x for x in catalogo if _chave_param(x.get("nome_padrao", "")) != chave]
    if len(novo) == len(catalogo):
        return False, "Parâmetro não encontrado no catálogo."
    ok, erro = salvar_catalogo_parametros(nome_pet, novo)
    if ok:
        configurar_catalogo_parametros(novo)
        return True, ""
    return False, erro

# ==========================================
# ITENS ESTRUTURADOS DA RECEITA (medicamentos, achados, retornos)
# ==========================================
def _s(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip()

_NUMEROS_EXTENSO = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4}

def parse_intervalo_horas(texto):
    """'a cada 12 horas' -> 12 | '12h em 12h' -> 12 | 'a cada 3 dias' -> 72 | '2x ao dia' -> 12 | 'semanal' -> 168."""
    t = _chave(_s(texto))
    if not t:
        return None
    fator = lambda u: 1 if u.startswith("h") else 24 if u.startswith("d") else 168
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*h?\s*(?:em|/)\s*\1\s*h", t)           # '12h em 12h', '8/8h'
    if m:
        return float(m.group(1).replace(",", "."))
    m = re.search(r"\b(\d+)\s*(?:em|/)\s*\1\s*(horas?|dias?|semanas?)\b", t)     # 'de 3 em 3 dias'
    if m:
        return float(m.group(1)) * fator(m.group(2))
    m = re.search(r"\b(sid|bid|tid|qid)\b", t)                                   # siglas veterinárias
    if m:
        return {"sid": 24.0, "bid": 12.0, "tid": 8.0, "qid": 6.0}[m.group(1)]
    m = re.search(r"\bq\s?(\d+)\s?h\b", t)                                        # 'q12h'
    if m:
        return float(m.group(1))
    m = re.search(r"\b(?:a cada|cada)\s+(\d+(?:[.,]\d+)?)\s*(horas?|hrs?|h|dias?|semanas?)\b", t)
    if m:
        return float(m.group(1).replace(",", ".")) * fator(m.group(2))
    m = re.search(r"\b(\d+|uma?|dois|duas|tres|quatro)\s*(?:x|vez(?:es)?)\s*(?:ao|por|/|na|no)?\s*(dia|semana|mes)", t)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _NUMEROS_EXTENSO[m.group(1)]
        return {"dia": 24, "semana": 168, "mes": 720}[m.group(2)] / max(n, 1)
    m = re.search(r"\bde\s+(\d+(?:[.,]\d+)?)\s*(horas?|hrs?|h)\b", t)           # 'de 8 horas' ('de 7 dias' é duração)
    if m:
        return float(m.group(1).replace(",", "."))
    if re.search(r"diari[oa]|todos os dias", t):
        return 24.0
    if re.search(r"semanal|toda semana", t):
        return 168.0
    if re.search(r"mensal", t):
        return 720.0
    return None

def parse_duracao_dias(texto):
    """'durante 10 dias' -> 10 | '2 semanas' -> 14 | 'contínuo' / 'até a reavaliação' -> None."""
    if isinstance(texto, (int, float)) and not isinstance(texto, bool):
        return float(texto) if texto > 0 else None
    t = _chave(_s(texto))
    if not t or re.search(r"continu|reavalia|novas recomendacoes|indefinid|ate o retorno", t):
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(dias?|semanas?|mes(?:es)?|anos?)", t)
    if not m:
        return None
    n, u = float(m.group(1).replace(",", ".")), m.group(2)
    return n * (1 if u.startswith("d") else 7 if u.startswith("s") else 30 if u.startswith("m") else 365)

def _itens_como_dict(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            return {}
    if isinstance(v, list):
        return {"medicamentos": v}
    return v if isinstance(v, dict) else {}

def normalizar_itens(bruto):
    """Padroniza o que a IA (ou o utilizador) devolveu em 'itens':
    {"medicamentos": [...], "achados": [...], "retornos": [...]}. Devolve {} se não houver nada."""
    d = _itens_como_dict(bruto)
    meds, achados, retornos = [], [], []
    for m in d.get("medicamentos") or []:
        if not isinstance(m, dict):
            continue
        nome = _s(m.get("nome") or m.get("medicamento"))
        if not nome:
            continue
        fases = []
        brutas = [f for f in (m.get("fases") or []) if isinstance(f, dict)]
        if not brutas and (m.get("frequencia") or m.get("duracao") or m.get("duracao_dias")):
            brutas = [{"frequencia": m.get("frequencia"), "intervalo_horas": m.get("intervalo_horas"),
                       "duracao_dias": m.get("duracao_dias"), "duracao": m.get("duracao")}]
        for f in brutas:
            freq = _s(f.get("frequencia"))
            inter = para_numero(f.get("intervalo_horas"))
            if not inter or inter <= 0:
                inter = parse_intervalo_horas(freq)
            dur = para_numero(f.get("duracao_dias"))
            if dur is None or dur <= 0:
                dur = parse_duracao_dias(f.get("duracao"))
            fases.append({"frequencia": freq, "intervalo_horas": inter, "duracao_dias": dur if dur and dur > 0 else None})
        ini = parse_data(m.get("inicio"))
        meds.append({"nome": nome, "dose": _s(m.get("dose")), "via": _s(m.get("via")), "uso": _s(m.get("uso")),
                     "inicio": ini.isoformat() if ini else "", "condicional": _s(m.get("condicional")),
                     "observacao": _s(m.get("observacao")), "fases": fases})
    for a in d.get("achados") or []:
        if not isinstance(a, dict):
            continue
        estrutura, desc = _s(a.get("estrutura")), _s(a.get("descricao"))
        if not (estrutura or desc):
            continue
        achados.append({"exame": _s(a.get("exame")), "estrutura": estrutura, "quantidade": para_numero(a.get("quantidade")),
                        "unidade": _s(a.get("unidade")), "comparador": _s(a.get("comparador")), "descricao": desc})
    for r in d.get("retornos") or []:
        if not isinstance(r, dict) or not _s(r.get("descricao")):
            continue
        pmin, pmax, pfix = para_numero(r.get("prazo_min_dias")), para_numero(r.get("prazo_max_dias")), para_numero(r.get("prazo_dias"))
        pmin, pmax = pmin if pmin is not None else pfix, pmax if pmax is not None else pfix
        pmin, pmax = (pmin if pmin is not None else pmax), (pmax if pmax is not None else pmin)
        dt = parse_data(r.get("data"))
        retornos.append({"descricao": _s(r.get("descricao")), "prazo_min_dias": pmin, "prazo_max_dias": pmax,
                         "data": dt.isoformat() if dt else ""})
    saida = {}
    if meds: saida["medicamentos"] = meds
    if achados: saida["achados"] = achados
    if retornos: saida["retornos"] = retornos
    if isinstance(d.get("comportamento"), dict) and d["comportamento"]:
        saida["comportamento"] = d["comportamento"]
    if isinstance(d.get("fotos"), list) and d["fotos"]:
        fotos_ok = [f for f in d["fotos"] if isinstance(f, dict) and f.get("path")]
        if fotos_ok:
            saida["fotos"] = fotos_ok
    if isinstance(d.get("exame_solicitado"), dict) and d["exame_solicitado"]:
        saida["exame_solicitado"] = d["exame_solicitado"]
    return saida

def _texto_esquema(m):
    partes = []
    for f in m.get("fases") or []:
        txt = f.get("frequencia") or "frequência não informada"
        txt += f" por {f['duracao_dias']:g} dias" if f.get("duracao_dias") else " até a reavaliação / uso contínuo"
        partes.append(txt)
    return " → ".join(partes) if partes else "—"

def _texto_prazo(r):
    a, b = r.get("prazo_min_dias"), r.get("prazo_max_dias")
    if a is not None and b is not None and a != b:
        return f"{a:g}–{b:g} dias"
    if a is not None or b is not None:
        return f"{(a if a is not None else b):g} dias"
    return formatar_data_br(r.get("data")) if r.get("data") else "—"

def tabelas_itens(itens):
    """Tabelas legíveis (Medicamentos, Achados, Retornos) para conferir/mostrar os itens estruturados."""
    it, saida = normalizar_itens(itens), {}
    if it.get("medicamentos"):
        saida["💊 Medicamentos"] = pd.DataFrame([{
            "Medicamento": m["nome"], "Dose": m["dose"] or "—", "Via": m["via"] or "—", "Esquema": _texto_esquema(m),
            "Observações": " · ".join(x for x in (m["condicional"], m["observacao"]) if x) or "—"} for m in it["medicamentos"]])
    if it.get("achados"):
        saida["🔬 Achados"] = pd.DataFrame([{
            "Exame": a["exame"] or "—", "Achado": a["estrutura"] or a["descricao"],
            "Quantidade": (f"{a['comparador']} {a['quantidade']:g} {a['unidade']}".strip() if a["quantidade"] is not None
                           else (a["descricao"] or "—"))} for a in it["achados"]])
    if it.get("retornos"):
        saida["🔔 Retornos e exames"] = pd.DataFrame([{"O quê": r["descricao"], "Prazo": _texto_prazo(r)} for r in it["retornos"]])
    return saida

def _data_reavaliacao(itens, data_doc):
    """Data prevista da reavaliação (maior prazo entre os retornos 'reavaliação/retorno'), ou None."""
    prazos = [r.get("prazo_max_dias") or r.get("prazo_min_dias") for r in itens.get("retornos", [])
              if re.search(r"reavalia|retorn", _chave(r.get("descricao", "")))]
    prazos = [p for p in prazos if p]
    return data_doc + datetime.timedelta(days=int(math.ceil(max(prazos)))) if prazos else None

def montar_tratamentos(df_hist):
    """Uma linha por medicamento prescrito, com os segmentos (fases) já datados."""
    colunas = ["registro_id", "data_doc", "medico", "medicamento", "dose", "via", "inicio", "fim", "aberto",
               "condicional", "observacao", "esquema", "segmentos"]
    if df_hist is None or df_hist.empty or "itens" not in df_hist.columns:
        return pd.DataFrame(columns=colunas)
    linhas = []
    for _, r in df_hist.iterrows():
        itens = normalizar_itens(r.get("itens"))
        data_doc = parse_data(r.get("data"))
        if not itens.get("medicamentos") or not data_doc:
            continue
        reav = _data_reavaliacao(itens, data_doc)
        for m in itens["medicamentos"]:
            inicio = parse_data(m.get("inicio")) or data_doc
            segmentos, t, aberto = [], inicio, False
            for f in m["fases"]:
                dur = f.get("duracao_dias")
                if dur:
                    fim_seg = t + datetime.timedelta(days=int(math.ceil(dur)))
                    segmentos.append({"fase": f, "ini": t, "fim": fim_seg, "definido": True})
                    t = fim_seg
                else:                                     # "até a reavaliação" / contínuo
                    fim_seg = reav if reav and reav > t else t + datetime.timedelta(days=14)
                    texto_uso = _chave(f"{m.get('uso', '')} {m.get('observacao', '')} {f.get('frequencia', '')}")
                    if "continu" in texto_uso and not (reav and reav > t):
                        fim_seg = max(fim_seg, _hoje_br() + datetime.timedelta(days=30))
                    segmentos.append({"fase": f, "ini": t, "fim": fim_seg, "definido": False})
                    aberto, t = True, fim_seg
                    break
            linhas.append({"registro_id": r.get("id"), "data_doc": data_doc, "medico": _s(r.get("medico")),
                           "medicamento": m["nome"], "dose": m["dose"], "via": m["via"], "inicio": inicio,
                           "fim": segmentos[-1]["fim"] if segmentos else None, "aberto": aberto,
                           "condicional": m["condicional"], "observacao": m["observacao"],
                           "esquema": _texto_esquema(m), "segmentos": segmentos})
    return pd.DataFrame(linhas, columns=colunas)

def _dias_com_dose(seg):
    """{data: nº de doses} de um segmento; None se a frequência não foi informada."""
    h = seg["fase"].get("intervalo_horas")
    if not h or h <= 0:
        return None
    dias, saida = (seg["fim"] - seg["ini"]).days, {}
    if h <= 24:
        for k in range(dias):
            saida[seg["ini"] + datetime.timedelta(days=k)] = max(1, round(24 / h))
    else:
        for k in range(0, dias, max(1, round(h / 24))):
            saida[seg["ini"] + datetime.timedelta(days=k)] = 1
    return saida

def calendario_doses(trat, max_dias=60):
    """Tabela dia x medicamento com o nº de doses do dia. Devolve (DataFrame, medicamentos sem frequência)."""
    por_med, sem_freq = {}, []
    for _, t in trat.iterrows():
        dias_med = por_med.setdefault(t["medicamento"], {})
        for seg in t["segmentos"]:
            d = _dias_com_dose(seg)
            if d is None:
                sem_freq.append(t["medicamento"])
                continue
            for dia, n in d.items():
                dias_med[dia] = dias_med.get(dia, 0) + n
    todos = sorted({d for v in por_med.values() for d in v})
    if not todos:
        return pd.DataFrame(), sorted(set(sem_freq))
    ini = todos[0]
    if todos[-1] >= _hoje_br():                      # tratamento longo: a janela acompanha o dia de hoje
        ini = max(ini, _hoje_br() - datetime.timedelta(days=7))
    fim = min(todos[-1], ini + datetime.timedelta(days=max_dias - 1))
    idx = [ini + datetime.timedelta(days=k) for k in range((fim - ini).days + 1)]
    df = pd.DataFrame({m: [f"{v[d]}×" if d in v else "" for d in idx] for m, v in por_med.items()}, index=idx)
    return df, sorted(set(sem_freq))

def doses_do_dia(trat, dia):
    """[(medicamento, nº de doses)] previstas para o dia."""
    saida = []
    for _, t in trat.iterrows():
        n = 0
        for seg in t["segmentos"]:
            if seg["ini"] <= dia < seg["fim"]:
                n += (_dias_com_dose(seg) or {}).get(dia, 0)
        if n:
            saida.append((t["medicamento"], n))
    return saida

def _assinatura_valores(parametros):
    """'Impressão digital' dos números de um registro: {(parâmetro, valor, unidade)}."""
    return {(_chave_param(n), round(v["valor"], 4), _chave(v.get("unidade", "")))
            for n, v in normalizar_parametros(parametros).items()}

def _dict_registro(r):
    return dict(paciente=_s(r.get("paciente")), data=r.get("data"), tipo=_s(r.get("tipo_documento")),
                medico=_s(r.get("medico")), parametros=r.get("parametros"), resumo=_s(r.get("resumo")))

def _similaridade_registros(a, b, limiar_resumo=0.85, limiar_valores=0.8):
    """Dois registros (dicts com paciente, data, tipo, medico, parametros, resumo) parecem o mesmo documento?
    Devolve (semelhança, motivo) ou None.
    - Mesmo paciente e mesma data são obrigatórios; clínicas/médicos informados e diferentes = não é cópia.
    - Com valores numéricos nos dois: compara parâmetro + valor + unidade. O TIPO só precisa coincidir quando
      há poucos valores (< 3), porque a IA pode nomear o mesmo exame de formas diferentes
      ('Hemograma' x 'Exame de sangue') e o aviso não podia depender disso.
    - Sem valores: mesmo tipo e resumo quase igual (dois resumos vazios não provam nada)."""
    if _chave(a["paciente"]) != _chave(b["paciente"]) or parse_data(a["data"]) != parse_data(b["data"]):
        return None
    ma, mb = _chave(a.get("medico", "")), _chave(b.get("medico", ""))
    if ma and mb and ma != mb:
        return None
    va, vb = _assinatura_valores(a["parametros"]), _assinatura_valores(b["parametros"])
    mesmo_tipo = _chave(a["tipo"]) == _chave(b["tipo"])
    if va and vb:
        if not mesmo_tipo and min(len(va), len(vb)) < 3:
            return None
        sim = len(va & vb) / len(va | vb)
        return (sim, "mesmos parâmetros, valores e unidades") if sim >= limiar_valores else None
    if not mesmo_tipo:
        return None
    ra, rb = _chave(a["resumo"])[:800], _chave(b["resumo"])[:800]
    sim = difflib.SequenceMatcher(None, ra, rb).ratio() if ra and rb else 0.0
    return (sim, "resumo quase igual") if sim >= limiar_resumo else None

def buscar_duplicados(df_hist, paciente, data, tipo, parametros, resumo,
                      limiar_resumo=0.85, limiar_valores=0.8, medico=""):
    """Registros JÁ salvos que parecem ser o mesmo documento que está para ser guardado.
    Só sinaliza: o utilizador ainda pode confirmar que são dois documentos/medições legítimos."""
    if df_hist is None or df_hist.empty or "paciente" not in df_hist.columns:
        return []
    novo = dict(paciente=paciente, data=data, tipo=tipo, medico=medico, parametros=parametros, resumo=resumo)
    achados = []
    for _, r in df_hist.iterrows():
        res = _similaridade_registros(novo, _dict_registro(r), limiar_resumo, limiar_valores)
        if res:
            sim, motivo = res
            achados.append({"ID": r.get("id"), "Data": formatar_data_br(r.get("data")), "Tipo": _s(r.get("tipo_documento")),
                            "Semelhança": f"{sim:.0%}", "Motivo": motivo})
    return achados

def _pontuacao_registro(r):
    """Qual cópia manter: a mais completa (itens, nº de valores) e, em empate, a salva por último."""
    return (1 if normalizar_itens(r.get("itens")) else 0, len(_assinatura_valores(r.get("parametros"))),
            _s(r.get("created_at")), _s(r.get("id")))

def grupos_duplicados(df_hist, paciente):
    """Grupos de registros JÁ salvos de um paciente que parecem o mesmo documento repetido.
    Cada grupo é uma lista; o primeiro item é a cópia a MANTER e os demais são as repetidas."""
    if df_hist is None or df_hist.empty or "paciente" not in df_hist.columns:
        return []
    chave_pac, por_dia = _chave(paciente), {}
    for _, r in df_hist.iterrows():
        if _chave(_s(r.get("paciente"))) != chave_pac or re.search(TIPO_FAIXA, _s(r.get("tipo_documento")), re.I):
            continue
        dia = parse_data(r.get("data"))
        if dia:
            por_dia.setdefault(dia, []).append(r)
    grupos = []
    for lista in por_dia.values():
        if len(lista) < 2:
            continue
        pai = list(range(len(lista)))
        def achar(i, pai=pai):
            while pai[i] != i:
                pai[i] = pai[pai[i]]
                i = pai[i]
            return i
        for i in range(len(lista)):
            for j in range(i + 1, len(lista)):
                if _similaridade_registros(_dict_registro(lista[i]), _dict_registro(lista[j])):
                    pai[achar(i)] = achar(j)
        comps = {}
        for i, r in enumerate(lista):
            comps.setdefault(achar(i), []).append(r)
        for membros in comps.values():
            if len(membros) > 1:
                grupos.append(sorted(membros, key=_pontuacao_registro, reverse=True))
    return grupos

def resumir_parametros(params):
    partes = []
    for nome, bruto in _como_dict(params).items():
        valor, unid, rmin, rmax = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        txt = f"{normalizar_nome_parametro(nome)}: {valor:g} {unid}".strip()
        a, b = _normalizar_faixa(rmin, rmax)
        if a is not None:
            txt += f" (ref {a:g}–{b:g})"
        partes.append(txt)
    return "; ".join(partes)

def tabela_conferencia(params, especie="cao"):
    """Tabela de conferência pré-salvamento, já mostrando o valor convertido na unidade padrão."""
    linhas = []
    for nome, bruto in _como_dict(params).items():
        valor, unid_orig, rmin, rmax = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome, unid_orig)
        v_conv, unid_pad, rmin_c, rmax_c, convertido = converter_para_unidade_padrao(
            nome, nome_pad, valor, unid_orig, rmin, rmax
        )
        a, b = _normalizar_faixa(rmin_c, rmax_c)
        situacao = classificar_valor(v_conv, a, b) if a is not None else "sem_ref"
        alertas = []
        if convertido:
            u_txt = f" {unid_orig}" if unid_orig else ""
            alertas.append(f"🔄 convertido de {valor:g}{u_txt}")
        if a is not None and (v_conv == b or (a > 0 and v_conv == a)):
            alertas.append("⚠️ igual ao limite da referência — confira")
        padrao = REFERENCIAS_PADRAO.get(nome_pad)
        if padrao:
            lo, hi = padrao[especie]
            if v_conv > hi * 10 or (lo > 0 and v_conv < lo / 10):
                alertas.append("⚠️ muito fora do esperado — confira com a foto")
        linhas.append({
            "Parâmetro": nome_pad,
            "Resultado": f"{v_conv:g}",
            "Unidade": unid_pad or "—",
            "Referência do laudo": f"{a:g} – {b:g}" if a is not None else "—",
            "Situação": ROTULO_STATUS[situacao],
            "Alerta": " · ".join(alertas),
        })
    return pd.DataFrame(linhas)

TIPO_FAIXA = "Faixa personalizada"      # registro especial: guarda a faixa de referência escolhida para um paciente
_COLUNAS_EXAMES = ["data", "parametro", "valor", "unidade", "ref_min", "ref_max", "origem_ref", "grupo", "registro_id", "documento"]

def _texto_documento(r, tipo):
    partes = [tipo or "Registro"]
    medico = _s(r.get("medico"))
    if medico and medico not in ("—", "-"):
        partes.append(medico)
    return " · ".join(partes) + (f" (#{_s(r.get('id'))})" if _s(r.get("id")) else "")

def _inferir_unidade_parametro(nome_original, unidade, nome_pad):
    """Recupera unidades explícitas embutidas em chaves antigas (ex.: creatinina_urinaria_mg_dl)."""
    u = re.sub(r"\s+", "", str(unidade or "")).lower()
    mapa = {
        "mg/dl": "mg/dL", "mgdl": "mg/dL", "g/dl": "g/dL", "gdl": "g/dL",
        "mmhg": "mmHg", "kg": "kg", "ml": "mL", "ui/l": "UI/L", "u/l": "U/L",
        "µl": "µL", "ul": "µL", "mm³": "mm³", "fl": "fL", "pg": "pg",
    }
    if u:
        return mapa.get(u, str(unidade).strip())
    chave = _chave_param(nome_original)
    if "mg dl" in chave:
        return "mg/dL"
    if "g dl" in chave:
        return "g/dL"
    if "peso kg" in chave or chave.endswith(" kg"):
        return "kg"
    if "volume ml" in chave:
        return "mL"
    if "mmhg" in chave:
        return "mmHg"
    if nome_pad in _UNIDADE_PADRAO:
        return _UNIDADE_PADRAO[nome_pad]
    padrao = REFERENCIAS_PADRAO.get(nome_pad)
    return padrao.get("unidade", "") if padrao else ""


def montar_df_exames(df_hist, especie="cao"):
    """Tabela longa (data x parâmetro) com nomes e unidades 100% padronizados para análise temporal."""
    vazio = pd.DataFrame(columns=_COLUNAS_EXAMES)
    if df_hist is None or df_hist.empty:
        return vazio
    if "created_at" in df_hist.columns:
        try:
            criado = pd.to_datetime(df_hist["created_at"], format="ISO8601", utc=True, errors="coerce")
            df_hist = df_hist.loc[criado.sort_values(kind="stable", na_position="first").index]
        except Exception:
            pass

    linhas, overrides = [], {}
    for _, r in df_hist.iterrows():
        tipo = str(r.get("tipo_documento", ""))
        if re.search(TIPO_FAIXA, tipo, re.I):
            for nome, bruto in _como_dict(r.get("parametros")).items():
                if isinstance(bruto, dict):
                    unid_o = _s(bruto.get("unidade"))
                    nome_p = normalizar_nome_parametro(nome, unid_o)
                    a_, b_ = _normalizar_faixa(bruto.get("ref_min"), bruto.get("ref_max"))
                    if a_ is not None:
                        _, u_p, a_c, b_c, _ = converter_para_unidade_padrao(nome, nome_p, a_, unid_o, a_, b_)
                        overrides[nome_p] = (a_c, b_c, u_p)
                    else:
                        overrides[nome_p] = None
            continue
        if re.search(r"nutri|lembrete|medicament|exame solicitado", tipo, re.I):
            continue

        documento, registro_id = _texto_documento(r, tipo), r.get("id")
        data = parse_data(r.get("data"))
        params = _como_dict(r.get("parametros"))
        achados = normalizar_itens(r.get("itens")).get("achados", [])
        if not data or not (params or achados):
            continue

        for nome, bruto in params.items():
            valor, unid, rmin, rmax = extrair_valor_param(bruto, nome)
            if valor is None:
                continue
            nome_pad = normalizar_nome_parametro(nome, unid)
            if motivo_parametro_ignorado(nome_pad, tipo):
                continue
            v_conv, unid_pad, rmin_conv, rmax_conv, _ = converter_para_unidade_padrao(
                nome, nome_pad, valor, unid, rmin, rmax
            )
            linhas.append({
                "data": pd.Timestamp(data),
                "parametro": nome_pad,
                "valor": v_conv,
                "unidade": unid_pad,
                "ref_min": rmin_conv,
                "ref_max": rmax_conv,
                "registro_id": registro_id,
                "documento": documento,
            })

        for a in achados:
            if a["quantidade"] is None or not a["estrutura"]:
                continue
            nome_ach = f"{a['estrutura']} ({a['exame'] or 'citologia'}{', ' + a['unidade'] if a['unidade'] else ''})"
            linhas.append({
                "data": pd.Timestamp(data),
                "parametro": nome_ach,
                "valor": float(a["quantidade"]),
                "unidade": a["unidade"],
                "ref_min": None,
                "ref_max": None,
                "registro_id": registro_id,
                "documento": documento,
            })

    if not linhas:
        return vazio

    df = pd.DataFrame(linhas)
    for c in ("ref_min", "ref_max"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("data", kind="stable")
    if "registro_id" in df.columns:
        df = df.drop_duplicates(subset=["registro_id", "parametro"], keep="last")

    repetido = df.duplicated(subset=["data", "parametro", "valor", "unidade"], keep="last")
    df = df[~(repetido & ~df["parametro"].isin(_PARAMS_ACOMPANHAMENTO))]

    # Só separa em [unidade] se for um parâmetro FORA do catálogo padrão com unidades realmente incompatíveis
    for nome_base, grupo_unidades in df.groupby("parametro", sort=False):
        if nome_base in CATALOGO_CLINICO_PADRAO:
            continue
        unidades = {str(x).strip() for x in grupo_unidades["unidade"] if str(x).strip()}
        if len(unidades) > 1:
            for idx_u, linha_u in grupo_unidades.iterrows():
                sufixo_u = str(linha_u["unidade"]).strip() or "unidade não informada"
                df.at[idx_u, "parametro"] = f"{nome_base} [{sufixo_u}]"

    df = df.reset_index(drop=True)

    refs = {}
    for p, g in df.groupby("parametro"):
        unid = next((u for u in reversed(g["unidade"].tolist()) if u), "")
        rmin, rmax, origem = float("nan"), float("nan"), "—"
        for _, lin in g.iloc[::-1].iterrows():
            a, b = _normalizar_faixa(lin["ref_min"], lin["ref_max"])
            if a is not None:
                rmin, rmax, origem = a, b, "laudo"
                break
        if origem == "—":
            padrao = REFERENCIAS_PADRAO.get(p)
            if padrao:
                a, b = padrao[especie]
                rmin, rmax, origem = a, b, "padrão"
                unid = unid or padrao["unidade"]
        if overrides.get(p):
            a_, b_, u_ = overrides[p]
            unid, rmin, rmax, origem = unid or u_, a_, b_, "personalizada"
        refs[p] = (unid, rmin, rmax, origem)

    df["unidade"] = df["parametro"].map(lambda p: refs[p][0])
    df["ref_min"] = df["parametro"].map(lambda p: refs[p][1])
    df["ref_max"] = df["parametro"].map(lambda p: refs[p][2])
    df["origem_ref"] = df["parametro"].map(lambda p: refs[p][3])
    df["grupo"] = df["parametro"].map(grupo_parametro)
    return df[_COLUNAS_EXAMES]


def resumo_ultimos_exames(df_ex):
    linhas = []
    for p, g in df_ex.groupby("parametro"):
        g = g.sort_values("data")
        ult = g.iloc[-1]
        ant = g.iloc[-2]["valor"] if len(g) > 1 else None
        status = classificar_valor(ult["valor"], ult["ref_min"], ult["ref_max"])
        unid = f" {ult['unidade']}" if ult["unidade"] else ""
        ref_txt = f"{ult['ref_min']:g} – {ult['ref_max']:g}" if ref_valida(ult["ref_min"], ult["ref_max"]) else "—"
        linhas.append({
            "Parâmetro": p, "Grupo": ult["grupo"], "Último valor": f"{ult['valor']:g}{unid}", "Referência": ref_txt,
            "Situação": ROTULO_STATUS[status],
            "Variação": f"{ult['valor'] - ant:+g}" if ant is not None else "—",
            "Data": ult["data"].strftime(FORMATO_DATA_BR), "Medições": len(g),
            "status": status, "_ordem": _ORDEM_STATUS[status],
        })
    df = pd.DataFrame(linhas).sort_values(["_ordem", "Parâmetro"]).drop(columns="_ordem")
    return df.reset_index(drop=True)

def config_eixo_data(datas, max_ticks=10):
    """Eixo X em DD/MM/AAAA (o padrão do Plotly mostra 'Nov 13, 2026')."""
    unicas = sorted({pd.Timestamp(d).to_pydatetime() for d in datas if not pd.isna(d)})
    cfg = dict(showgrid=False, hoverformat=FORMATO_DATA_BR)
    if 0 < len(unicas) <= max_ticks:
        cfg.update(tickmode="array", tickvals=unicas, ticktext=[d.strftime(FORMATO_DATA_BR) for d in unicas])
    else:
        cfg.update(tickformat=FORMATO_DATA_BR)
    return cfg

def construir_fig_evolucao(df_ex, parametros, modo_ref=True):
    """Todos os parâmetros num só gráfico, em escala comparável."""
    fig = go.Figure()
    ignorados = []
    for p in parametros:
        g = df_ex[df_ex["parametro"] == p].sort_values("data")
        if g.empty:
            continue
        if modo_ref:
            rmin, rmax = g["ref_min"].iloc[-1], g["ref_max"].iloc[-1]
            if not ref_valida(rmin, rmax):
                ignorados.append(p)
                continue
            y = (g["valor"] - rmin) / (rmax - rmin)
            esc = "Escala: %{y:.2f} (0 = mín, 1 = máx)"
        else:
            base = g["valor"].iloc[0]
            if not base:
                ignorados.append(p)
                continue
            y = (g["valor"] / base - 1) * 100
            esc = "Variação: %{y:+.1f}%"
        fig.add_trace(go.Scatter(
            x=g["data"], y=y, mode="lines+markers", name=p,
            customdata=[[v, u] for v, u in zip(g["valor"], g["unidade"])],
            hovertemplate="<b>%{fullData.name}</b><br>%{x|%d/%m/%Y}<br>Valor: %{customdata[0]} %{customdata[1]}<br>" + esc + "<extra></extra>",
        ))
    if modo_ref:
        fig.add_hrect(y0=0, y1=1, line_width=0, fillcolor="green", opacity=0.08,
                      annotation_text="Faixa saudável", annotation_position="top left", annotation_font_color="green")
    else:
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(
        height=480, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
        xaxis=config_eixo_data(df_ex["data"]),
        yaxis=dict(title="Escala da faixa de referência" if modo_ref else "Variação % desde a 1ª medição",
                   showgrid=True, gridcolor="rgba(200,200,200,0.2)"),
        legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig, ignorados

def construir_fig_mini(df_ex, colunas=3):
    """Um mini-gráfico por parâmetro, com a faixa saudável em verde."""
    params = sorted(df_ex["parametro"].unique())
    n_linhas = max(1, math.ceil(len(params) / colunas))
    titulos = []
    for p in params:
        u = df_ex.loc[df_ex["parametro"] == p, "unidade"].iloc[-1]
        titulos.append(f"{p} ({u})" if u else p)
    espac = 0.12 if n_linhas <= 1 else min(0.12, 0.8 / (n_linhas - 1))
    fig = make_subplots(rows=n_linhas, cols=colunas, subplot_titles=titulos,
                        vertical_spacing=espac, horizontal_spacing=0.08)
    for i, p in enumerate(params):
        r, c = divmod(i, colunas)
        g = df_ex[df_ex["parametro"] == p].sort_values("data")
        unid = g["unidade"].iloc[-1]
        fig.add_trace(go.Scatter(
            x=g["data"], y=g["valor"], mode="lines+markers", showlegend=False,
            line=dict(color="#2E86C1", width=3), marker=dict(size=8, color="#1B4F72"),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y} " + str(unid) + "<extra></extra>",
        ), row=r + 1, col=c + 1)
        rmin, rmax = g["ref_min"].iloc[-1], g["ref_max"].iloc[-1]
        if ref_valida(rmin, rmax):
            fig.add_hrect(y0=rmin, y1=rmax, line_width=0, fillcolor="green", opacity=0.12, row=r + 1, col=c + 1)
    fig.update_xaxes(tickformat="%d/%m/%y", nticks=3, showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.2)")
    fig.update_annotations(font_size=12)
    fig.update_layout(height=max(320, 260 * n_linhas), margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def construir_fig_serie(df_ex, nomes, unidade, altura=280):
    """Séries em VALORES REAIS (kg, mmHg...), sem precisar de faixa de referência."""
    fig = go.Figure()
    datas = []
    for n in nomes:
        g = df_ex[df_ex["parametro"] == n].sort_values("data")
        if g.empty:
            continue
        datas += list(g["data"])
        fig.add_trace(go.Scatter(
            x=g["data"], y=g["valor"], mode="lines+markers", name=n,
            line=dict(width=3), marker=dict(size=9),
            hovertemplate=f"<b>{n}</b><br>%{{x|%d/%m/%Y}}<br>%{{y:g}} {unidade}<extra></extra>"))
    fig.update_layout(height=altura, margin=dict(l=10, r=10, t=10, b=10), xaxis=config_eixo_data(datas),
                      yaxis=dict(title=unidade, showgrid=True, gridcolor="rgba(200,200,200,0.2)"),
                      showlegend=len(nomes) > 1, legend=dict(orientation="h", y=-0.25),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

def construir_fig_tratamentos(trat):
    """Linha do tempo (Gantt) dos medicamentos: uma barra por fase do esquema."""
    linhas = []
    varias_receitas = trat["data_doc"].nunique() > 1
    for _, t in trat.iterrows():
        rotulo = t["medicamento"] + (f" ({t['data_doc'].strftime('%d/%m')})" if varias_receitas else "")
        for seg in t["segmentos"]:
            linhas.append({"Medicamento": rotulo, "Início": pd.Timestamp(seg["ini"]), "Fim": pd.Timestamp(seg["fim"]),
                           "Fase": seg["fase"].get("frequencia") or "frequência não informada",
                           "Tipo": "Duração definida" if seg["definido"] else "Até a reavaliação / contínuo (previsão)"})
    if not linhas:
        return None
    df = pd.DataFrame(linhas)
    fig = px.timeline(df, x_start="Início", x_end="Fim", y="Medicamento", color="Tipo", hover_data=["Fase"],
                      color_discrete_map={"Duração definida": "#2E86C1",
                                          "Até a reavaliação / contínuo (previsão)": "#85C1E9"})
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(tickformat="%d/%m/%y", title=None)
    hoje = pd.Timestamp(_hoje_br()).to_pydatetime()
    fig.add_shape(type="line", x0=hoje, x1=hoje, y0=0, y1=1, xref="x", yref="paper", line=dict(dash="dot", color="gray"))
    fig.add_annotation(x=hoje, y=1, xref="x", yref="paper", text="hoje", showarrow=False, yshift=10, font=dict(color="gray"))
    fig.update_layout(height=max(260, 70 * df["Medicamento"].nunique() + 140), margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.25, title=None),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

# ==========================================
# ANÁLISE DE EVOLUÇÃO (tendências, comparação de datas, linha do tempo clínica)
# ==========================================
_COR_STATUS = {"normal": "#2E8B57", "abaixo": "#D64541", "acima": "#D64541", "sem_ref": "#1B4F72"}
ROTULO_EVOLUCAO = {"piorando": "🔴 Piorando", "fora_estavel": "🟠 Fora da faixa (estável)", "melhorando": "🟢 Melhorando",
                   "dentro": "✅ Dentro da faixa", "sem_ref": "⚪ Sem faixa de referência"}
_ORDEM_EVOLUCAO = {"piorando": 0, "fora_estavel": 1, "melhorando": 2, "dentro": 3, "sem_ref": 4}

def _dist_faixa(v, rmin, rmax):
    """0 dentro da faixa; fora dela, a distância ao limite mais próximo em 'larguras da faixa'."""
    amp = float(rmax) - float(rmin)
    if v < rmin:
        return (rmin - v) / amp
    if v > rmax:
        return (v - rmax) / amp
    return 0.0

def _regressao(datas, valores):
    """Mínimos quadrados sobre (dias desde a 1ª data, valor): (a, b, dias_totais) ou None."""
    datas, n = list(datas), len(list(datas))
    if n < 2:
        return None
    xs = [(d - datas[0]).days for d in datas]
    mx, my = sum(xs) / n, sum(valores) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, valores)) / den
    return my - b * mx, b, xs[-1]

def _reta_tendencia(datas, valores):
    """(x0, x1, y0, y1) da reta de tendência, ou None."""
    datas = list(datas)
    reg = _regressao(datas, valores)
    if not reg:
        return None
    a, b, total = reg
    return datas[0], datas[-1], a, a + b * total

def analisar_tendencias(df_ex, hoje=None, limiar_pct=5.0):
    """Uma linha por parâmetro: variação, tendência, evolução frente à faixa, % dentro da faixa e atualidade."""
    hoje = hoje or _hoje_br()
    linhas = []
    for p, g_bruto in df_ex.groupby("parametro"):
        g_bruto = g_bruto.sort_values("data", kind="stable")
        # Uma mediana por dia para calcular tendência; as observações originais
        # continuam preservadas no gráfico individual e na tabela de medições.
        g = (g_bruto.groupby("data", as_index=False, sort=True)
             .agg(valor=("valor", "median"), unidade=("unidade", "last"),
                  grupo=("grupo", "last"), ref_min=("ref_min", "last"),
                  ref_max=("ref_max", "last")))
        n = len(g)
        vals = [float(v) for v in g["valor"]]
        v0, v1 = vals[0], vals[-1]
        d0, d1 = g["data"].iloc[0], g["data"].iloc[-1]
        rmin, rmax = g["ref_min"].iloc[-1], g["ref_max"].iloc[-1]
        tem_ref = ref_valida(rmin, rmax)
        delta = v1 - v0
        dpct = delta / abs(v0) * 100 if v0 else None
        if n < 2:
            tendencia = "—"
        else:
            base = dpct if dpct is not None else (100.0 if delta else 0.0)
            tendencia = "→ estável" if abs(base) < limiar_pct else ("↗ subindo" if delta > 0 else "↘ descendo")
        reg = _regressao(list(g["data"]), vals) if n >= 3 else None
        media = sum(vals) / n
        inclin = reg[1] * 30 / abs(media) * 100 if reg and media else None
        status = [classificar_valor(v, rmin, rmax) for v in vals]
        fora_seg = 0
        for st_ in reversed(status):
            if st_ in ("abaixo", "acima"):
                fora_seg += 1
            else:
                break
        if not tem_ref:
            evo = "sem_ref"
        else:
            da, db = _dist_faixa(v0, rmin, rmax), _dist_faixa(v1, rmin, rmax)
            if n < 2:
                evo = "fora_estavel" if db > 0 else "dentro"
            elif db < da - 0.05:
                evo = "melhorando"
            elif db > da + 0.05:
                evo = "piorando"
            else:
                evo = "fora_estavel" if db > 0 else "dentro"
        linhas.append({
            "parametro": p, "grupo": g["grupo"].iloc[-1], "n": n, "unidade": str(g["unidade"].iloc[-1] or ""),
            "data_ini": d0, "valor_ini": v0, "data_fim": d1, "valor_fim": v1, "delta": delta, "delta_pct": dpct,
            "tendencia": tendencia, "inclinacao_mes": inclin, "evolucao": evo,
            "pct_dentro": 100 * sum(x == "normal" for x in status) / n if tem_ref else None,
            "fora_seguidas": fora_seg, "dias_desde": (hoje - d1.date()).days, "historico": vals})
    cols = ["parametro", "grupo", "n", "unidade", "data_ini", "valor_ini", "data_fim", "valor_fim", "delta", "delta_pct",
            "tendencia", "inclinacao_mes", "evolucao", "pct_dentro", "fora_seguidas", "dias_desde", "historico"]
    df = pd.DataFrame(linhas, columns=cols)
    if df.empty:
        return df
    df["_o"] = df["evolucao"].map(_ORDEM_EVOLUCAO)
    return df.sort_values(["_o", "parametro"]).drop(columns="_o").reset_index(drop=True)

def alertas_dashboard(tend, dias_desatualizado=120):
    """Pontos de atenção em texto: piorando, fora da faixa de forma persistente, sem medição recente."""
    saida = {"piorando": [], "persistente": [], "desatualizado": [], "melhorando": []}
    for _, r in tend.iterrows():
        un = f" {r['unidade']}" if r["unidade"] else ""
        faixa = f"{r['valor_ini']:g} → {r['valor_fim']:g}{un}"
        if r["evolucao"] == "piorando":
            saida["piorando"].append(f"**{r['parametro']}**: {faixa}, afastando-se da faixa saudável")
        elif r["evolucao"] == "melhorando":
            saida["melhorando"].append(f"**{r['parametro']}**: {faixa}, aproximando-se da faixa saudável")
        if r["fora_seguidas"] >= 2 and r["evolucao"] != "piorando":
            saida["persistente"].append(f"**{r['parametro']}**: fora da faixa nas últimas {r['fora_seguidas']} medições ({r['valor_fim']:g}{un})")
        if r["n"] >= 2 and r["dias_desde"] > dias_desatualizado:
            saida["desatualizado"].append(f"**{r['parametro']}**: última medição há {r['dias_desde']} dias")
    return saida

def comparar_datas(df_ex, d_a, d_b):
    """Compara os parâmetros medidos nas duas datas. Devolve (DataFrame, só_em_A, só_em_B)."""
    def _resumo_dia(data_ref):
        dia = df_ex[df_ex["data"] == pd.Timestamp(data_ref)]
        if dia.empty:
            return pd.DataFrame(columns=["valor", "grupo", "unidade", "ref_min", "ref_max"]).rename_axis("parametro")
        return (dia.groupby("parametro", as_index=True)
                .agg(valor=("valor", "median"), grupo=("grupo", "last"),
                     unidade=("unidade", "last"), ref_min=("ref_min", "last"),
                     ref_max=("ref_max", "last")))
    a = _resumo_dia(d_a)
    b = _resumo_dia(d_b)
    linhas = []
    for p in sorted(set(a.index) & set(b.index)):
        va, vb = float(a.loc[p, "valor"]), float(b.loc[p, "valor"])
        rmin, rmax = b.loc[p, "ref_min"], b.loc[p, "ref_max"]
        sa, sb = classificar_valor(va, rmin, rmax), classificar_valor(vb, rmin, rmax)
        if ref_valida(rmin, rmax):
            da, db = _dist_faixa(va, rmin, rmax), _dist_faixa(vb, rmin, rmax)
            resultado = "🟢 melhorou" if db < da - 0.05 else ("🔴 piorou" if db > da + 0.05 else "⚪ igual")
        else:
            resultado = "—"
        linhas.append({"parametro": p, "grupo": b.loc[p, "grupo"], "unidade": str(b.loc[p, "unidade"] or ""),
                       "valor_a": va, "valor_b": vb, "delta": vb - va,
                       "delta_pct": (vb - va) / abs(va) * 100 if va else None,
                       "situacao_a": ROTULO_STATUS[sa], "situacao_b": ROTULO_STATUS[sb], "resultado": resultado})
    cols = ["parametro", "grupo", "unidade", "valor_a", "valor_b", "delta", "delta_pct", "situacao_a", "situacao_b", "resultado"]
    return pd.DataFrame(linhas, columns=cols), sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))

def construir_fig_timeline(df_ex, params, trat=None, eventos=None, tendencia=False):
    """Painéis empilhados com o MESMO eixo de tempo: um por parâmetro (valores reais, faixa saudável, pontos
    coloridos pela situação) + uma faixa com os tratamentos + marcas de consultas/receitas."""
    params = [p for p in params if (df_ex["parametro"] == p).any()]
    barras = []
    if trat is not None and not trat.empty:
        varias = trat["data_doc"].nunique() > 1
        for _, t in trat.iterrows():
            rot = t["medicamento"] + (f" ({t['data_doc'].strftime('%d/%m')})" if varias else "")
            for seg in t["segmentos"]:
                barras.append((rot, pd.Timestamp(seg["ini"]), pd.Timestamp(seg["fim"]), seg["definido"],
                               seg["fase"].get("frequencia") or ""))
    n, n_meds = len(params), len({b[0] for b in barras})
    linhas = n + (1 if barras else 0)
    if linhas == 0:
        return None
    titulos = [f"{p} ({df_ex.loc[df_ex['parametro'] == p, 'unidade'].iloc[-1]})" if df_ex.loc[df_ex["parametro"] == p, "unidade"].iloc[-1] else p
               for p in params] + (["💊 Tratamentos"] if barras else [])
    fig = make_subplots(rows=linhas, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[1.0] * n + ([max(0.55, 0.3 * n_meds)] if barras else []), subplot_titles=titulos)
    for i, p in enumerate(params, start=1):
        g = df_ex[df_ex["parametro"] == p].sort_values("data")
        unid = str(g["unidade"].iloc[-1] or "")
        rmin, rmax = g["ref_min"].iloc[-1], g["ref_max"].iloc[-1]
        cores = [_COR_STATUS[classificar_valor(v, rmin, rmax)] for v in g["valor"]]
        fig.add_trace(go.Scatter(
            x=g["data"], y=g["valor"], mode="lines+markers", showlegend=False, line=dict(color="#85929E", width=2),
            marker=dict(size=11, color=cores, line=dict(width=1.5, color="white")),
            hovertemplate="<b>" + p + "</b><br>%{x|%d/%m/%Y}<br>%{y:g} " + unid + "<extra></extra>"), row=i, col=1)
        if ref_valida(rmin, rmax):
            fig.add_hrect(y0=rmin, y1=rmax, line_width=0, fillcolor="green", opacity=0.10, row=i, col=1)
        reta = _reta_tendencia(list(g["data"]), [float(v) for v in g["valor"]]) if tendencia else None
        if reta:
            fig.add_trace(go.Scatter(x=[reta[0], reta[1]], y=[reta[2], reta[3]], mode="lines", showlegend=False,
                                     line=dict(color="#7D3C98", width=2, dash="dash"), hoverinfo="skip"), row=i, col=1)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.2)", row=i, col=1)
    if barras:
        for rot, ini, fim, definido, fase in barras:
            fig.add_trace(go.Bar(
                base=[ini], x=[(fim - ini).total_seconds() * 1000], y=[rot], orientation="h", showlegend=False,
                marker=dict(color="#2E86C1" if definido else "#85C1E9"),
                hovertext=f"{rot}<br>{fase}<br>{ini:%d/%m/%Y} → {fim:%d/%m/%Y}", hoverinfo="text"), row=linhas, col=1)
        fig.update_yaxes(autorange="reversed", row=linhas, col=1)
    for dt, emoji in (eventos or []):
        x = pd.Timestamp(dt).to_pydatetime()
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color="rgba(120,120,120,0.5)", width=1, dash="dot"))
        fig.add_annotation(x=x, y=1.0, xref="x", yref="paper", text=emoji, showarrow=False, yshift=14)
    hoje = pd.Timestamp(_hoje_br()).to_pydatetime()
    fig.add_shape(type="line", x0=hoje, x1=hoje, y0=0, y1=1, xref="x", yref="paper", line=dict(color="gray", width=1, dash="dash"))
    fig.update_xaxes(type="date", tickformat="%d/%m/%y", showgrid=False)
    fig.update_annotations(font_size=12)
    fig.update_layout(barmode="overlay", height=int(230 * n + (110 + 30 * n_meds if barras else 0) + 70),
                      margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

CONFIG_PLOTLY = {"displaylogo": False, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}
ROTULO_ORIGEM = {"laudo": "📄 faixa lida do laudo", "padrão": "📚 faixa padrão genérica", "IA": "✨ faixa sugerida pela IA",
                 "personalizada": "✏️ faixa personalizada", "—": "sem faixa"}

def filtrar_parametros(lista, termo):
    """Busca sem acento e sem ordem: 'prot ur' encontra 'Proteína Urinária'."""
    tokens = _chave_param(termo).split()
    return [p for p in lista if all(t in _chave_param(p) for t in tokens)]

def estatisticas_parametro(g, rmin, rmax):
    g = g.sort_values("data").reset_index(drop=True)
    vals = [float(v) for v in g["valor"]]
    n, serie = len(vals), pd.Series(vals)
    dif = g["data"].diff().dt.days.dropna()
    imax, imin = int(serie.idxmax()), int(serie.idxmin())
    dentro = [classificar_valor(v, rmin, rmax) == "normal" for v in vals] if ref_valida(rmin, rmax) else None
    media = float(serie.mean())
    desvio = float(serie.std()) if n > 1 else None
    return {"n": n, "primeira": g["data"].iloc[0], "ultima": g["data"].iloc[-1],
            "min": (vals[imin], g["data"].iloc[imin]), "max": (vals[imax], g["data"].iloc[imax]),
            "media": media, "mediana": float(serie.median()), "desvio": desvio,
            "cv": desvio / abs(media) * 100 if desvio is not None and media else None,
            "intervalo_medio": float(dif.mean()) if len(dif) else None, "maior_intervalo": int(dif.max()) if len(dif) else None,
            "pct_dentro": 100 * sum(dentro) / n if dentro else None,
            "var_total": vals[-1] - vals[0], "var_pct": (vals[-1] - vals[0]) / abs(vals[0]) * 100 if vals[0] else None}

def construir_fig_parametro(g, unid, rmin, rmax, tendencia=False, media_movel=False, rotulos=False,
                            marcas=None, eventos=None, altura=500):
    """Gráfico interativo de UM parâmetro: faixa saudável, pontos coloridos pela situação, hover com Δ e documento,
    seletor de período (1m/3m/6m/1a/tudo), mini-mapa para navegar, tendência, média móvel e marcas clínicas."""
    g = g.sort_values("data").reset_index(drop=True)
    vals = [float(v) for v in g["valor"]]
    status = [classificar_valor(v, rmin, rmax) for v in vals]
    docs = list(g["documento"]) if "documento" in g.columns else [""] * len(g)
    custom = []
    for i, v in enumerate(vals):
        custom.append([docs[i], ROTULO_STATUS[status[i]], f"{v - vals[i - 1]:+g}" if i else "—",
                       f"{(g['data'].iloc[i] - g['data'].iloc[i - 1]).days} dias depois" if i else "1ª medição"])
    fig = go.Figure()
    if ref_valida(rmin, rmax):
        fig.add_hrect(y0=rmin, y1=rmax, line_width=0, fillcolor="green", opacity=0.10,
                      annotation_text=f"Faixa saudável {rmin:g}–{rmax:g}", annotation_position="top left",
                      annotation_font=dict(color="green", size=11))
    fig.add_trace(go.Scatter(
        x=g["data"], y=vals, mode="lines+markers", name="Medições",
        line=dict(color="#85929E", width=2.5),
        marker=dict(size=13, color=[_COR_STATUS[x] for x in status], line=dict(width=2, color="white")),
        customdata=custom,
        hovertemplate="<b>%{x|%d/%m/%Y}</b><br>Valor: <b>%{y:g} " + unid + "</b><br>%{customdata[1]}"
                      "<br>Δ vs anterior: %{customdata[2]} · %{customdata[3]}<br>📄 %{customdata[0]}<extra></extra>"))
    if media_movel and len(vals) >= 3:
        mm = pd.Series(vals).rolling(3, min_periods=2).mean()
        fig.add_trace(go.Scatter(x=g["data"], y=mm, mode="lines", name="Média móvel (3)",
                                 line=dict(color="#E67E22", width=2, dash="dot"), hoverinfo="skip"))
    reta = _reta_tendencia(list(g["data"]), vals) if tendencia else None
    if reta:
        fig.add_trace(go.Scatter(x=[reta[0], reta[1]], y=[reta[2], reta[3]], mode="lines", name="Tendência",
                                 line=dict(color="#7D3C98", width=2, dash="dash"), hoverinfo="skip"))
    if rotulos:
        for dt, v in zip(g["data"], vals):
            fig.add_annotation(x=dt, y=v, text=f"{v:g}", showarrow=False, yshift=16, font=dict(size=11))
    elif len(vals) >= 3:                                  # sem rótulos, destaca só o máximo e o mínimo
        imax, imin = vals.index(max(vals)), vals.index(min(vals))
        for idx, txt, ay in ((imax, "máx.", -32), (imin, "mín.", 32)):
            if imax != imin:
                fig.add_annotation(x=g["data"].iloc[idx], y=vals[idx], text=txt, showarrow=True, arrowhead=2,
                                   ay=ay, ax=0, font=dict(size=10, color="gray"))
    for k, (dt, texto) in enumerate(marcas or []):
        x = pd.Timestamp(dt).to_pydatetime()
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color="rgba(125,60,152,0.55)", width=1.5, dash="dot"))
        fig.add_annotation(x=x, y=1.0, xref="x", yref="paper", text=texto, showarrow=False,
                           yshift=30 + 16 * (k % 2), font=dict(size=10))
    for dt, emoji in (eventos or []):
        x = pd.Timestamp(dt).to_pydatetime()
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper",
                      line=dict(color="rgba(120,120,120,0.45)", width=1, dash="dot"))
        fig.add_annotation(x=x, y=1.0, xref="x", yref="paper", text=emoji, showarrow=False, yshift=11)
    fig.update_xaxes(type="date", tickformat="%d/%m/%Y", showgrid=False,
                     rangeslider=dict(visible=len(vals) > 1, thickness=0.07),
                     rangeselector=dict(bgcolor="rgba(150,150,150,0.15)", x=0, y=1.13, yanchor="bottom", buttons=[
                         dict(count=1, label="1m", step="month", stepmode="backward"),
                         dict(count=3, label="3m", step="month", stepmode="backward"),
                         dict(count=6, label="6m", step="month", stepmode="backward"),
                         dict(count=1, label="1a", step="year", stepmode="backward"),
                         dict(step="all", label="tudo")]))
    fig.update_yaxes(title=unid or None, showgrid=True, gridcolor="rgba(200,200,200,0.2)")
    fig.update_layout(height=altura, margin=dict(l=10, r=10, t=95, b=10), hovermode="closest",
                      legend=dict(orientation="h", y=1.27, x=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig

# ==========================================
# LITERATURA CIENTÍFICA: EUROPE PMC + SÍNTESE COM IA (RAG)
# ==========================================
# A API recupera publicações e resumos. Ela NÃO diagnostica nem decide se um animal
# tem uma doença. A IA apenas organiza hipóteses sustentadas pelas fontes recuperadas.


# Nomes de medicamentos em português -> inglês (as bases científicas são em inglês)
_MEDICAMENTOS_EN = {
    "deflazacorte": "deflazacort", "prednisolona": "prednisolone", "prednisona": "prednisone",
    "dexametasona": "dexamethasone", "anlodipino": "amlodipine", "amlodipino": "amlodipine",
    "furosemida": "furosemide", "espironolactona": "spironolactone", "amoxicilina": "amoxicillin",
    "cefalexina": "cephalexin", "doxiciclina": "doxycycline", "enrofloxacina": "enrofloxacin",
    "metronidazol": "metronidazole", "omeprazol": "omeprazole", "gabapentina": "gabapentin",
    "fenobarbital": "phenobarbital", "levotiroxina": "levothyroxine", "pimobendana": "pimobendan",
    "telmisartana": "telmisartan", "enalapril": "enalapril", "benazepril": "benazepril",
}

def _medicamento_en(nome):
    base = _chave(re.sub(r"\(.*?\)|\d.*$", "", str(nome)))
    return _MEDICAMENTOS_EN.get(base, nome)

def _nome_para_literatura(parametro):
    """Tira '[unidade]' e '(%)/(absoluto)' antes de procurar o termo em inglês."""
    nome = re.sub(r"\s+\[[^]]+\]$", "", str(parametro)).strip()
    nome = re.sub(r"\s*\((?:%|abs[^)]*|relat[^)]*)\)$", "", nome, flags=re.I)
    return _TERMOS_LITERATURA_VET.get(nome, nome)


def termos_busca_veterinaria(parametro, situacao, especie):
    base = _nome_para_literatura(parametro)
    direcao = "increased elevated high" if situacao == "acima" else (
        "decreased low" if situacao == "abaixo" else "clinical significance interpretation")
    taxon = "cat OR feline" if especie == "gato" else "dog OR canine"
    return f"({base}) AND ({direcao}) AND ({taxon})"


def _http_ler_url(url, timeout=18, tentativas=2):
    """GET com User-Agent, repetição curta para 429/5xx e erros transitórios de rede."""
    ultimo_erro = None
    for tentativa in range(tentativas):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "RelatorioPet/2.1 (veterinary literature search; contact configured in NCBI_EMAIL)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resposta:
                return resposta.read()
        except urllib.error.HTTPError as e:
            ultimo_erro = e
            repetivel = e.code in (408, 425, 429, 500, 502, 503, 504)
            if not repetivel or tentativa == tentativas - 1:
                raise
            espera = min(2 ** tentativa, 4)
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after:
                try:
                    espera = min(max(float(retry_after), 1), 8)
                except ValueError:
                    pass
            time.sleep(espera)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            ultimo_erro = e
            if tentativa == tentativas - 1:
                raise
            time.sleep(min(2 ** tentativa, 4))
    raise ultimo_erro or RuntimeError("Falha de rede sem detalhe disponível.")


def _texto_xml(elemento):
    return " ".join("".join(elemento.itertext()).split()) if elemento is not None else ""


def _buscar_artigos_pubmed(consulta, limite=6):
    """Fallback automático via NCBI E-utilities (PubMed), sem exigir chave para baixo volume."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    params = {
        "db": "pubmed", "term": consulta, "retmode": "json",
        "retmax": min(max(int(limite), 1), 8), "sort": "relevance",
        "tool": "RelatorioPet",
    }
    email = str(st.secrets.get("NCBI_EMAIL", "")).strip()
    api_key = str(st.secrets.get("NCBI_API_KEY", "")).strip()
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key

    url_busca = base + "esearch.fcgi?" + urllib.parse.urlencode(params)
    busca = json.loads(_http_ler_url(url_busca).decode("utf-8"))
    ids = busca.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    params_fetch = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml", "tool": "RelatorioPet"}
    if email:
        params_fetch["email"] = email
    if api_key:
        params_fetch["api_key"] = api_key
    xml_bytes = _http_ler_url(base + "efetch.fcgi?" + urllib.parse.urlencode(params_fetch))
    raiz = ET.fromstring(xml_bytes)

    artigos = []
    for registro in raiz.findall(".//PubmedArticle"):
        medline = registro.find(".//MedlineCitation")
        article = medline.find(".//Article") if medline is not None else None
        if article is None:
            continue
        titulo = _texto_xml(article.find("ArticleTitle"))
        if not titulo:
            continue
        abstract_parts = article.findall(".//Abstract/AbstractText")
        resumo = " ".join(_texto_xml(x) for x in abstract_parts if _texto_xml(x)).strip()
        autores = []
        for autor in article.findall(".//AuthorList/Author"):
            sobrenome = _texto_xml(autor.find("LastName"))
            nome = _texto_xml(autor.find("ForeName"))
            coletividade = _texto_xml(autor.find("CollectiveName"))
            autor_txt = (f"{sobrenome} {nome}".strip() if sobrenome or nome else coletividade)
            if autor_txt:
                autores.append(autor_txt)
        revista = _texto_xml(article.find(".//Journal/Title"))
        ano = _texto_xml(article.find(".//Journal/JournalIssue/PubDate/Year"))
        if not ano:
            ano = _texto_xml(article.find(".//Journal/JournalIssue/PubDate/MedlineDate"))[:4]
        pmid = _texto_xml(medline.find("PMID")) if medline is not None else ""
        doi = ""
        for artigo_id in registro.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if artigo_id.attrib.get("IdType", "").lower() == "doi":
                doi = _texto_xml(artigo_id)
                break
        url_artigo = "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/" if pmid else "https://pubmed.ncbi.nlm.nih.gov/"
        artigos.append({
            "titulo": titulo, "ano": ano[:4], "autores": ", ".join(autores[:8]),
            "revista": revista, "doi": doi, "pmid": pmid, "pmcid": "",
            "resumo": resumo[:4500], "url": url_artigo, "acesso_aberto": False,
            "_fonte_api": "PubMed (fallback NCBI)",
        })
    return artigos


@st.cache_data(ttl=86400, show_spinner=False)
def buscar_artigos_europepmc(consulta, limite=6):
    """Tenta Europe PMC; repete falhas transitórias e usa PubMed como reserva."""
    endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = urllib.parse.urlencode({
        "query": consulta,
        "format": "json",
        "pageSize": min(max(int(limite), 1), 8),
        "resultType": "core",
    })
    erro_europe = None
    europe_respondeu = False
    artigos = []
    try:
        payload = json.loads(_http_ler_url(f"{endpoint}?{params}").decode("utf-8"))
        europe_respondeu = True
        for item in payload.get("resultList", {}).get("result", []):
            titulo = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()
            if not titulo:
                continue
            resumo = re.sub(r"<[^>]*>", " ", str(item.get("abstractText") or ""))
            resumo = re.sub(r"\s+", " ", resumo).strip()
            pmid = str(item.get("pmid") or "").strip()
            pmcid = str(item.get("pmcid") or "").strip()
            doi = str(item.get("doi") or "").strip()
            if doi:
                url_artigo = "https://doi.org/" + doi
            elif pmid:
                url_artigo = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            elif pmcid:
                url_artigo = f"https://europepmc.org/articles/{pmcid}"
            else:
                url_artigo = "https://europepmc.org/search?query=" + urllib.parse.quote(titulo)
            artigos.append({
                "titulo": titulo,
                "ano": str(item.get("pubYear") or item.get("firstPublicationDate") or "")[:4],
                "autores": str(item.get("authorString") or ""),
                "revista": str(item.get("journalTitle") or ""),
                "doi": doi,
                "pmid": pmid,
                "pmcid": pmcid,
                "resumo": resumo[:4500],
                "url": url_artigo,
                "acesso_aberto": str(item.get("isOpenAccess") or "N").upper() == "Y",
                "_fonte_api": "Europe PMC",
            })
    except Exception as e:
        erro_europe = e

    if artigos:
        return artigos

    # Use PubMed se Europe PMC falhar ou responder sem resultados.
    try:
        artigos_pubmed = _buscar_artigos_pubmed(consulta, limite)
    except Exception as erro_pubmed:
        estado_europe = ("sem resultados" if europe_respondeu else str(erro_europe)[:180])
        raise RuntimeError(
            f"Europe PMC: {estado_europe}. A busca de reserva no PubMed também falhou "
            f"({str(erro_pubmed)[:180]}). Tente novamente mais tarde ou abra a busca diretamente no PubMed."
        ) from erro_pubmed

    if artigos_pubmed:
        return artigos_pubmed
    if erro_europe is not None:
        raise RuntimeError(
            f"Europe PMC está indisponível ({str(erro_europe)[:180]}). "
            "O PubMed respondeu, mas não encontrou artigos para esta consulta."
        ) from erro_europe
    return []


def gerar_sintese_causas_literatura(especie, parametro, situacao, historico, tendencia, artigos):
    """Solicita síntese estritamente baseada nos artigos recuperados, sem concluir diagnóstico."""
    fontes = []
    for i, a in enumerate(artigos, start=1):
        if not a.get("resumo"):
            continue  # título sem resumo não é evidência suficiente para atribuir causas
        fontes.append({
            "id": i, "titulo": a.get("titulo"), "ano": a.get("ano"),
            "revista": a.get("revista"), "resumo": a.get("resumo", "")[:3000],
        })
    prompt = f"""Você é um assistente de apoio à leitura de exames veterinários. Não é o médico-veterinário.
Analise SOMENTE o parâmetro selecionado e as publicações fornecidas. Não faça diagnóstico, não prescreva
tratamentos e não invente referências. Diferencie associação descrita em literatura de hipótese possível.
Se os artigos não sustentarem uma causa, diga que a evidência recuperada é insuficiente.
Considere espécie, unidades, referência do laboratório, quantidade de medições e evolução temporal.
Uma medição isolada não demonstra doença. Não extrapole intervalos de referência entre laboratórios.

ESPÉCIE: {especie}
PARÂMETRO: {parametro}
SITUAÇÃO DE REFERÊNCIA: {situacao}
HISTÓRICO DO PARÂMETRO (dados anonimizados):
{json.dumps(historico, ensure_ascii=False)}
RESUMO DA TENDÊNCIA:
{json.dumps(tendencia, ensure_ascii=False)}
PUBLICAÇÕES RECUPERADAS (cite somente pelos IDs numéricos):
{json.dumps(fontes, ensure_ascii=False)}

Retorne JSON válido com esta estrutura:
{{
  "interpretacao": "síntese curta e cautelosa do padrão observado",
  "possiveis_causas": [
    {{"causa":"nome", "relacao_com_o_parametro":"explicação fisiológica", "evidencia":"mais consistente|moderada|limitada|insuficiente", "fontes":[1], "o_que_diferenciar":"dados clínicos ou exames que ajudam o veterinário a distinguir a hipótese"}}
  ],
  "contextos_que_podem_influenciar": ["fatores pré-analíticos, medicamentos ou condições fisiológicas pertinentes"],
  "dados_que_faltam": ["informações que impedem interpretar o resultado com segurança"],
  "pontos_para_discutir_com_o_veterinario": ["perguntas ou exames complementares que o profissional pode considerar"],
  "limites_da_analise": "o que não pode ser concluído com os dados disponíveis"
}}
"""
    return executar_ia_com_fallback(prompt, json_mode=True, usar_cache=False)


# ==========================================
# TABELA DO DIA (MÉDIA E MEDIANA) E CRUZAMENTO DE PARÂMETROS COM MEDICAMENTOS
# ==========================================
def nomes_pressao_presentes(df_ex):
    """Nomes de pressão arterial que existem nos dados, na ordem padrão."""
    return [n for n in _PARAMS_ACOMPANHAMENTO if n.startswith("Pressão") and (df_ex["parametro"] == n).any()]

def tabela_medidas_diarias(df_ex, nomes):
    """Uma linha por dia e parâmetro: nº de aferições, média, mediana, faixa e os valores do dia.
    Serve para o que é medido várias vezes no mesmo dia, como a pressão arterial."""
    colunas = ["Data", "Parâmetro", "Aferições", "Média", "Mediana", "Mín–Máx", "Valores do dia"]
    if df_ex is None or df_ex.empty:
        return pd.DataFrame(columns=colunas)
    d = df_ex[df_ex["parametro"].isin(nomes)]
    ordem = {n: i for i, n in enumerate(nomes)}
    linhas = []
    for (dia, nome), g in d.groupby(["data", "parametro"], sort=False):
        v = [float(x) for x in g["valor"]]
        s = pd.Series(v)
        linhas.append({"_dia": dia, "_ord": ordem.get(nome, 99), "Data": dia.strftime(FORMATO_DATA_BR), "Parâmetro": nome,
                       "Aferições": len(v), "Média": round(float(s.mean()), 1), "Mediana": round(float(s.median()), 1),
                       "Mín–Máx": f"{min(v):g}–{max(v):g}" if len(v) > 1 else f"{v[0]:g}",
                       "Valores do dia": ", ".join(f"{x:g}" for x in v)})
    if not linhas:
        return pd.DataFrame(columns=colunas)
    out = pd.DataFrame(linhas).sort_values(["_dia", "_ord"], ascending=[False, True], kind="stable")
    return out.drop(columns=["_dia", "_ord"]).reset_index(drop=True)

def _valores_por_dia(df_ex, parametro):
    """Mediana diária de um parâmetro (várias aferições no mesmo dia contam como um dia só)."""
    g = df_ex[df_ex["parametro"] == parametro]
    return g.groupby("data")["valor"].median().sort_index()

def perfil_parametros(df_ex, tend):
    """Um dicionário por parâmetro com o estado atual e o que o torna 'alterado':
    fora da faixa no último exame, piorando ou fora da faixa de forma persistente."""
    mapa = {r["parametro"]: r for _, r in tend.iterrows()} if tend is not None and not tend.empty else {}
    saida = []
    for p, g in df_ex.groupby("parametro"):
        g = g.sort_values("data", kind="stable")
        ult = g.iloc[-1]
        rmin, rmax = ult["ref_min"], ult["ref_max"]
        tem_ref = ref_valida(rmin, rmax)
        situacao = classificar_valor(ult["valor"], rmin, rmax)
        tr = mapa.get(p)
        fora = situacao in ("abaixo", "acima")
        piorando = bool(tr is not None and tr["evolucao"] == "piorando" and int(tr["n"]) >= 2)
        persistente = bool(tr is not None and int(tr["fora_seguidas"]) >= 2)
        diario = g.groupby("data")["valor"].median().sort_index()
        pct = None if tr is None or pd.isna(tr["delta_pct"]) else float(tr["delta_pct"])
        saida.append({
            "parametro": p, "grupo": ult["grupo"], "unidade": str(ult["unidade"] or ""),
            "ultimo_valor": float(ult["valor"]), "data_ultimo": pd.Timestamp(ult["data"]),
            "ref_min": float(rmin) if tem_ref else None, "ref_max": float(rmax) if tem_ref else None,
            "situacao": situacao, "evolucao": str(tr["evolucao"]) if tr is not None else "—",
            "variacao_pct": pct, "dias": int(len(diario)),
            "gravidade": _dist_faixa(float(ult["valor"]), float(rmin), float(rmax)) if tem_ref else 0.0,
            "alterado": bool(fora or piorando or persistente),
            "historico": [{"data": d.strftime(FORMATO_DATA_BR), "valor": float(v)} for d, v in diario.tail(6).items()],
        })
    return saida

def medicamentos_para_cruzamento(trat, dia_ref):
    """Medicamentos prescritos, sem repetições (mesmo nome, dose e início), marcando os que estavam em uso em dia_ref."""
    if trat is None or trat.empty:
        return []
    dia_ref, vistos, saida = pd.Timestamp(dia_ref), set(), []
    for _, t in trat.sort_values("inicio").iterrows():
        chave = (_chave(t["medicamento"]), _chave(t["dose"]), t["inicio"])
        if chave in vistos:
            continue
        vistos.add(chave)
        ini = pd.Timestamp(t["inicio"])
        fim = None if t["fim"] is None or pd.isna(t["fim"]) else pd.Timestamp(t["fim"])
        saida.append({"medicamento": _s(t["medicamento"]), "dose": _s(t["dose"]), "via": _s(t["via"]),
                      "esquema": _s(t["esquema"]), "condicional": _s(t["condicional"]), "aberto": bool(t["aberto"]),
                      "_ini": ini, "_fim": fim, "em_uso_na_ultima_coleta": bool(ini <= dia_ref and (fim is None or dia_ref <= fim))})
    return saida

def cruzar_medicamentos_parametros(df_ex, meds, parametros):
    """Para cada medicamento x parâmetro com medições dos DOIS lados do início do tratamento:
    último valor antes, valor mais recente depois e se o parâmetro se aproximou ou se afastou da faixa.
    É só observação temporal: não prova que o medicamento causou a mudança."""
    colunas = ["Medicamento", "Início", "Parâmetro", "Antes (data)", "Antes", "Depois (data)", "Depois", "Δ", "Δ %", "Em relação à faixa"]
    linhas = []
    for m in meds:
        for p in parametros:
            s = _valores_por_dia(df_ex, p)
            antes, depois = s[s.index < m["_ini"]], s[s.index >= m["_ini"]]
            if antes.empty or depois.empty:
                continue
            va, vd = float(antes.iloc[-1]), float(depois.iloc[-1])
            ult = df_ex[df_ex["parametro"] == p].sort_values("data", kind="stable").iloc[-1]
            if ref_valida(ult["ref_min"], ult["ref_max"]):
                da, dd = _dist_faixa(va, ult["ref_min"], ult["ref_max"]), _dist_faixa(vd, ult["ref_min"], ult["ref_max"])
                rel = "🟢 aproximou-se" if dd < da - 0.05 else ("🔴 afastou-se" if dd > da + 0.05 else "⚪ sem mudança")
            else:
                rel = "—"
            linhas.append({"Medicamento": f"{m['medicamento']} {m['dose']}".strip(), "Início": m["_ini"].strftime(FORMATO_DATA_BR),
                           "Parâmetro": p, "Antes (data)": antes.index[-1].strftime(FORMATO_DATA_BR), "Antes": va,
                           "Depois (data)": depois.index[-1].strftime(FORMATO_DATA_BR), "Depois": vd, "Δ": vd - va,
                           "Δ %": (vd - va) / abs(va) * 100 if va else None, "Em relação à faixa": rel})
    return pd.DataFrame(linhas, columns=colunas)

def buscar_literatura_cruzada(alterados, meds, especie, max_params=5, por_param=3, por_med=2, max_meds=3):
    """Busca artigos para (1) cada parâmetro alterado, (2) o padrão combinado dos dois mais alterados e
    (3) cada medicamento escolhido. Falhas de uma consulta não derrubam as demais.
    Devolve (artigos sem repetição, lista de erros)."""
    taxon = "cat OR feline" if especie == "gato" else "dog OR canine"
    topo = alterados[:max_params]
    consultas = [(a["parametro"], termos_busca_veterinaria(a["parametro"], a["situacao"], especie), por_param) for a in topo]
    if len(topo) >= 2:
        b1, b2 = (_nome_para_literatura(a["parametro"]) for a in topo[:2])
        consultas.append((f"padrão combinado: {topo[0]['parametro']} + {topo[1]['parametro']}",
                          f"({b1}) AND ({b2}) AND ({taxon})", 3))
    for m in meds[:max_meds]:
        consultas.append((f"medicamento: {m['medicamento']}",
                          f"({_medicamento_en(m['medicamento'])}) AND (adverse effects OR laboratory OR hematology OR serum biochemistry) AND ({taxon})",
                          por_med))
    artigos, vistos, erros = [], set(), []
    for rotulo, consulta, limite in consultas:
        try:
            achados = buscar_artigos_europepmc(consulta, limite=limite)
        except Exception as e:
            erros.append(f"{rotulo}: {str(e)[:160]}")
            continue
        for a in achados:
            chave = a.get("doi") or a.get("pmid") or _chave(a.get("titulo", ""))
            if chave in vistos:
                continue
            vistos.add(chave)
            artigos.append(dict(a, _consulta=rotulo))
    if consultas and len(erros) == len(consultas):
        raise RuntimeError("Nenhuma consulta à literatura funcionou. " + " | ".join(erros[:2]))
    return artigos[:20], erros

def gerar_sintese_cruzada_literatura(especie, perfil, meds, cruzamentos, artigos):
    """Síntese que considera TODOS os parâmetros alterados e os medicamentos ao mesmo tempo,
    apoiada somente nos artigos recuperados. Não diagnostica nem sugere mudar tratamento."""
    fontes = [{"id": i, "consulta": a.get("_consulta"), "titulo": a.get("titulo"), "ano": a.get("ano"),
               "revista": a.get("revista"), "resumo": a.get("resumo", "")[:1500]}
              for i, a in enumerate(artigos, start=1) if a.get("resumo")]
    perfil_ia = [{k: x[k] for k in ("parametro", "grupo", "unidade", "ultimo_valor", "ref_min", "ref_max", "situacao",
                                    "evolucao", "variacao_pct", "dias", "historico")} | {"data_ultimo": x["data_ultimo"].strftime(FORMATO_DATA_BR)}
                 for x in perfil]
    meds_ia = [{"medicamento": m["medicamento"], "dose": m["dose"], "via": m["via"], "esquema": m["esquema"],
                "inicio": m["_ini"].strftime(FORMATO_DATA_BR), "fim": m["_fim"].strftime(FORMATO_DATA_BR) if m["_fim"] is not None else None,
                "em_uso_na_ultima_coleta": m["em_uso_na_ultima_coleta"]} for m in meds]
    cruz_ia = [] if cruzamentos is None or cruzamentos.empty else [
        {k: (None if pd.isna(v) else (round(float(v), 3) if isinstance(v, (int, float)) else str(v))) for k, v in linha.items()}
        for linha in cruzamentos.to_dict("records")]
    prompt = f"""Você é um assistente de apoio à leitura de exames veterinários. Não é o médico-veterinário.
Analise os parâmetros alterados EM CONJUNTO, como um padrão, e não um por um. Considere também os medicamentos
em uso. Não faça diagnóstico, não prescreva e NUNCA sugira iniciar, suspender ou mudar a dose de um medicamento:
quando um medicamento puder influenciar um exame, apenas aponte isso para ser discutido com o veterinário.
Afirmações causais só podem se apoiar nas publicações fornecidas (cite pelos IDs numéricos). A comparação
"antes e depois do início do medicamento" é só observação no tempo e não prova causa. Se as publicações
não sustentarem uma relação, diga que a evidência recuperada é insuficiente. Aponte também quais parâmetros
alterados NÃO ficam explicados pelas hipóteses levantadas. Uma única medição não demonstra doença; considere
unidades, a referência do laboratório e a evolução no tempo.

ESPÉCIE: {especie}
PARÂMETROS ALTERADOS (dados anonimizados):
{json.dumps(perfil_ia, ensure_ascii=False)}
MEDICAMENTOS PRESCRITOS:
{json.dumps(meds_ia, ensure_ascii=False)}
ANTES E DEPOIS DO INÍCIO DE CADA MEDICAMENTO:
{json.dumps(cruz_ia, ensure_ascii=False)}
PUBLICAÇÕES RECUPERADAS:
{json.dumps(fontes, ensure_ascii=False)}

Retorne JSON válido com esta estrutura:
{{
  "interpretacao_integrada": "síntese curta e cautelosa do conjunto de alterações",
  "padroes_entre_parametros": [{{"padrao":"nome do padrão", "parametros_envolvidos":["..."], "leitura":"o que a combinação sugere fisiologicamente", "evidencia":"mais consistente|moderada|limitada|insuficiente", "fontes":[1]}}],
  "possiveis_causas": [{{"causa":"nome", "parametros_que_explica":["..."], "parametros_que_nao_explica":["..."], "relacao":"explicação fisiológica", "evidencia":"mais consistente|moderada|limitada|insuficiente", "fontes":[1], "o_que_diferenciar":"dados ou exames que ajudam o veterinário a distinguir"}}],
  "medicamentos_e_exames": [{{"medicamento":"nome", "parametros_possivelmente_relacionados":["..."], "relacao":"efeito descrito na literatura e/ou associação temporal observada", "evidencia":"mais consistente|moderada|limitada|insuficiente", "fontes":[1], "observacao":"o que discutir com o veterinário"}}],
  "contextos_que_podem_influenciar": ["fatores pré-analíticos, dieta, hidratação, condições fisiológicas"],
  "dados_que_faltam": ["informações que impedem interpretar com segurança"],
  "pontos_para_discutir_com_o_veterinario": ["perguntas ou exames complementares"],
  "limites_da_analise": "o que não pode ser concluído com os dados disponíveis"
}}
"""
    return executar_ia_com_fallback(prompt, json_mode=True, usar_cache=False)

def _limpar_multiselect(chave, opcoes):
    """Remove do estado do widget valores que já não existem nas opções (evita erro após mudar os dados)."""
    if chave in st.session_state and isinstance(st.session_state[chave], list):
        st.session_state[chave] = [v for v in st.session_state[chave] if v in opcoes]

def mostrar_sintese_cruzada(analise, artigos):
    if not isinstance(analise, dict):
        st.write(analise)
        return

    def _fontes(ids):
        validas = [artigos[int(j) - 1] for j in (ids or []) if str(j).isdigit() and 1 <= int(j) <= len(artigos)]
        if validas:
            st.markdown("**Fontes:**")
            for f in validas:
                st.markdown(f"- [{f.get('titulo', 'Publicação')}]({f['url']}) ({f.get('ano') or 's.d.'})")

    def _lista(valor):
        return [str(x) for x in valor] if isinstance(valor, list) else ([str(valor)] if valor else [])

    if analise.get("interpretacao_integrada"):
        st.write(analise["interpretacao_integrada"])
    for titulo, chave, campo_titulo in (("🧩 Padrões entre os parâmetros", "padroes_entre_parametros", "padrao"),
                                        ("🧭 Possíveis causas (consideradas em conjunto)", "possiveis_causas", "causa"),
                                        ("💊 Medicamentos e exames", "medicamentos_e_exames", "medicamento")):
        itens = analise.get(chave) or []
        if not itens:
            continue
        st.markdown(f"##### {titulo}")
        for it in itens:
            if not isinstance(it, dict):
                st.markdown(f"- {it}")
                continue
            with st.expander(str(it.get(campo_titulo) or "Item sem nome")):
                for rotulo, campo in (("Parâmetros envolvidos", "parametros_envolvidos"),
                                      ("Parâmetros que esta hipótese explica", "parametros_que_explica"),
                                      ("Parâmetros que ela NÃO explica", "parametros_que_nao_explica"),
                                      ("Parâmetros possivelmente relacionados", "parametros_possivelmente_relacionados")):
                    if _lista(it.get(campo)):
                        st.markdown(f"**{rotulo}:** " + ", ".join(_lista(it.get(campo))))
                for campo in ("leitura", "relacao"):
                    if it.get(campo):
                        st.write(it[campo])
                if it.get("evidencia"):
                    st.caption("Força da evidência indicada pela síntese: " + str(it["evidencia"]))
                if it.get("o_que_diferenciar"):
                    st.markdown("**O que ajuda a diferenciar:** " + str(it["o_que_diferenciar"]))
                if it.get("observacao"):
                    st.markdown("**Para discutir com o veterinário:** " + str(it["observacao"]))
                _fontes(it.get("fontes"))
    for rotulo, chave in (("Contextos que podem influenciar", "contextos_que_podem_influenciar"),
                          ("Dados que ainda faltam", "dados_que_faltam"),
                          ("Pontos para discutir com o veterinário", "pontos_para_discutir_com_o_veterinario")):
        itens = _lista(analise.get(chave))
        if itens:
            st.markdown(f"**{rotulo}**")
            for it in itens:
                st.markdown(f"- {it}")
    if analise.get("limites_da_analise"):
        st.info("Limites: " + str(analise["limites_da_analise"]))

def renderizar_analise_cruzada(paciente, especie, df_ex, df_hist_pac, tend):
    """Análise de possíveis causas que cruza TODOS os parâmetros alterados entre si e com os medicamentos."""
    perfil = perfil_parametros(df_ex, tend)
    alterados = sorted([x for x in perfil if x["alterado"]], key=lambda x: (-x["gravidade"], x["parametro"]))
    if not alterados:
        st.info("Nenhum parâmetro está fora da faixa, piorando ou fora da faixa de forma persistente. "
                "Para investigar um parâmetro específico, use **Investigar um único parâmetro**.")
        return
    st.markdown("#### 🔀 Parâmetros alterados, considerados em conjunto")
    st.caption("Fora da faixa no último exame, piorando ou fora da faixa de forma persistente, do mais distante da faixa para o menos distante.")
    st.dataframe(pd.DataFrame([{
        "Parâmetro": x["parametro"], "Último valor": f"{x['ultimo_valor']:g} {x['unidade']}".strip(),
        "Referência": f"{x['ref_min']:g} – {x['ref_max']:g}" if x["ref_min"] is not None else "—",
        "Situação": ROTULO_STATUS[x["situacao"]], "Evolução": ROTULO_EVOLUCAO.get(x["evolucao"], "—"),
        "Data": x["data_ultimo"].strftime(FORMATO_DATA_BR), "Dias medidos": x["dias"]} for x in alterados]),
        hide_index=True, use_container_width=True)

    nomes = [x["parametro"] for x in alterados]
    chave_p = f"lit_cruz_params_{paciente}"
    st.session_state.setdefault(chave_p, nomes[:6])
    _limpar_multiselect(chave_p, nomes)
    escolhidos = st.multiselect("Parâmetros incluídos no cruzamento (máximo 6)", nomes, key=chave_p)
    if len(escolhidos) > 6:
        st.warning("Mais de 6 parâmetros: usando os 6 mais distantes da faixa.")
    sel = [x for x in alterados if x["parametro"] in escolhidos][:6]
    if not sel:
        st.info("Escolha ao menos um parâmetro para cruzar.")
        return

    dia_ref = max(x["data_ultimo"] for x in sel)
    meds = medicamentos_para_cruzamento(montar_tratamentos(df_hist_pac), dia_ref)
    meds_sel = []
    if meds:
        rotulos = {}
        for m in meds:
            rotulos[f"{m['medicamento']} · {m['dose'] or 'dose não informada'} · início {m['_ini'].strftime(FORMATO_DATA_BR)}"] = m
        chave_m = f"lit_cruz_meds_{paciente}"
        st.session_state.setdefault(chave_m, [r for r, m in rotulos.items() if m["em_uso_na_ultima_coleta"]])
        _limpar_multiselect(chave_m, list(rotulos))
        esc_m = st.multiselect("Medicamentos incluídos no cruzamento", list(rotulos), key=chave_m,
                               help="Já vêm marcados os que estavam em uso na data do exame mais recente. "
                                    "Inclua outros se quiser ver o antes e depois do início de cada um.")
        meds_sel = [rotulos[r] for r in esc_m]
    else:
        st.caption("Nenhum medicamento estruturado foi encontrado. Receitas lidas pela IA ou cadastradas em Medicamentos entram aqui.")

    cruz = cruzar_medicamentos_parametros(df_ex, meds_sel, [x["parametro"] for x in sel])
    if meds_sel and cruz.empty:
        st.caption("Não há medições antes e depois do início dos medicamentos escolhidos para esses parâmetros.")
    elif not cruz.empty:
        with st.expander("💊 Medicamento × parâmetro: valor antes e depois do início", expanded=True):
            st.dataframe(cruz, hide_index=True, use_container_width=True, column_config={
                "Antes": st.column_config.NumberColumn(format="%g"), "Depois": st.column_config.NumberColumn(format="%g"),
                "Δ": st.column_config.NumberColumn(format="%+.2f"), "Δ %": st.column_config.NumberColumn(format="%+.1f%%")})
            st.caption("É só uma observação no tempo: outros fatores (dieta, hidratação, evolução da doença) também mudam os exames. "
                       "Não indica que o medicamento causou a variação.")

    st.markdown("#### 📚 Literatura e síntese cruzada")
    st.caption("Busca artigos sobre cada parâmetro alterado, sobre o padrão combinado dos dois mais alterados e sobre cada medicamento "
               "escolhido. A IA só relaciona o que esses artigos sustentam. O nome do paciente não é enviado.")
    assinatura = json.dumps({"p": paciente, "e": especie, "sel": [(x["parametro"], x["ultimo_valor"], x["data_ultimo"].isoformat()) for x in sel],
                             "m": [(m["medicamento"], m["dose"], m["_ini"].isoformat()) for m in meds_sel]}, sort_keys=True, default=str)
    chave = "lit_cruz_" + hashlib.sha1(assinatura.encode("utf-8")).hexdigest()[:16]
    if st.button("🔎 Pesquisar literatura e cruzar", type="primary", use_container_width=True, key="lit_cruz_buscar"):
        try:
            with st.spinner("Consultando artigos científicos (pode levar alguns segundos)..."):
                artigos, erros = buscar_literatura_cruzada(sel, meds_sel, especie)
            st.session_state[chave + "_artigos"], st.session_state[chave + "_erros"] = artigos, erros
            st.session_state.pop(chave + "_analise", None)
            if not artigos:
                st.warning("A pesquisa não retornou artigos para esta combinação. Tente menos parâmetros ou use o PubMed diretamente.")
            elif (tem_gemini or tem_groq) and any(a.get("resumo") for a in artigos):
                with st.spinner("Cruzando parâmetros e medicamentos com o que a literatura descreve..."):
                    st.session_state[chave + "_analise"] = gerar_sintese_cruzada_literatura(
                        "gato" if especie == "gato" else "cão", sel, meds_sel, cruz, artigos)
            elif not (tem_gemini or tem_groq):
                st.info("Os artigos foram recuperados. Configure GEMINI_API_KEY ou GROQ_API_KEY para gerar a síntese assistida por IA.")
            else:
                st.warning("Os artigos recuperados não trazem resumos. Para evitar inferências só a partir de títulos, não foi gerada a síntese.")
        except Exception as e:
            st.error(f"Não foi possível concluir a pesquisa: {str(e)[:500]}")

    artigos_salvos = st.session_state.get(chave + "_artigos", [])
    if artigos_salvos:
        for e_ in st.session_state.get(chave + "_erros", []):
            st.caption(f"⚠️ Consulta sem resultado: {e_}")
        analise = st.session_state.get(chave + "_analise")
        if analise:
            st.markdown("---")
            st.markdown("#### 🧭 Síntese assistida por IA (todos os parâmetros e medicamentos)")
            mostrar_sintese_cruzada(analise, artigos_salvos)
        else:
            st.caption("Literatura recuperada. A síntese será exibida quando houver uma chave de IA configurada.")
        st.markdown("#### 📚 Publicações encontradas")
        for i, art in enumerate(artigos_salvos, start=1):
            with st.expander(f"[{i}] {art.get('titulo', 'Artigo sem título')} ({art.get('ano') or 's.d.'})"):
                st.caption("Encontrado em: " + str(art.get("_consulta", "")))
                meta = " · ".join(x for x in [art.get("autores", ""), art.get("revista", ""), art.get("ano", "")] if x)
                if meta:
                    st.caption(meta)
                st.write(art.get("resumo") or "O registro recuperado não disponibiliza resumo.")
                st.markdown(f"[Abrir publicação]({art['url']})")

    q_pubmed = urllib.parse.quote(termos_busca_veterinaria(sel[0]["parametro"], sel[0]["situacao"], especie))
    st.markdown(f"[Abrir a busca do parâmetro mais alterado no PubMed](https://pubmed.ncbi.nlm.nih.gov/?term={q_pubmed})")


# ==========================================
# PROMPTS (um único pedido à IA por documento / rótulo)
# ==========================================
PROMPT_EXTRACAO_EXAME = """Você é um assistente veterinário. Leia o documento médico veterinário descrito abaixo.

<<ORIGEM>>

Regras:
- Responda SOMENTE com um JSON válido, sem comentários e sem markdown.
- "data": data da COLETA (ou do documento) no formato AAAA-MM-DD. No documento as datas costumam estar em DD/MM/AAAA; prefira a data da coleta à data de impressão.
- "parametros": use SEMPRE os nomes oficiais exatos:* Hemograma: Hemácias, Hemoglobina, Hematócrito, VCM, HCM, CHCM, RDW, Leucócitos, Plaquetas, Proteínas Totais Plasmáticas; para diferencial use SEMPRE o par "Neutrófilos Segmentados (%)" e "Neutrófilos Segmentados (absoluto)" (idem para Neutrófilos Bastonetes, Linfócitos, Monócitos, Eosinófilos, Basófilos, Reticulócitos).
  * Bioquímica: Ureia (se o laudo trouxer BUN, escreva a chave como "BUN" para conversão automática), Creatinina, SDMA, ALT (TGP), AST (TGO), Fosfatase Alcalina, GGT, Bilirrubina Total, Bilirrubina Direta, Bilirrubina Indireta, Glicose, Proteínas Totais, Albumina, Globulina, Relação Albumina/Globulina, Fósforo, Cálcio, Cálcio Iônico, Colesterol, Triglicerídeos, Sódio, Potássio, Cloreto.
  * Urinálise: pH Urinário, Densidade Urinária, Volume Urinário, Proteína Urinária, Creatinina Urinária, Relação Proteína/Creatinina Urinária, Hemácias na Urina, Leucócitos na Urina, Cilindros Hialinos, Células Caudadas, Células de Transição. NUNCA chame Creatinina Urinária ou Proteína Urinária apenas de "Creatinina" ou "Proteína".
  * Pressão arterial: Pressão Arterial Sistólica, Pressão Arterial Diastólica, Pressão Arterial Média (e apenas se o laudo informar os extremos das aferições: Pressão Arterial Máxima e Pressão Arterial Mínima). Informe sempre a unidade exata do laudo (ex.: mmHg, cmHg, kPa).
- Leia LINHA POR LINHA. Em cada linha, "valor" é SEMPRE o RESULTADO do paciente. Os valores de referência ficam em outra coluna ("Valores de referência", "VR", "Intervalo") e vão SOMENTE em ref_min/ref_max. Nunca use um valor de referência como resultado e nunca misture dados de linhas diferentes.
- Se uma linha tiver resultado relativo (%) e absoluto (/µL), crie DOIS itens separados, por exemplo "Neutrófilos Segmentados (%)" e "Neutrófilos Segmentados (absoluto)".
- Se um valor estiver ilegível ou ausente, OMITA o parâmetro. Nunca invente nem estime.
- Cada parâmetro: {"valor": número, "unidade": "texto", "ref_min": número ou null, "ref_max": número ou null}. Use ponto como separador decimal e copie o valor exatamente como está no laudo, sem converter unidades. O ponto de MILHAR não é decimal: \"2.496\" /mm³ deve ser escrito 2496 e \"7.384\" deve ser escrito 7384. ref_min e ref_max são os valores de referência impressos no próprio laudo; se vier só "até X", use ref_min 0; se o laudo não trouxer referência, use null nos dois.
- NUNCA inclua em \"parametros\" doses de medicamentos, quantidades de produtos, idade do animal, número de aferições ou datas: apenas medidas clínicas do paciente.
- Pressão arterial: use os nomes \"Pressão Arterial Sistólica\", \"Pressão Arterial Diastólica\" e \"Pressão Arterial Média\" (unidade mmHg); se o laudo trouxer a máxima e a mínima das aferições, use \"Pressão Arterial Máxima\" e \"Pressão Arterial Mínima\".
- PESO: se o cabeçalho trouxer o peso do animal (ex.: "Peso: 32,300 kg em 07/12/2026"), inclua SEMPRE em "parametros", em qualquer tipo de documento: "Peso": {"valor": 32.3, "unidade": "kg", "ref_min": null, "ref_max": null}. Para o Peso (e só para ele) converta gramas em kg.
- Se o documento não tiver exames numéricos (receita, consulta etc.), "parametros" contém apenas o Peso (quando existir) ou {}.
- "tipo_documento": Receita, Exame, Atestado, Fatura ou Consulta.
- "resumo": resumo objetivo com medicamentos (e doses), resultados fora da referência e recomendações.
- "itens": organize o que for TEXTO da receita/consulta em 3 listas (use [] quando não houver nada):
  * "medicamentos": um item por medicamento/produto PRESCRITO com posologia: "nome", "dose" (ex.: "6 mg", "1 mL em cada orelha"), "via" (oral, otológica, tópica...), "fases" (use mais de uma fase quando o esquema muda, ex.: "a cada 12 h por 7 dias, depois a cada 4 dias até a reavaliação"). Cada fase é {"frequencia": texto, "intervalo_horas": número (12, 24, 48, 72, 96...), "duracao_dias": número, ou null para "uso contínuo", "até o retorno/reavaliação" ou "até novas recomendações"}. "condicional": a condição para iniciar, se houver (ex.: "Iniciar após visita à Dra. Amanda"), senão "". "observacao": texto curto ou "".
  * "achados": resultados NÃO tabelados (citologia, exame físico) com contagem: {"exame", "estrutura" (ex.: "Leveduras"), "quantidade": número ou null, "unidade" (ex.: "por campo"), "comparador": "até", "<", ">" ou "", "descricao": texto livre quando não houver número (ex.: "quantidade discreta")}.
  * "retornos": prazos e orientações futuras, contados a partir da data do documento: {"descricao": "Retornar para reavaliação", "prazo_min_dias": 21, "prazo_max_dias": 28} (use o mesmo número nos dois quando o prazo for único).
- Medicamentos e suplementos citados apenas como "manter o uso" (sem dose/frequência) NÃO entram em "medicamentos": cite-os só no "resumo".

Formato:
{"data": "AAAA-MM-DD", "medico": "Nome do Médico ou Clínica", "tipo_documento": "Exame", "resumo": "...", "parametros": {"Hemoglobina": {"valor": 14.2, "unidade": "g/dL", "ref_min": 12.0, "ref_max": 18.0}}, "itens": {"medicamentos": [{"nome": "Deflazacorte", "dose": "6 mg", "via": "oral", "fases": [{"frequencia": "a cada 48 horas", "intervalo_horas": 48, "duracao_dias": 10}, {"frequencia": "a cada 3 dias", "intervalo_horas": 72, "duracao_dias": 15}], "condicional": "", "observacao": ""}], "achados": [{"exame": "Citologia otológica", "estrutura": "Leveduras", "quantidade": 15, "unidade": "por campo", "comparador": "até", "descricao": ""}], "retornos": [{"descricao": "Repetir exames de sangue", "prazo_min_dias": 15, "prazo_max_dias": 15}]}}
"""

def montar_prompt_exame(texto=None):
    """texto=None: a IA recebe a imagem anexa; texto=str: a IA recebe o texto extraído (PDF/OCR)."""
    if texto is None:
        origem = ("O documento está na IMAGEM anexa. Leia a imagem diretamente, linha por linha, "
                  "olhando também o cabeçalho (data da coleta, clínica/médico) e o rodapé.")
    else:
        origem = ("TEXTO EXTRAÍDO do documento (via PDF/OCR; as colunas podem vir embaralhadas, "
                  "então use o contexto de cada linha):\n" + texto)
    return PROMPT_EXTRACAO_EXAME.replace("<<ORIGEM>>", origem)

PROMPT_ROTULO = """Aja como um nutrólogo veterinário. Leia esta imagem do rótulo de uma ração para pets, com atenção ao quadro "NÍVEIS DE GARANTIA" (também chamado "COMPOSIÇÃO GARANTIDA" ou "GUARANTEED ANALYSIS").
Retorne EXCLUSIVAMENTE um JSON com esta estrutura:
{
  "marca": "Nome da marca ou linha (ex: Royal Canin Renal)",
  "tipo": "Seca ou Húmida",
  "proteina_bruta_percentual": 0.0,
  "extrato_etereo_percentual": 0.0,
  "fosforo_percentual": 0.0,
  "sodio_percentual": 0.0,
  "calcio_percentual": 0.0,
  "ingredientes_principais": "Lista curta dos 3 primeiros ingredientes",
  "indicacao": "Se houver (ex: Filhotes, Renal, Obesidade)",
  "trechos_lidos": {
    "proteina_bruta_percentual": "linha exata do rótulo de onde veio o número, ou null",
    "extrato_etereo_percentual": "linha exata do rótulo, ou null",
    "fosforo_percentual": "linha exata do rótulo, ou null",
    "sodio_percentual": "linha exata do rótulo, ou null",
    "calcio_percentual": "linha exata do rótulo, ou null"
  }
}
Regras:
- Leia cada linha pelo NOME do nutriente e não confunda: Proteína Bruta não é Matéria Mineral/Cinzas nem Fibra Bruta; Extrato Etéreo (também "gordura bruta", "matéria graxa", "EE" ou "extrato etéreo em hidrólise ácida") não é Umidade.
- Use os valores dos Níveis de Garantia como estão impressos. Se o mesmo nutriente tiver mínimo e máximo, use o MÍNIMO.
- Se o rótulo trouxer g/kg ou mg/kg, converta para % (10 g/kg = 1 %; 1000 mg/kg = 0,1 %).
- Se a imagem não for de um rótulo, se o quadro de garantia não estiver visível/legível, ou se algum valor NÃO estiver impresso, use null (nunca 0.0) para números e "Não identificado" para textos. Nunca estime nem invente.
- Em "trechos_lidos", copie literalmente a linha do rótulo usada para cada número (ou null)."""

DIETA_VAZIA = {"marca": "", "tipo": "Seca", "proteina_bruta_percentual": 0.0, "extrato_etereo_percentual": 0.0,
               "fosforo_percentual": 0.0, "sodio_percentual": 0.0, "calcio_percentual": 0.0,
               "ingredientes_principais": "", "indicacao": ""}

# ==========================================
# LEITURA DA FOTO DO EXAME (imagem direto na IA; OCR só como reserva)
# ==========================================
def _ler_exame_por_visao(imagem):
    """O Gemini enxerga a tabela inteira (colunas, linhas, referências) — muito mais confiável do que
    o OCR, que embaralha colunas e é a principal causa de valores trocados."""
    resp = _gemini_generate([montar_prompt_exame(None), _foto_para_part(imagem)],
                            types.GenerateContentConfig(response_mime_type="application/json"))
    return _carregar_json(resp.text)

def ler_exame_com_ia(arquivo, imagem, usar_visao=True):
    """Foto -> dict com data, médico, tipo, resumo e parâmetros já padronizados.
    Ordem: 1) visão do Gemini (fotos)  2) OCR local + IA de texto (reserva; também usado em PDFs)."""
    avisos, dados, origem = [], None, ""
    eh_pdf = arquivo.type == "application/pdf"

    if eh_pdf and usar_visao:
        try:
            conteudo = arquivo.getvalue()
            if len(conteudo) > 15_000_000:
                raise ValueError("PDF grande demais para leitura direta")
            resp = _gemini_generate([montar_prompt_exame(None).replace("na IMAGEM anexa. Leia a imagem", "no PDF anexo. Leia todas as páginas"),
                                     types.Part.from_bytes(data=conteudo, mime_type="application/pdf")],
                                    types.GenerateContentConfig(response_mime_type="application/json"))
            dados = _carregar_json(resp.text)
            origem = "PDF lido diretamente pela IA"
        except Exception as e:
            avisos.append(f"A leitura direta do PDF falhou ({str(e)[:120]}); usei a extração de texto, "
                          "que é menos precisa com tabelas.")
            dados = None

    if not eh_pdf and usar_visao and imagem is not None:
        try:
            dados = _ler_exame_por_visao(imagem)
            origem = "imagem lida diretamente pela IA (visão)"
        except Exception as e:
            avisos.append(f"A leitura direta da imagem falhou ({str(e)[:120]}); usei OCR local + IA de texto, "
                          "que é menos preciso com tabelas.")
            dados = None

    if dados is None:
        texto = extrair_texto_pdf(arquivo) if eh_pdf else extrair_texto_imagem(imagem)
        if not texto.strip():
            raise ValueError("Não foi possível extrair nenhum texto legível desse arquivo.")
        dados = executar_ia_com_fallback(montar_prompt_exame(texto[:15000]), json_mode=True, usar_cache=False)
        origem = "texto do PDF + IA" if eh_pdf else "OCR local + IA de texto"

    if not isinstance(dados, dict):
        raise ValueError("A IA devolveu um formato inesperado. Tente novamente.")
    # Mantém a resposta bruta para que a interface possa mostrar e resolver
    # colisões como HGB + Hemoglobina antes de qualquer gravação.
    dados["_parametros_brutos"] = copy.deepcopy(dados.get("parametros", {}))
    dados["_duplicidades_parametros"] = detectar_duplicidades_parametros(dados["_parametros_brutos"])
    dados["parametros"] = normalizar_parametros(dados.get("parametros", {}))
    dados["itens"] = normalizar_itens(dados.get("itens"))
    dados["_origem"], dados["_avisos"] = origem, avisos
    return dados

# ==========================================
# INICIALIZAÇÃO DE ESTADO E PÁGINA
# ==========================================
if "dados_ia" not in st.session_state:
    st.session_state.dados_ia = None

if "resumo_consultas" not in st.session_state:
    st.session_state.resumo_consultas = None

# ==========================================
# ÁREA DO ADMINISTRADOR (RELATÓRIO DE DEBUG)
# ==========================================
# Para ativar, crie nos Secrets:  ADMIN_PASSWORD = "uma-senha-forte"
# Sem essa chave a área de administrador nem aparece no app.
def _admin_configurado():
    return bool(str(st.secrets.get("ADMIN_PASSWORD", "")).strip())

def _senha_admin_correta(tentativa):
    esperado = str(st.secrets.get("ADMIN_PASSWORD", ""))
    return bool(esperado) and hmac.compare_digest(str(tentativa).encode("utf-8"), esperado.encode("utf-8"))

def _txt(v):
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()

def analisar_historico_debug(df_banco, df_cache=None, especie="cao", limite_linhas=1000):
    """Compara o que está no banco com o que o app/dashboard realmente enxerga e aponta problemas."""
    n_banco = 0 if df_banco is None else len(df_banco)
    n_cache = 0 if df_cache is None else len(df_cache)
    rel = {"totais": {"banco": n_banco, "cache": n_cache, "pacientes": 0, "com_peso": 0, "com_problema": 0},
           "alertas": [], "pacientes": [], "registros": [], "graficos": [], "pesos": [], "colunas": [],
           "nomes_padronizados": [], "ignorados": []}
    if not n_banco:
        rel["alertas"].append("O banco não devolveu nenhum registro.")
        return rel

    df = df_banco.copy()
    rel["colunas"] = [str(c) for c in df.columns]
    faltando = {"id", "paciente", "data", "medico", "tipo_documento", "resumo", "parametros"} - set(df.columns)
    if faltando:
        rel["alertas"].append(f"Colunas ausentes na tabela historico: {', '.join(sorted(faltando))}.")
    if "itens" not in df.columns:
        rel["alertas"].append("A tabela historico ainda não tem a coluna `itens` (tratamento estruturado das receitas). "
                              "No SQL Editor do Supabase rode: " + SQL_COLUNA_ITENS)
    if df_cache is not None and "id" in df.columns and "id" in df_cache.columns:
        ids_b, ids_c = {_txt(i) for i in df["id"]}, {_txt(i) for i in df_cache["id"]}
        if ids_b - ids_c:
            rel["alertas"].append(f"{len(ids_b - ids_c)} registro(s) estão no banco mas não no cache do app "
                                  "(o dashboard só os verá após “🔄 Atualizar dados”).")
        if ids_c - ids_b:
            rel["alertas"].append(f"{len(ids_c - ids_b)} registro(s) estão no cache do app mas não existem mais no banco.")

    df["_pac"] = df["paciente"].map(_txt) if "paciente" in df.columns else ""
    ocorrencias, grafias, registros, pesos = {}, {}, [], []
    nomes_map, ignorados_map = {}, {}
    for _, r in df.iterrows():
        paciente, tipo = r["_pac"], _txt(r.get("tipo_documento"))
        bruto = r.get("parametros")
        dict_bruto = _como_dict(bruto)
        validos, descartados, ignorados_reg = {}, [], []
        for k, v in dict_bruto.items():
            val = extrair_valor_param(v, k)[0]
            if val is None:
                descartados.append(str(k))
                continue
            nome_pad = normalizar_nome_parametro(k)
            motivo_ig = motivo_parametro_ignorado(nome_pad, tipo)
            if motivo_ig:
                ignorados_reg.append(nome_pad)
                ignorados_map[(nome_pad, motivo_ig)] = ignorados_map.get((nome_pad, motivo_ig), 0) + 1
                continue
            validos[nome_pad] = val
            if str(k) != nome_pad:
                nomes_map[(str(k), nome_pad)] = nomes_map.get((str(k), nome_pad), 0) + 1
        data = parse_data(r.get("data"))
        ilegivel = isinstance(bruto, str) and bruto.strip() not in ("", "{}", "[]") and not dict_bruto
        ignorado = bool(re.search(r"nutri|lembrete|medicament|faixa personalizada|exame solicitado", tipo, re.I))
        if ignorado:
            motivo = f"tipo “{tipo}” não entra nos gráficos de exames"
        elif data is None:
            motivo = "data ilegível"
        elif ilegivel:
            motivo = "parâmetros em JSON inválido"
        elif not validos and ignorados_reg:
            motivo = "só tinha valores de receita/idade (ignorados)"
        elif not validos:
            motivo = "sem parâmetros numéricos"
        else:
            motivo = ""
        entra = not motivo
        problema = (data is None) or ilegivel or bool(descartados) or (
            not ignorado and "exame" in tipo.lower() and not validos)
        registros.append({
            "id": _txt(r.get("id")), "paciente": paciente,
            "data": formatar_data_br(r.get("data")), "data_iso": data.isoformat() if data else "",
            "tipo": tipo, "medico": _txt(r.get("medico")),
            "n_validos": len(validos), "parametros": ", ".join(validos.keys()),
            "n_descartados": len(descartados), "descartados": ", ".join(descartados),
            "ignorados": ", ".join(ignorados_reg),
            "n_itens": sum(len(v) if isinstance(v, list) else 1 for v in normalizar_itens(r.get("itens")).values()),
            "tem_peso": "Peso" in validos, "entra_nos_graficos": entra, "motivo": motivo, "problema": problema,
        })
        if "Peso" in validos:
            pesos.append({"paciente": paciente, "data": formatar_data_br(r.get("data")),
                          "data_iso": data.isoformat() if data else "", "peso_kg": float(validos["Peso"])})
        if entra:
            for nome in validos:
                ocorrencias.setdefault((paciente, data.isoformat(), nome), []).append(_txt(r.get("id")))
        grafias.setdefault(_chave(paciente), set()).add(paciente)

    registros.sort(key=lambda x: x["data_iso"], reverse=True)
    pesos.sort(key=lambda x: x["data_iso"], reverse=True)
    rel["registros"], rel["pesos"] = registros, pesos
    rel["nomes_padronizados"] = [{"bruto": b, "padrao": pd_, "vezes": n}
                                 for (b, pd_), n in sorted(nomes_map.items(), key=lambda kv: kv[0][1])]
    rel["ignorados"] = [{"parametro": n, "motivo": m, "vezes": v} for (n, m), v in sorted(ignorados_map.items())]

    n_data = sum(1 for x in registros if x["motivo"] == "data ilegível")
    n_desc = sum(1 for x in registros if x["n_descartados"])
    n_sem = sum(1 for x in registros if x["problema"] and x["motivo"] == "sem parâmetros numéricos")
    n_json = sum(1 for x in registros if x["motivo"] == "parâmetros em JSON inválido")
    n_sem_pac = sum(1 for x in registros if not x["paciente"])
    if n_data: rel["alertas"].append(f"{n_data} registro(s) com data ilegível (não aparecem em gráficos nem relatórios).")
    if n_json: rel["alertas"].append(f"{n_json} registro(s) com parâmetros em JSON inválido.")
    if n_desc: rel["alertas"].append(f"{n_desc} registro(s) têm parâmetros sem valor numérico, que foram descartados.")
    if n_sem: rel["alertas"].append(f"{n_sem} registro(s) do tipo Exame estão sem nenhum parâmetro numérico.")
    if n_sem_pac: rel["alertas"].append(f"{n_sem_pac} registro(s) sem nome de paciente.")
    for nomes in grafias.values():
        if len(nomes) > 1:
            rel["alertas"].append("O mesmo paciente aparece com grafias diferentes: "
                                  f"{', '.join(sorted(repr(n) for n in nomes))}. Para o app são pacientes distintos.")
    grupos_dup = {}
    for (pac, dt, nome), ids in ocorrencias.items():
        if len(ids) > 1:
            grupos_dup.setdefault((pac, dt, tuple(ids)), []).append(nome)
    for (pac, dt, ids), nomes in list(grupos_dup.items())[:6]:
        rel["alertas"].append(f"{pac}, {formatar_data_br(dt)}: {', '.join(sorted(nomes))} aparecem nos registros "
                              f"{', '.join(ids)} (mesma data). Valores idênticos já são unidos nos gráficos, mas valores diferentes "
                              "aparecem como medições separadas; se for o mesmo documento salvo mais de uma vez, "
                              "use 'Verificar registos duplicados' em Histórico.")
    if len(grupos_dup) > 6:
        rel["alertas"].append(f"... e mais {len(grupos_dup) - 6} grupo(s) de medições repetidas na mesma data.")

    for pac in sorted({x["paciente"] for x in registros if x["paciente"]}):
        regs_p = [x for x in registros if x["paciente"] == pac]
        df_ex = montar_df_exames(df[df["_pac"] == pac], especie)
        for p, g in df_ex.groupby("parametro"):
            g = g.sort_values("data")
            rel["graficos"].append({"paciente": pac, "grupo": str(g["grupo"].iloc[-1]), "parametro": p,
                                    "pontos": int(len(g)),
                                    "primeira": g["data"].iloc[0].strftime(FORMATO_DATA_BR),
                                    "ultima": g["data"].iloc[-1].strftime(FORMATO_DATA_BR),
                                    "ultimo_valor": float(g["valor"].iloc[-1]),
                                    "unidade": str(g["unidade"].iloc[-1] or "")})
        pesos_p = [x for x in pesos if x["paciente"] == pac]
        rel["pacientes"].append({
            "paciente": pac, "registros": len(regs_p), "ultimo_registro": regs_p[0]["data"],
            "parametros_nos_graficos": int(df_ex["parametro"].nunique()) if not df_ex.empty else 0,
            "registros_com_peso": len(pesos_p)})
        validos_p = [x for x in regs_p if x["data_iso"] and not re.search(r"nutri|lembrete|medicament|faixa personalizada", x["tipo"], re.I)]
        if pesos_p and validos_p and not validos_p[0]["tem_peso"]:
            rel["alertas"].append(
                f"O registro mais recente de {pac} ({validos_p[0]['data']}, {validos_p[0]['tipo']}) não traz peso; "
                f"o último peso salvo é de {pesos_p[0]['data']} ({pesos_p[0]['peso_kg']:g} kg).")

    rel["totais"].update({"pacientes": len(rel["pacientes"]), "com_peso": len(pesos),
                          "com_problema": sum(1 for x in registros if x["problema"])})
    return rel

def gerar_relatorio_debug(especie="cao"):
    """Lê o Supabase direto (sem cache), compara com o cache do app e junta dados de configuração."""
    try:
        linhas_banco = _ler_tabela_historico()
        df_banco = pd.DataFrame(linhas_banco) if linhas_banco else pd.DataFrame()
    except Exception as e:
        return {"erro": f"Falha ao ler o banco: {e}"}
    try:
        df_cache = _buscar_historico()
    except Exception:
        df_cache = None
    rel = analisar_historico_debug(df_banco, df_cache, especie)
    rel["gerado_em"] = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3))).strftime("%d/%m/%Y %H:%M:%S")
    rel["config"] = {                                   # só "sim/não": nenhuma chave secreta é exibida
        "Chave Gemini configurada": "GEMINI_API_KEY" in st.secrets,
        "Chave Groq configurada": "GROQ_API_KEY" in st.secrets,
        "E-mail NCBI configurado (opcional)": bool(str(st.secrets.get("NCBI_EMAIL", "")).strip()),
        "Chave NCBI configurada (opcional)": bool(str(st.secrets.get("NCBI_API_KEY", "")).strip()),
        "Pesquisa bibliográfica": "Europe PMC com fallback PubMed (NCBI E-utilities)",
        "Modelo Gemini": _modelo_gemini(),
        "Modelo Groq": str(st.secrets.get("GROQ_MODEL", "openai/gpt-oss-120b")),
        "Espécie usada nas referências": especie,
        "Leitura do banco": f"em páginas de {TAMANHO_PAGINA} registros (sem limite de total)",
    }
    rel["ultima_leitura_ia"] = st.session_state.get("dados_ia")
    return rel

def mostrar_painel_debug(especie="cao"):
    with st.container(border=True):
        st.markdown("### 🐞 Relatório de debug (administrador)")
        c1, c2 = st.columns(2)
        atualizar = c1.button("🔄 Atualizar relatório", use_container_width=True, key="dbg_atualizar")
        if c2.button("✖️ Fechar", use_container_width=True, key="dbg_fechar"):
            st.session_state.debug_aberto = False
            st.rerun()
        if atualizar or "debug_rel" not in st.session_state:
            with st.spinner("Lendo o banco de dados..."):
                st.session_state.debug_rel = gerar_relatorio_debug(especie)
        rel = st.session_state.debug_rel
        if rel.get("erro"):
            st.error(rel["erro"])
            return

        st.caption(f"Gerado em {rel['gerado_em']} (Brasília) · lido direto do Supabase, sem cache.")
        t = rel["totais"]
        a1, a2 = st.columns(2)
        a1.metric("Registros no banco", t["banco"])
        a2.metric("Registros no cache do app", t["cache"])
        b1, b2 = st.columns(2)
        b1.metric("Registros com peso", t["com_peso"])
        b2.metric("Registros com problema", t["com_problema"])

        if rel["alertas"]:
            for aviso in rel["alertas"]:
                st.warning(aviso)
        else:
            st.success("Nenhum problema detectado nos dados salvos.")

        if rel["pacientes"]:
            st.markdown("**🐶 Pacientes**")
            st.dataframe(pd.DataFrame(rel["pacientes"]).rename(columns={
                "paciente": "Paciente", "registros": "Registros", "ultimo_registro": "Último registro",
                "parametros_nos_graficos": "Parâmetros nos gráficos", "registros_com_peso": "Registros com peso"}),
                hide_index=True, use_container_width=True)

        filtro = st.selectbox("Filtrar por paciente", ["Todos"] + [p["paciente"] for p in rel["pacientes"]], key="dbg_pac")
        so_problemas = st.checkbox("Mostrar só registros com problema", key="dbg_so_problemas")
        sel = lambda lista: [x for x in lista if filtro == "Todos" or x["paciente"] == filtro]

        regs = [x for x in sel(rel["registros"]) if x["problema"] or not so_problemas]
        st.markdown(f"**📄 Registros salvos ({len(regs)})**")
        if regs:
            dfr = pd.DataFrame(regs)
            for c in ("tem_peso", "entra_nos_graficos", "problema"):
                dfr[c] = dfr[c].map(lambda v: "✅" if v else "—")
            st.dataframe(dfr[["data", "paciente", "tipo", "medico", "n_validos", "parametros", "descartados", "ignorados", "n_itens",
                              "tem_peso", "entra_nos_graficos", "motivo", "problema", "id"]].rename(columns={
                "ignorados": "Ignorados", "n_itens": "Itens (receita)",
                "data": "Data", "paciente": "Paciente", "tipo": "Tipo", "medico": "Médico",
                "n_validos": "Nº parâm.", "parametros": "Parâmetros", "descartados": "Descartados",
                "tem_peso": "Tem peso?", "entra_nos_graficos": "Entra nos gráficos?", "motivo": "Motivo",
                "problema": "Problema?", "id": "ID"}), hide_index=True, use_container_width=True)
        else:
            st.caption("Nenhum registro para este filtro.")

        with st.expander("📈 O que o Dashboard enxerga (parâmetros por paciente)"):
            graf = sel(rel["graficos"])
            if graf:
                st.dataframe(pd.DataFrame(graf).rename(columns={
                    "paciente": "Paciente", "grupo": "Grupo", "parametro": "Parâmetro", "pontos": "Pontos", "primeira": "Primeira data",
                    "ultima": "Última data", "ultimo_valor": "Último valor", "unidade": "Unidade"}),
                    hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum parâmetro numérico chega ao Dashboard para este filtro.")
        with st.expander("🏷️ Nomes padronizados (como estavam salvos → como aparecem)"):
            if rel.get("nomes_padronizados"):
                st.dataframe(pd.DataFrame(rel["nomes_padronizados"]).rename(columns={
                    "bruto": "Nome salvo", "padrao": "Nome no app", "vezes": "Ocorrências"}),
                    hide_index=True, use_container_width=True)
            else:
                st.caption("Todos os nomes salvos já estão no padrão.")
        with st.expander("🚫 Parâmetros ignorados nos gráficos (doses, idade etc.)"):
            if rel.get("ignorados"):
                st.dataframe(pd.DataFrame(rel["ignorados"]).rename(columns={
                    "parametro": "Parâmetro", "motivo": "Motivo", "vezes": "Ocorrências"}),
                    hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum parâmetro foi ignorado.")
        with st.expander("⚖️ Pesos salvos"):
            ps = sel(rel["pesos"])
            if ps:
                st.dataframe(pd.DataFrame(ps)[["paciente", "data", "peso_kg"]].rename(columns={
                    "paciente": "Paciente", "data": "Data", "peso_kg": "Peso (kg)"}),
                    hide_index=True, use_container_width=True)
            else:
                st.caption("Nenhum peso salvo para este filtro.")
        with st.expander("⚙️ Configuração (sem expor chaves)"):
            st.json(rel["config"])
            st.caption("Colunas da tabela historico: " + ", ".join(rel["colunas"]))
        with st.expander("🧠 Última leitura da IA nesta sessão"):
            if rel.get("ultima_leitura_ia"):
                st.json(json.loads(json.dumps(rel["ultima_leitura_ia"], default=str)))
            else:
                st.caption("Nenhuma leitura pendente. O conteúdo é limpo depois que o registro é guardado.")

        st.download_button("⬇️ Baixar relatório (JSON)", data=json.dumps(rel, ensure_ascii=False, indent=2, default=str),
                           file_name="relatorio_debug.json", mime="application/json", use_container_width=True)

# ==========================================
# BARRA LATERAL (PERFIL)
# ==========================================
# Proteção opcional: crie APP_PASSWORD nos Secrets para exigir senha (sem ela, nada muda).
_senha_app = str(st.secrets.get("APP_PASSWORD", ""))
if _senha_app and not st.session_state.get("app_liberado"):
    st.title("🐾 Relatório do Pet")
    with st.form("form_acesso"):
        _digitada = st.text_input("Senha de acesso", type="password")
        if st.form_submit_button("Entrar", use_container_width=True):
            if hmac.compare_digest(_digitada.encode("utf-8"), _senha_app.encode("utf-8")):
                st.session_state.app_liberado = True
                st.rerun()
            else:
                time.sleep(1.5)
                st.error("Senha incorreta.")
    st.stop()

with st.sidebar:
    st.title("🐾 Perfil do Pet")
    nome_perfil = st.text_input("Nome do Paciente", value="Mike", key="nome_perfil").strip() or "Mike"

    configurar_catalogo_parametros(carregar_catalogo_parametros(nome_perfil))
    perfil_dados = carregar_perfil(nome_perfil)
    raca_atual = perfil_dados.get("raca", "")
    raca_input = st.text_input("🐕 Espécie / Raça", value=raca_atual, placeholder="Ex: Cão - Golden Retriever",
                               key=f"raca_{nome_perfil}")
    st.markdown("---")
    foto_b64 = perfil_dados.get("foto_base64")
    data_nasc_str = perfil_dados.get("data_nascimento")

    data_nasc_val = parse_data(data_nasc_str)

    if foto_b64:
        st.markdown(
            f'<div style="display: flex; justify-content: center;">'
            f'<img src="data:image/jpeg;base64,{foto_b64}" style="width:180px; height:180px; border-radius:50%; object-fit:cover; border: 3px solid #f0f2f6;">'
            f'</div><br>',
            unsafe_allow_html=True
        )
    else:
        st.info("Nenhuma foto de perfil cadastrada. Envie uma abaixo!")

    data_nasc_input = st.date_input("🎂 Data de Nascimento", value=data_nasc_val, format="DD/MM/YYYY",
                                    min_value=datetime.date(1990, 1, 1), max_value=_hoje_br(),
                                    key=f"data_nasc_{nome_perfil}")

    if data_nasc_input and data_nasc_input <= _hoje_br():
        idade_formatada = calcular_idade(data_nasc_input)
        st.info(f"🎈 **Idade Atual:** {idade_formatada}")

    nova_foto = st.file_uploader("Alterar foto de perfil", type=["jpg", "jpeg", "png"], key=f"foto_{nome_perfil}")

    if st.button("💾 Salvar Perfil", use_container_width=True):
        img_b64 = foto_b64
        if nova_foto:
            img = Image.open(nova_foto)
            img.thumbnail((400, 400))
            img_b64 = image_to_base64(img)

        if salvar_perfil(nome_perfil, img_b64, data_nasc_input, raca_input):
            st.success("Perfil atualizado com sucesso!")
            st.rerun()

with st.sidebar:
    st.markdown("---")
    if st.button("🔄 Atualizar dados", use_container_width=True,
                 help="Os dados do Supabase ficam em cache por alguns minutos para o app ficar mais rápido."):
        _buscar_historico.clear()
        _buscar_perfil.clear()
        st.rerun()

with st.sidebar:
    if _admin_configurado():
        st.markdown("---")
        with st.expander("🔧 Administrador", expanded=bool(st.session_state.get("admin_ok"))):
            if not st.session_state.get("admin_ok"):
                tentativas = st.session_state.get("admin_tentativas", 0)
                if tentativas >= 5:
                    st.error("Muitas tentativas. Recarregue a página para tentar de novo.")
                else:
                    senha_admin = st.text_input("Senha de administrador", type="password", key="admin_senha")
                    if st.button("Entrar", key="admin_entrar", use_container_width=True):
                        if _senha_admin_correta(senha_admin):
                            st.session_state.admin_ok = True
                            st.session_state.admin_tentativas = 0
                            st.rerun()
                        else:
                            st.session_state.admin_tentativas = tentativas + 1
                            st.error("Senha incorreta.")
            else:
                aberto = st.session_state.get("debug_aberto", False)
                if st.button("🙈 Ocultar relatório de debug" if aberto else "🐞 Mostrar relatório de debug",
                             key="admin_toggle_debug", use_container_width=True):
                    st.session_state.debug_aberto = not aberto
                    st.rerun()
                if st.button("🚪 Sair do modo administrador", key="admin_sair", use_container_width=True):
                    for k in ("admin_ok", "debug_aberto", "debug_rel", "admin_tentativas"):
                        st.session_state.pop(k, None)
                    st.rerun()

with st.sidebar:
    st.caption(f"Versão {VERSAO_APP}")

# ==========================================
# CONTEÚDO PRINCIPAL
# ==========================================
col_titulo, col_logo = st.columns([4, 1])
with col_titulo:
    st.title(f"🐶 Relatório do {nome_perfil}")
    st.markdown("*O diário inteligente de saúde do seu pet.*")

tem_gemini = "GEMINI_API_KEY" in st.secrets
tem_groq = "GROQ_API_KEY" in st.secrets

if not (tem_gemini or tem_groq):
    st.error("⚠️️ Nenhuma chave de IA (GEMINI_API_KEY ou GROQ_API_KEY) foi encontrada nos Secrets.")

if st.session_state.get("admin_ok") and st.session_state.get("debug_aberto"):
    mostrar_painel_debug(detectar_especie(raca_input))


# ==============================================================================
# MÓDULO CLÍNICO INTEGRADO:
# 1) Comportamento, Ocorrências e Álbum de Mídia (Supabase Storage)
# 2) Motor Local Determinístico (Exames + Comportamento + Dieta + Medicamentos)
# 3) Agente de IA + Literatura Científica + Aba Exames a Solicitar
# ==============================================================================
TIPO_COMPORTAMENTO = "Comportamento"
TIPO_EXAME_SOLICITADO = "Exame solicitado"

TAGS_COMPORTAMENTO = [
    "Sonolência / Prostração",
    "Respiração apressada / Ofegante",
    "Tosse / Engasgo",
    "Vômito / Regurgitação",
    "Diarreia / Fezes moles",
    "Sede excessiva (polidipsia)",
    "Urina alterada / Dificuldade para urinar",
    "Perda de apetite",
    "Dor / Mancando",
    "Coceira / Lesão de pele",
    "Secreção ocular / otológica",
    "Tremor / Convulsão",
    "Agitação / Desorientação",
    "Outro",
]

TERMOS_SINTOMAS_EN = {
    "Sonolência / Prostração": "lethargy OR depression OR weakness",
    "Respiração apressada / Ofegante": "tachypnea OR dyspnea OR panting",
    "Tosse / Engasgo": "cough OR coughing OR gagging",
    "Vômito / Regurgitação": "vomiting OR emesis OR regurgitation",
    "Diarreia / Fezes moles": "diarrhea OR enteropathy",
    "Sede excessiva (polidipsia)": "polydipsia OR polyuria",
    "Urina alterada / Dificuldade para urinar": "dysuria OR hematuria OR pollakiuria",
    "Perda de apetite": "anorexia OR hyporexia OR inappetence",
    "Dor / Mancando": "lameness OR pain OR osteoarthritis",
    "Coceira / Lesão de pele": "pruritus OR dermatitis OR skin lesion",
    "Secreção ocular / otológica": "otitis OR conjunctivitis OR ocular discharge",
    "Tremor / Convulsão": "seizure OR tremor OR neurological",
    "Agitação / Desorientação": "disorientation OR restlessness OR cognitive",
}

STATUS_EXAME_SOLICITADO = ["Pendente", "Agendado", "Coletado", "Concluído"]
PRIORIDADES_EXAME = ["Alta", "Média", "Rotina"]

ESCORE_ENERGIA = {
    1: "1 - Muito prostrado / sonolento",
    2: "2 - Quieto / desanimado",
    3: "3 - Moderado",
    4: "4 - Bem disposto",
    5: "5 - Muito ativo / normal",
}
ESCORE_APETITE = {
    1: "1 - Recusou comida",
    2: "2 - Comeu muito pouco",
    3: "3 - Comeu metade",
    4: "4 - Comeu quase tudo",
    5: "5 - Apetite normal",
}
ESCORE_SEDE = {
    1: "1 - Quase não bebeu",
    2: "2 - Bebeu pouco",
    3: "3 - Sede normal",
    4: "4 - Bebeu mais que o habitual",
    5: "5 - Sede excessiva",
}


def _bucket_midia():
    """Retorna o nome do bucket de mídia configurado nos Secrets (padrão: eventos-midia)."""
    try:
        return str(st.secrets.get("SUPABASE_MEDIA_BUCKET", "eventos-midia")).strip() or "eventos-midia"
    except Exception:
        return "eventos-midia"


def _buckets_candidatos():
    """Gera variações comuns do nome do bucket caso o usuário tenha usado hífen, underline ou espaço."""
    b = _bucket_midia()
    cands = [b, b.replace("-", "_"), b.replace("_", "-"), "eventos-midia", "eventos_midia", "eventos midia"]
    unicos = []
    for x in cands:
        if x and x not in unicos:
            unicos.append(x)
    return unicos


def _slug_arquivo(texto):
    t = unicodedata.normalize("NFKD", str(texto or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", t).strip("_").lower() or "pet"


def _preparar_midia_upload(arquivo):
    """Comprime fotos para JPEG leve (~150 KB) ou valida vídeo curto até 15 MB."""
    nome_orig = str(getattr(arquivo, "name", "midia.jpg"))
    mime = str(getattr(arquivo, "type", "") or "").lower()
    raw = arquivo.getvalue()

    if mime.startswith("video/") or nome_orig.lower().endswith((".mp4", ".mov", ".webm")):
        if len(raw) > 15 * 1024 * 1024:
            raise ValueError(f"O vídeo '{nome_orig}' excede 15 MB. Envie um trecho curto (até ~15 segundos).")
        ext = nome_orig.rsplit(".", 1)[-1].lower() if "." in nome_orig else "mp4"
        return raw, mime or "video/mp4", ext, "video"

    img = ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
    img.thumbnail((1400, 1400), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue(), "image/jpeg", "jpg", "imagem"


def enviar_midias_storage(paciente, data_iso, arquivos, legendas=None):
    """Envia fotos/vídeos para o bucket do Supabase Storage e devolve metadados leves para salvar no banco."""
    legendas = legendas or []
    salvas, erros = [], []
    stamp = int(time.time())
    pac_slug = _slug_arquivo(paciente)
    buckets = _buckets_candidatos()
    bucket_ativo = buckets[0]

    for idx, arq in enumerate(arquivos or []):
        try:
            conteudo, mime, ext, tipo_midia = _preparar_midia_upload(arq)
            base_nome = _slug_arquivo(arq.name.rsplit(".", 1)[0])[:40]
            caminho = f"{pac_slug}/{data_iso}/{stamp}_{idx}_{base_nome}.{ext}"

            enviado = False
            ultimo_erro = ""
            ordem_teste = [bucket_ativo] + [b for b in buckets if b != bucket_ativo]
            for b_nome in ordem_teste:
                try:
                    supabase.storage.from_(b_nome).upload(
                        caminho,
                        conteudo,
                        file_options={"content-type": mime, "upsert": "true"},
                    )
                    bucket_ativo = b_nome
                    enviado = True
                    break
                except Exception as exc_up:
                    ultimo_erro = str(exc_up)
                    if "not found" not in ultimo_erro.lower() and "bucket" not in ultimo_erro.lower():
                        break

            if not enviado:
                raise RuntimeError(ultimo_erro or "Erro desconhecido no upload")

            legenda = legendas[idx].strip() if idx < len(legendas) and legendas[idx] else ""
            salvas.append({
                "path": caminho,
                "bucket": bucket_ativo,
                "tipo": tipo_midia,
                "mime": mime,
                "nome": arq.name,
                "legenda": legenda,
                "enviado_em": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3))).isoformat(timespec="seconds"),
            })
        except Exception as e:
            erros.append(f"{getattr(arq, 'name', 'arquivo')}: {str(e)[:200]}")
    return salvas, erros


def url_midia_storage(foto_meta, expiracao=3600):
    """Obtém URL assinada (compatível com bucket privado ou público), com fallback para URL pública."""
    if not isinstance(foto_meta, dict):
        return None
    bucket = foto_meta.get("bucket") or _bucket_midia()
    path = foto_meta.get("path")
    if not path:
        return None
    try:
        res = supabase.storage.from_(bucket).create_signed_url(path, expiracao)
        url = None
        if isinstance(res, dict):
            url = res.get("signedURL") or res.get("signedUrl") or (res.get("data") or {}).get("signedUrl")
        if url:
            if url.startswith("/"):
                return supabase_url.rstrip("/") + "/storage/v1" + url
            return url
    except Exception:
        pass
    try:
        res_pub = supabase.storage.from_(bucket).get_public_url(path)
        if isinstance(res_pub, str):
            return res_pub
        if isinstance(res_pub, dict):
            return res_pub.get("publicUrl") or res_pub.get("publicURL")
    except Exception:
        pass
    return None


def remover_midias_storage(fotos):
    """Remove os arquivos do Supabase Storage quando uma ocorrência é apagada."""
    por_bucket = {}
    for f in fotos or []:
        if isinstance(f, dict) and f.get("path"):
            por_bucket.setdefault(f.get("bucket") or _bucket_midia(), []).append(f["path"])
    for bucket, paths in por_bucket.items():
        try:
            supabase.storage.from_(bucket).remove(paths)
        except Exception:
            pass


def descrever_foto_evento_ia(imagem_pil, contexto_tutor=""):
    """Descrição objetiva e visual de uma foto de ocorrência (sem diagnosticar)."""
    prompt = (
        "Você é um assistente de triagem veterinária. Descreva de forma objetiva e concisa (até 4 frases) "
        "o que é visível nesta foto enviada pelo tutor de um pet (ex.: coloração, aspecto de pele/olho/secreção/vômito/fezes, "
        "postura aparente). NÃO dê diagnóstico definitivo e NÃO prescreva tratamentos. "
        "Se a foto estiver desfocada ou não mostrar achado claro, diga isso diretamente.\n"
        f"Contexto informado pelo tutor: {contexto_tutor or 'não informado'}."
    )
    resp = _gemini_generate([prompt, _foto_para_part(imagem_pil, lado_max=1600, qualidade=85)])
    return str(resp.text or "").strip()


def extrair_eventos_comportamento(df_hist_pac, dias=None):
    """Extrai ocorrências estruturadas da aba Comportamento."""
    if df_hist_pac is None or df_hist_pac.empty:
        return []
    limite = _hoje_br() - datetime.timedelta(days=dias) if dias else None
    eventos = []
    for _, r in df_hist_pac.iterrows():
        if _s(r.get("tipo_documento")).lower() != TIPO_COMPORTAMENTO.lower():
            continue
        dt = parse_data(r.get("data"))
        if not dt or (limite and dt < limite):
            continue
        itens = normalizar_itens(r.get("itens"))
        comp = itens.get("comportamento") if isinstance(itens.get("comportamento"), dict) else {}
        fotos = itens.get("fotos") if isinstance(itens.get("fotos"), list) else []
        params = _como_dict(r.get("parametros"))
        frr = extrair_valor_param(params.get("Frequência Respiratória"), "Frequência Respiratória")[0] if "Frequência Respiratória" in params else None
        temp = extrair_valor_param(params.get("Temperatura"), "Temperatura")[0] if "Temperatura" in params else None
        fc = extrair_valor_param(params.get("Frequência Cardíaca"), "Frequência Cardíaca")[0] if "Frequência Cardíaca" in params else None
        eventos.append({
            "id": r.get("id"),
            "data": dt,
            "hora": comp.get("hora", ""),
            "tags": comp.get("tags") or [],
            "intensidade": comp.get("intensidade", "Leve"),
            "duracao": comp.get("duracao", ""),
            "energia": comp.get("energia"),
            "apetite": comp.get("apetite"),
            "sede": comp.get("sede"),
            "escore_fecal": comp.get("escore_fecal", ""),
            "frr": frr,
            "temperatura": temp,
            "fc": fc,
            "descricao_visual_ia": comp.get("descricao_visual_ia", ""),
            "relato": comp.get("relato") or _s(r.get("resumo")),
            "fotos": fotos,
        })
    eventos.sort(key=lambda x: (x["data"], x["hora"]), reverse=True)
    return eventos


def extrair_dietas_estruturadas(df_hist_pac):
    """Extrai histórico nutricional da tabela historico."""
    if df_hist_pac is None or df_hist_pac.empty:
        return []
    dietas = []
    for _, r in df_hist_pac.iterrows():
        tipo = _s(r.get("tipo_documento"))
        if not re.search(r"nutri", tipo, re.I):
            continue
        dt = parse_data(r.get("data"))
        if not dt:
            continue
        resumo = _s(r.get("resumo"))
        m = re.match(r"\s*Ração:\s*(.+?)\s*\(([^)]+)\)", resumo)
        marca = m.group(1).strip() if m else resumo[:60]
        tipo_racao = m.group(2).strip() if m else ""
        nutrientes = {}
        for k, v in _como_dict(r.get("parametros")).items():
            val = extrair_valor_param(v, k)[0]
            if val is not None and val > 0:
                nutrientes[k] = round(float(val), 3)
        dietas.append({
            "id": r.get("id"),
            "inicio": dt,
            "marca": marca,
            "tipo": tipo_racao,
            "nutrientes": nutrientes,
            "resumo": resumo,
        })
    dietas.sort(key=lambda x: x["inicio"], reverse=True)
    return dietas


def extrair_exames_solicitados(df_hist_pac):
    """Lista os exames registrados na aba Exames a Solicitar."""
    if df_hist_pac is None or df_hist_pac.empty:
        return []
    saida = []
    for _, r in df_hist_pac.iterrows():
        if _s(r.get("tipo_documento")).lower() != TIPO_EXAME_SOLICITADO.lower():
            continue
        itens = normalizar_itens(r.get("itens"))
        sol = itens.get("exame_solicitado") if isinstance(itens.get("exame_solicitado"), dict) else {}
        saida.append({
            "id": r.get("id"),
            "row": r,
            "data": parse_data(r.get("data")) or _hoje_br(),
            "exame": sol.get("exame") or _s(r.get("resumo")),
            "motivo": sol.get("motivo", ""),
            "prioridade": sol.get("prioridade", "Média"),
            "preparo": sol.get("preparo", ""),
            "origem": sol.get("origem") or _s(r.get("medico")) or "Tutor / Consulta",
            "status": sol.get("status", "Pendente"),
            "prazo": parse_data(sol.get("prazo")),
        })
    ordem_status = {s_: i for i, s_ in enumerate(STATUS_EXAME_SOLICITADO)}
    ordem_prio = {p_: i for i, p_ in enumerate(PRIORIDADES_EXAME)}
    saida.sort(key=lambda x: (ordem_status.get(x["status"], 9), ordem_prio.get(x["prioridade"], 9), x["prazo"] or x["data"]))
    return saida


def salvar_exame_solicitado(paciente, exame, motivo="", prioridade="Média", preparo="", origem="Tutor", prazo=None, status="Pendente"):
    """Cria registro de exame solicitado evitando duplicidade ativa."""
    df_atual = carregar_historico()
    if not df_atual.empty and "paciente" in df_atual.columns:
        df_p = df_atual[df_atual["paciente"].astype(str).str.strip() == paciente]
        existentes = extrair_exames_solicitados(df_p)
        chave_novo = _chave(exame)
        if any(_chave(e["exame"]) == chave_novo and e["status"] in ("Pendente", "Agendado") for e in existentes):
            return False, "Este exame já está na lista de pendentes/agendados."

    prazo_iso = prazo.isoformat() if isinstance(prazo, datetime.date) else ""
    resumo = f"{exame.strip()} | Prioridade: {prioridade} | Status: {status}" + (f" | Motivo: {motivo.strip()}" if motivo.strip() else "")
    itens = {
        "exame_solicitado": {
            "exame": exame.strip(),
            "motivo": motivo.strip(),
            "prioridade": prioridade,
            "preparo": preparo.strip(),
            "origem": origem.strip(),
            "status": status,
            "prazo": prazo_iso,
        }
    }
    ok = salvar_registro(
        paciente,
        prazo_iso or _hoje_br().isoformat(),
        origem.strip() or "Solicitação de Exame",
        TIPO_EXAME_SOLICITADO,
        resumo,
        {},
        itens,
        forcar=True,
    )
    return ok, "" if ok else "Erro ao salvar no banco."


def avaliar_alertas_urgencia_evento(tags, intensidade, frr=None, energia=None, especie="cao"):
    """Regras determinísticas locais de alerta imediato (sem IA)."""
    alertas = []
    lim_frr = 30 if especie == "gato" else 35
    if frr is not None and frr >= lim_frr:
        alertas.append(f"Frequência respiratória em repouso elevada ({frr:g} mpm; atenção acima de {lim_frr} mpm).")
    if "Tremor / Convulsão" in tags:
        alertas.append("Episódio neurológico (tremor/convulsão) registrado.")
    if "Respiração apressada / Ofegante" in tags and intensidade == "Grave":
        alertas.append("Esforço/aceleração respiratória marcada como GRAVE.")
    if intensidade == "Grave" and (energia == 1 or "Sonolência / Prostração" in tags):
        alertas.append("Prostração/sonolência intensa registrada.")
    if "Urina alterada / Dificuldade para urinar" in tags and intensidade in ("Moderada", "Grave"):
        alertas.append("Dificuldade para urinar pode indicar obstrução urinária (emergência, especialmente em machos/gatos).")
    return alertas


def _sugerir_exames_por_regras(perfil_alterados, eventos_recentes, df_ex, especie):
    """Sugere exames complementares a discutir com o veterinário com base em lacunas objetivas dos dados."""
    hoje = _hoje_br()
    limite_90 = hoje - datetime.timedelta(days=90)

    def _medido_recentemente(padrao_regex):
        if df_ex is None or df_ex.empty:
            return False
        rec = df_ex[df_ex["data"].dt.date >= limite_90]
        return rec["parametro"].astype(str).str.contains(padrao_regex, case=False, regex=True).any()

    nomes_alt = {x["parametro"]: x for x in perfil_alterados}
    tags_rec = {t for ev in eventos_recentes for t in ev["tags"]}
    frr_max = max([ev["frr"] for ev in eventos_recentes if ev.get("frr") is not None], default=None)

    sugestoes = []
    # 1. Eixo renal / hipertensão
    renal_alt = [p for p in ("Creatinina", "Ureia", "SDMA", "Fósforo") if p in nomes_alt and nomes_alt[p]["situacao"] == "acima"]
    if renal_alt or "Sede excessiva (polidipsia)" in tags_rec:
        motivo_base = f"Alteração em {', '.join(renal_alt)}" if renal_alt else "Sede excessiva registrada em comportamento"
        if not _medido_recentemente(r"Proteína/Creatinina|UPC|Densidade Urinária"):
            sugestoes.append({
                "exame": "Urinálise completa + Relação Proteína/Creatinina Urinária (UPC)",
                "motivo": f"{motivo_base}; não há avaliação urinária recente (90 dias).",
                "prioridade": "Alta",
                "preparo": "Preferencialmente primeira urina da manhã ou coleta por cistocentese na clínica.",
            })
        if not _medido_recentemente(r"Pressão Arterial"):
            sugestoes.append({
                "exame": "Aferição seriada de Pressão Arterial Sistólica (Doppler/oscilométrico)",
                "motivo": f"{motivo_base}; hipertensão secundária precisa ser descartada.",
                "prioridade": "Alta",
                "preparo": "Aguardar 5–10 min em ambiente calmo antes das medições.",
            })
        if renal_alt and not _medido_recentemente(r"SDMA"):
            sugestoes.append({
                "exame": "SDMA e Eletrólitos (Sódio/Potássio/Fósforo)",
                "motivo": f"Acompanhamento complementar da função renal ({', '.join(renal_alt)}).",
                "prioridade": "Média",
                "preparo": "Jejum alimentar de 8h (água liberada).",
            })

    # 2. Eixo cardiorrespiratório
    if (frr_max is not None and frr_max >= (30 if especie == "gato" else 35)) or (
        {"Respiração apressada / Ofegante", "Tosse / Engasgo"} & tags_rec
    ):
        sugestoes.append({
            "exame": "Radiografia Torácica (3 projeções) e Ecocardiograma com Doppler",
            "motivo": "Sintomas respiratórios ou frequência respiratória em repouso elevada registrados pelo tutor.",
            "prioridade": "Alta",
            "preparo": "Sem preparo obrigatório; levar vídeos/registros da respiração em repouso.",
        })

    # 3. Eixo hepático / GI
    hep_alt = [p for p in ("ALT (TGP)", "Fosfatase Alcalina", "Bilirrubina Total") if p in nomes_alt and nomes_alt[p]["situacao"] == "acima"]
    if hep_alt or ({"Vômito / Regurgitação", "Diarreia / Fezes moles"} & tags_rec):
        sugestoes.append({
            "exame": "Ultrassonografia Abdominal + Lipase Pancreática Específica (cPL/fPL)",
            "motivo": (f"Alteração hepática ({', '.join(hep_alt)})" if hep_alt else "Sinais gastrointestinais recentes")
                      + "; ajuda a avaliar fígado, vesícula, pâncreas e trato GI.",
            "prioridade": "Média",
            "preparo": "Jejum alimentar de 8–12h (confirmar com a clínica, sobretudo se diabético/filhote).",
        })

    # 4. Eixo hematológico (anemia)
    anemia = [p for p in ("Hemácias", "Hemoglobina", "Hematócrito") if p in nomes_alt and nomes_alt[p]["situacao"] == "abaixo"]
    if anemia:
        sugestoes.append({
            "exame": "Contagem de Reticulócitos + Esfregaço Sanguíneo / Pesquisa de Hemoparasitas",
            "motivo": f"Redução em {', '.join(anemia)}; diferencia anemia regenerativa vs. não regenerativa.",
            "prioridade": "Alta",
            "preparo": "Coleta em tubo EDTA (mesma punção do hemograma).",
        })

    # 5. Eixo metabólico / endócrino
    if ("Glicose" in nomes_alt and nomes_alt["Glicose"]["situacao"] == "acima") or (
        "Sonolência / Prostração" in tags_rec and "Colesterol" in nomes_alt
    ):
        sugestoes.append({
            "exame": "Perfil Endócrino (Frutosamina / T4 total e TSH, conforme avaliação clínica)",
            "motivo": "Padrão metabólico/comportamental compatível com investigação endócrina.",
            "prioridade": "Média",
            "preparo": "Confirmar horário e jejum com o veterinário.",
        })

    unicos, vistos = [], set()
    for s_item in sugestoes:
        k = s_item["exame"].lower()
        if k not in vistos:
            vistos.add(k)
            unicos.append(s_item)
    return unicos


def construir_dossie_clinico_local(paciente, especie, df_ex, df_hist_pac, tend, meds_sel, params_sel):
    """Motor local determinístico (custo zero de IA): consolida exames, comportamento, dieta e medicamentos,
    calcula correlações temporais e gera um dossiê JSON compacto e anonimizado para o Agente de IA."""
    eventos = extrair_eventos_comportamento(df_hist_pac, dias=60)
    dietas = extrair_dietas_estruturadas(df_hist_pac)
    dieta_atual = dietas[0] if dietas else None

    # Correlação 1: Medicamento x Exame (antes e depois do início)
    cruz_med_exame = (
        cruzar_medicamentos_parametros(df_ex, meds_sel, [x["parametro"] for x in params_sel])
        if (df_ex is not None and not df_ex.empty and meds_sel and params_sel)
        else pd.DataFrame()
    )

    # Correlação 2: Medicamento x Sintomas comportamentais nos 21 dias seguintes
    cruz_med_sintoma = []
    for m in meds_sel:
        d_ini = m["_ini"].date()
        d_lim = d_ini + datetime.timedelta(days=21)
        rel_ev = [ev for ev in eventos if d_ini <= ev["data"] <= d_lim and ev["tags"]]
        if rel_ev:
            tags_pos = sorted({t for ev in rel_ev for t in ev["tags"]})
            cruz_med_sintoma.append({
                "Medicamento": f"{m['medicamento']} {m['dose']}".strip(),
                "Início": d_ini.strftime(FORMATO_DATA_BR),
                "Ocorrências nos 21 dias seguintes": ", ".join(tags_pos),
                "Nº de eventos": len(rel_ev),
            })

    # Correlação 3: Troca de dieta x Exames e Sintomas
    cruz_dieta = []
    if dieta_atual:
        d_dieta = dieta_atual["inicio"]
        ev_pos_dieta = [ev for ev in eventos if d_dieta <= ev["data"] <= d_dieta + datetime.timedelta(days=30) and ev["tags"]]
        if ev_pos_dieta:
            cruz_dieta.append(
                f"Após iniciar '{dieta_atual['marca']}' em {d_dieta.strftime(FORMATO_DATA_BR)}, "
                f"houve {len(ev_pos_dieta)} ocorrência(s) em até 30 dias: "
                + ", ".join(sorted({t for ev in ev_pos_dieta for t in ev["tags"]}))
            )
        if df_ex is not None and not df_ex.empty:
            ts_dieta = pd.Timestamp(d_dieta)
            for p_info in params_sel:
                p_nome = p_info["parametro"]
                g = df_ex[df_ex["parametro"] == p_nome].groupby("data")["valor"].median().sort_index()
                antes, depois = g[g.index < ts_dieta], g[g.index >= ts_dieta]
                if not antes.empty and not depois.empty:
                    va, vd = float(antes.iloc[-1]), float(depois.iloc[-1])
                    if va and abs((vd - va) / va) >= 0.10:
                        cruz_dieta.append(
                            f"{p_nome}: {va:g} (antes da dieta atual) → {vd:g} {p_info['unidade']} (depois da dieta atual)"
                        )

    # Alertas locais de urgência (últimos 14 dias)
    limite_14 = _hoje_br() - datetime.timedelta(days=14)
    alertas_urgencia = []
    for ev in eventos:
        if ev["data"] >= limite_14:
            for al in avaliar_alertas_urgencia_evento(ev["tags"], ev["intensidade"], ev["frr"], ev["energia"], especie):
                alertas_urgencia.append(f"{ev['data'].strftime(FORMATO_DATA_BR)}: {al}")

    # Resumo estatístico de comportamento
    contagem_tags = {}
    for ev in eventos:
        for t in ev["tags"]:
            contagem_tags[t] = contagem_tags.get(t, 0) + 1
    frrs = [ev["frr"] for ev in eventos if ev["frr"] is not None]
    energias = [ev["energia"] for ev in eventos if ev["energia"] is not None]
    apetites = [ev["apetite"] for ev in eventos if ev["apetite"] is not None]

    resumo_comp = {
        "janela_dias": 60,
        "total_ocorrencias": len(eventos),
        "sintomas_frequentes": sorted(contagem_tags.items(), key=lambda kv: -kv[1]),
        "frr_min_max_mpm": [min(frrs), max(frrs)] if frrs else None,
        "media_energia_1a5": round(sum(energias) / len(energias), 1) if energias else None,
        "media_apetite_1a5": round(sum(apetites) / len(apetites), 1) if apetites else None,
        "eventos_recentes": [
            {
                "data": ev["data"].strftime(FORMATO_DATA_BR),
                "tags": ev["tags"],
                "intensidade": ev["intensidade"],
                "frr_mpm": ev["frr"],
                "energia": ev["energia"],
                "apetite": ev["apetite"],
                "sede": ev["sede"],
                "relato": ev["relato"][:260],
                "descricao_foto": ev["descricao_visual_ia"][:220],
            }
            for ev in eventos[:8]
        ],
    }

    exames_regras = _sugerir_exames_por_regras(params_sel, eventos, df_ex, especie)

    perfil_raw = carregar_perfil(paciente)
    idade_txt = calcular_idade(parse_data(perfil_raw.get("data_nascimento"))) if isinstance(perfil_raw, dict) else ""
    peso_serie = df_ex[df_ex["parametro"] == "Peso"].sort_values("data") if (df_ex is not None and not df_ex.empty) else pd.DataFrame()
    peso_info = None
    if not peso_serie.empty:
        peso_info = {
            "atual_kg": float(peso_serie["valor"].iloc[-1]),
            "data": peso_serie["data"].iloc[-1].strftime(FORMATO_DATA_BR),
            "variacao_kg": round(float(peso_serie["valor"].iloc[-1] - peso_serie["valor"].iloc[0]), 3) if len(peso_serie) > 1 else 0.0,
        }

    dossie = {
        "paciente_anonimizado": {
            "especie": "gato" if especie == "gato" else "cão",
            "raca": (perfil_raw.get("raca") if isinstance(perfil_raw, dict) else "") or "não informada",
            "idade": idade_txt or "não informada",
            "peso": peso_info,
        },
        "exames_alterados": [
            {
                "parametro": x["parametro"],
                "ultimo_valor": x["ultimo_valor"],
                "unidade": x["unidade"],
                "ref_min": x["ref_min"],
                "ref_max": x["ref_max"],
                "situacao": x["situacao"],
                "evolucao": x["evolucao"],
                "variacao_pct": x["variacao_pct"],
                "data_ultimo": x["data_ultimo"].strftime(FORMATO_DATA_BR),
                "historico": x["historico"],
            }
            for x in params_sel
        ],
        "comportamento_60d": resumo_comp,
        "dieta_atual": {
            "inicio": dieta_atual["inicio"].strftime(FORMATO_DATA_BR),
            "marca": dieta_atual["marca"],
            "tipo": dieta_atual["tipo"],
            "nutrientes_pct": dieta_atual["nutrientes"],
        } if dieta_atual else None,
        "medicamentos": [
            {
                "medicamento": m["medicamento"],
                "dose": m["dose"],
                "via": m["via"],
                "esquema": m["esquema"],
                "inicio": m["_ini"].strftime(FORMATO_DATA_BR),
                "fim": m["_fim"].strftime(FORMATO_DATA_BR) if m["_fim"] is not None else None,
                "em_uso_na_ultima_coleta": m["em_uso_na_ultima_coleta"],
            }
            for m in meds_sel
        ],
        "correlacoes_motor_local": {
            "medicamento_x_exame": [] if cruz_med_exame is None or cruz_med_exame.empty else cruz_med_exame.to_dict("records"),
            "medicamento_x_sintoma": cruz_med_sintoma,
            "dieta_x_clinica": cruz_dieta,
            "alertas_urgencia_14d": alertas_urgencia,
        },
    }

    return {
        "dossie_json": dossie,
        "eventos": eventos,
        "dieta_atual": dieta_atual,
        "cruz_med_exame": cruz_med_exame,
        "cruz_med_sintoma": pd.DataFrame(cruz_med_sintoma),
        "cruz_dieta": cruz_dieta,
        "alertas_urgencia": alertas_urgencia,
        "exames_regras": exames_regras,
    }


def buscar_literatura_integrada(params_sel, meds_sel, eventos, especie):
    """Pesquisa Europe PMC/PubMed combinando parâmetros alterados, medicamentos e sintomas principais."""
    taxon = "cat OR feline" if especie == "gato" else "dog OR canine"
    consultas = []
    for p in params_sel[:4]:
        consultas.append((p["parametro"], termos_busca_veterinaria(p["parametro"], p["situacao"], especie), 3))
    if len(params_sel) >= 2:
        b1, b2 = _nome_para_literatura(params_sel[0]["parametro"]), _nome_para_literatura(params_sel[1]["parametro"])
        consultas.append((f"padrão: {params_sel[0]['parametro']} + {params_sel[1]['parametro']}", f"({b1}) AND ({b2}) AND ({taxon})", 3))

    cont = {}
    for ev in eventos:
        for t in ev["tags"]:
            if t in TERMOS_SINTOMAS_EN:
                cont[t] = cont.get(t, 0) + 1
    top_sintomas = [t for t, _ in sorted(cont.items(), key=lambda kv: -kv[1])[:2]]
    if top_sintomas and params_sel:
        b_param = _nome_para_literatura(params_sel[0]["parametro"])
        b_sint = " OR ".join(f"({TERMOS_SINTOMAS_EN[t]})" for t in top_sintomas)
        consultas.append((f"exame + sintoma ({', '.join(top_sintomas)})", f"({b_param}) AND ({b_sint}) AND ({taxon})", 3))
    elif top_sintomas:
        b_sint = " AND ".join(f"({TERMOS_SINTOMAS_EN[t]})" for t in top_sintomas)
        consultas.append((f"sintomas: {', '.join(top_sintomas)}", f"({b_sint}) AND ({taxon})", 4))
    for m in meds_sel[:3]:
        consultas.append((
            f"medicamento: {m['medicamento']}",
            f"({_medicamento_en(m['medicamento'])}) AND (adverse effects OR laboratory OR clinical signs) AND ({taxon})",
            2,
        ))

    artigos, vistos, erros = [], set(), []
    for rotulo, query, lim in consultas:
        try:
            achados = buscar_artigos_europepmc(query, limite=lim)
        except Exception as e:
            erros.append(f"{rotulo}: {str(e)[:150]}")
            continue
        for a in achados:
            k = a.get("doi") or a.get("pmid") or _chave(a.get("titulo", ""))
            if k in vistos:
                continue
            vistos.add(k)
            artigos.append(dict(a, _consulta=rotulo))
    return artigos[:18], erros


def gerar_sintese_integrada_ia(dossie_json, artigos):
    """Agente de IA: recebe o dossiê pré-processado pelo Motor Local + literatura e gera hipóteses e exames."""
    fontes = [
        {"id": i, "consulta": a.get("_consulta"), "titulo": a.get("titulo"), "ano": a.get("ano"), "resumo": a.get("resumo", "")[:1400]}
        for i, a in enumerate(artigos, start=1)
        if a.get("resumo")
    ]
    prompt = f"""Você é um agente de apoio clínico veterinário baseado em evidências. Você NÃO substitui o médico-veterinário.
Recebeu um DOSSIÊ PRÉ-PROCESSADO pelo motor local contendo: exames alterados, comportamento/ocorrências (com sinais vitais),
dieta atual, medicamentos e correlações temporais já calculadas.

Regras estritas:
1. Integre OS QUATRO PILARES (exames + comportamento + dieta + medicamentos) em conjunto.
2. Apresente HIPÓTESES DIAGNÓSTICAS DIFERENCIAIS (nunca "diagnóstico fechado").
3. NUNCA mande suspender ou alterar dose de medicamento; apenas aponte possíveis efeitos adversos ou interferências para discutir com o veterinário.
4. Cite publicações recuperadas pelos IDs numéricos em "fontes". Se a literatura não cobrir um ponto, sinalize evidencia "limitada" ou "insuficiente".
5. Sugira exames complementares concretos e úteis para confirmar ou descartar as hipóteses.

DOSSIÊ CLÍNICO COMPACTO (ANONIMIZADO):
{json.dumps(dossie_json, ensure_ascii=False, default=str)}

PUBLICAÇÕES CIENTÍFICAS RECUPERADAS:
{json.dumps(fontes, ensure_ascii=False)}

Retorne SOMENTE JSON válido nesta estrutura:
{{
  "resumo_integrado": "síntese objetiva integrando exames, comportamento, dieta e medicamentos",
  "sinais_de_alerta_urgente": ["sinais que justificam atendimento veterinário rápido, se houver"],
  "hipoteses_diagnosticas": [
    {{
      "hipotese": "nome da hipótese diferencial",
      "compatibilidade": "alta|moderada|baixa",
      "evidencias_a_favor": ["exames, sintomas, dieta ou evolução que corroboram"],
      "pontos_nao_explicados": ["achados que esta hipótese não explica"],
      "explicacao": "raciocínio fisiopatológico claro para o tutor e o veterinário",
      "exames_para_diferenciar": ["exames que ajudam a confirmar ou descartar"],
      "evidencia_literatura": "mais consistente|moderada|limitada|insuficiente",
      "fontes": [1]
    }}
  ],
  "impacto_medicamentos_e_dieta": [
    {{
      "fator": "nome do medicamento ou nutriente/ração",
      "relacao": "como pode influenciar os exames ou o comportamento observado",
      "fontes": [1],
      "ponto_para_veterinario": "o que perguntar na consulta"
    }}
  ],
  "exames_sugeridos_para_discutir": [
    {{
      "exame": "nome do exame",
      "prioridade": "Alta|Média|Rotina",
      "motivo": "por que este exame é útil neste caso",
      "preparo": "jejum, coleta de urina, etc. ou 'Confirmar com a clínica'"
    }}
  ],
  "perguntas_para_o_veterinario": ["perguntas práticas para levar à consulta"],
  "limites_da_analise": "limitações dos dados atuais"
}}
"""
    return executar_ia_com_fallback(prompt, json_mode=True, usar_cache=False)


def renderizar_aba_comportamento(nome_perfil_atual):
    st.markdown("### 🐾 Diário de Comportamento, Ocorrências e Álbum de Eventos")
    st.caption(
        "Registre sonolência, respiração apressada, vômitos, apetite ou qualquer ocorrência do dia a dia — "
        "com álbum de fotos/vídeos no Supabase Storage. Sinais vitais preenchidos aqui vão direto para o Dashboard."
    )

    df_all = carregar_historico()
    pacientes = []
    if not df_all.empty and "paciente" in df_all.columns:
        pacientes = sorted({str(p).strip() for p in df_all["paciente"].dropna() if str(p).strip()})
    if nome_perfil_atual not in pacientes:
        pacientes.insert(0, nome_perfil_atual)
    paciente = st.selectbox("🐶 Paciente", pacientes, index=pacientes.index(nome_perfil_atual), key="comp_paciente")
    especie = especie_do_paciente(paciente)

    with st.container(border=True):
        st.subheader("➕ Registrar Ocorrência / Check-in Comportamental")

        c_d, c_h, c_int = st.columns([1.2, 1, 1.2])
        data_ev = c_d.date_input("🗓️ Data", value=_hoje_br(), format="DD/MM/YYYY", key="comp_data")
        hora_ev = c_h.time_input(
            "⏰ Horário",
            value=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-3))).time().replace(second=0, microsecond=0),
            key="comp_hora",
        )
        intensidade = c_int.selectbox("🚦 Intensidade", ["Leve", "Moderada", "Grave"], key="comp_int")

        tags_sel = st.multiselect(
            "🏷️ O que foi observado?",
            TAGS_COMPORTAMENTO,
            key="comp_tags",
            placeholder="Ex.: Sonolência / Prostração, Respiração apressada / Ofegante...",
        )

        e1, e2, e3 = st.columns(3)
        energia = e1.select_slider("⚡ Energia / Disposição", options=[1, 2, 3, 4, 5], value=4,
                                   format_func=lambda v: ESCORE_ENERGIA[v], key="comp_energia")
        apetite = e2.select_slider("🥣 Apetite", options=[1, 2, 3, 4, 5], value=5,
                                   format_func=lambda v: ESCORE_APETITE[v], key="comp_apetite")
        sede = e3.select_slider("💧 Ingestão de água", options=[1, 2, 3, 4, 5], value=3,
                                format_func=lambda v: ESCORE_SEDE[v], key="comp_sede")

        v1, v2, v3, v4 = st.columns(4)
        frr = v1.number_input("🫁 FRR dormindo (mpm)", min_value=0.0, max_value=150.0, value=0.0, step=1.0,
                              help="Conte os movimentos do tórax em repouso por 30s e multiplique por 2. Deixe 0 se não mediu.",
                              key="comp_frr")
        temp = v2.number_input("🌡️ Temperatura (°C)", min_value=0.0, max_value=44.0, value=0.0, step=0.1,
                               help="Deixe 0 se não mediu.", key="comp_temp")
        fc = v3.number_input("❤️ Freq. Cardíaca (bpm)", min_value=0.0, max_value=300.0, value=0.0, step=1.0,
                             help="Deixe 0 se não mediu.", key="comp_fc")
        duracao = v4.text_input("⏱️ Duração", placeholder="Ex.: 15 min / dia todo", key="comp_duracao")

        escore_fecal = st.selectbox(
            "💩 Fezes (opcional)",
            ["Não observado", "1 - Muito duras/ressecadas", "2 - Firmes (ideal)", "3 - Macias com formato",
             "4 - Muito moles", "5 - Pastosas", "6 - Líquidas / Diarreia", "Com sangue ou muco"],
            key="comp_fezes",
        )
        relato = st.text_area(
            "📝 Relato do tutor", height=90,
            placeholder="Descreva o contexto (ex.: após passeio, dormindo, depois do remédio X, mudou a ração ontem...)",
            key="comp_relato",
        )

        # Alerta imediato (motor local determinístico)
        alertas_now = avaliar_alertas_urgencia_evento(tags_sel, intensidade, frr if frr > 0 else None, energia, especie)
        if alertas_now:
            st.error("🚨 **Sinal de alerta detectado:** " + " ".join(alertas_now) + " Considere contatar o veterinário / pronto-atendimento.")

        st.markdown("##### 📸 Álbum de fotos ou vídeo curto do evento")
        arquivos_midia = st.file_uploader(
            f"Envie fotos ou vídeo curto (salvo no Supabase Storage — bucket `{_bucket_midia()}`)",
            type=["jpg", "jpeg", "png", "webp", "mp4", "mov"],
            accept_multiple_files=True,
            key="comp_midias",
        )

        legendas_midia = []
        if arquivos_midia:
            cols_prev = st.columns(min(3, len(arquivos_midia)))
            for i, arq in enumerate(arquivos_midia):
                with cols_prev[i % 3]:
                    if str(arq.type or "").startswith("video/"):
                        st.video(arq)
                    else:
                        st.image(arq, use_container_width=True)
                    leg = st.text_input(f"Legenda {i + 1}", key=f"comp_leg_{i}", placeholder="Ex.: pele orelha dir.")
                    legendas_midia.append(leg)

            fotos_img = [a for a in arquivos_midia if not str(a.type or "").startswith("video/")]
            if fotos_img and tem_gemini:
                if st.button("🔍 Descrever 1ª foto com IA (opcional, anexa ao dossiê)", key="comp_desc_ia"):
                    with st.spinner("Analisando imagem de forma objetiva..."):
                        try:
                            img_pil = Image.open(BytesIO(fotos_img[0].getvalue()))
                            st.session_state["comp_desc_visual_temp"] = descrever_foto_evento_ia(
                                img_pil, f"Tags: {', '.join(tags_sel)}. Relato: {relato}"
                            )
                        except Exception as e:
                            st.error(f"Não foi possível descrever a foto: {e}")

        desc_visual = st.session_state.get("comp_desc_visual_temp", "")
        if desc_visual:
            st.info(f"👁️ **Descrição visual (IA):** {desc_visual}")

        if st.button("💾 Guardar Ocorrência e Álbum", type="primary", use_container_width=True, key="comp_salvar"):
            if not (tags_sel or relato.strip() or frr > 0 or temp > 0 or fc > 0 or arquivos_midia):
                st.warning("Preencha ao menos uma ocorrência, sinal vital, relato ou foto.")
            else:
                fotos_salvas, erros_up = [], []
                if arquivos_midia:
                    with st.spinner("Enviando mídias para o Supabase Storage..."):
                        fotos_salvas, erros_up = enviar_midias_storage(paciente, data_ev.isoformat(), arquivos_midia, legendas_midia)
                for err in erros_up:
                    st.error(f"Falha no upload ({err}). Verifique o nome do bucket em Secrets (`SUPABASE_MEDIA_BUCKET`) e as políticas RLS de Storage.")

                params_ev = {}
                if frr > 0:
                    params_ev["Frequência Respiratória"] = {
                        "valor": round(float(frr), 1), "unidade": "mpm",
                        "ref_min": 10.0, "ref_max": 30.0 if especie == "gato" else 35.0,
                    }
                if temp > 0:
                    params_ev["Temperatura"] = {"valor": round(float(temp), 1), "unidade": "°C", "ref_min": 37.5, "ref_max": 39.2}
                if fc > 0:
                    params_ev["Frequência Cardíaca"] = {"valor": round(float(fc), 1), "unidade": "bpm", "ref_min": None, "ref_max": None}

                partes_resumo = []
                if tags_sel:
                    partes_resumo.append("Ocorrências: " + ", ".join(tags_sel))
                partes_resumo.append(f"Intensidade: {intensidade} | Energia: {energia}/5 | Apetite: {apetite}/5 | Sede: {sede}/5")
                if frr > 0:
                    partes_resumo.append(f"FRR: {frr:g} mpm")
                if relato.strip():
                    partes_resumo.append(relato.strip())
                if fotos_salvas:
                    partes_resumo.append(f"({len(fotos_salvas)} mídia(s) no álbum)")

                itens_ev = {
                    "comportamento": {
                        "hora": hora_ev.strftime("%H:%M"),
                        "tags": tags_sel,
                        "intensidade": intensidade,
                        "duracao": duracao.strip(),
                        "energia": energia,
                        "apetite": apetite,
                        "sede": sede,
                        "escore_fecal": "" if escore_fecal == "Não observado" else escore_fecal,
                        "relato": relato.strip(),
                        "descricao_visual_ia": desc_visual,
                    },
                    "fotos": fotos_salvas,
                }
                if salvar_registro(
                    paciente, data_ev.isoformat(), "Tutor (em casa)", TIPO_COMPORTAMENTO,
                    " · ".join(partes_resumo), params_ev, itens_ev, forcar=True
                ):
                    st.session_state.pop("comp_desc_visual_temp", None)
                    st.toast("Ocorrência comportamental registrada!", icon="🐾")
                    st.rerun()

    st.markdown("---")
    df_pac = df_all[df_all["paciente"].astype(str).str.strip() == paciente] if not df_all.empty else pd.DataFrame()
    eventos = extrair_eventos_comportamento(df_pac)
    if not eventos:
        st.info("Nenhuma ocorrência comportamental registrada ainda para este paciente.")
        return

    df_ev_plot = pd.DataFrame([
        {"data": pd.Timestamp(e["data"]), "Energia": e["energia"], "Apetite": e["apetite"], "FRR": e["frr"]}
        for e in eventos
    ]).sort_values("data")

    if len(df_ev_plot) >= 2:
        with st.expander("📈 Evolução comportamental (Energia, Apetite e FRR)", expanded=True):
            c_g1, c_g2 = st.columns(2)
            fig_esc = go.Figure()
            for col_n, cor in (("Energia", "#2E86C1"), ("Apetite", "#27AE60")):
                sub = df_ev_plot.dropna(subset=[col_n])
                if not sub.empty:
                    fig_esc.add_trace(go.Scatter(x=sub["data"], y=sub[col_n], mode="lines+markers", name=col_n, line=dict(color=cor, width=3)))
            fig_esc.update_layout(height=250, margin=dict(l=10, r=10, t=25, b=10), yaxis=dict(range=[0.5, 5.5], title="Escala 1–5"),
                                  xaxis=dict(tickformat="%d/%m/%y"), title="Energia e Apetite",
                                  plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            c_g1.plotly_chart(fig_esc, use_container_width=True, config=CONFIG_PLOTLY)

            sub_frr = df_ev_plot.dropna(subset=["FRR"])
            if not sub_frr.empty:
                lim = 30 if especie == "gato" else 35
                fig_frr = go.Figure(go.Scatter(x=sub_frr["data"], y=sub_frr["FRR"], mode="lines+markers",
                                               name="FRR", line=dict(color="#C0392B", width=3)))
                fig_frr.add_hline(y=lim, line_dash="dash", line_color="red", annotation_text=f"Alerta ({lim} mpm)")
                fig_frr.update_layout(height=250, margin=dict(l=10, r=10, t=25, b=10), yaxis=dict(title="mpm"),
                                      xaxis=dict(tickformat="%d/%m/%y"), title="Frequência Respiratória em Repouso",
                                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                c_g2.plotly_chart(fig_frr, use_container_width=True, config=CONFIG_PLOTLY)
            else:
                c_g2.info("Registre a FRR dormindo para acompanhar a curva respiratória aqui.")

    f1, f2 = st.columns([2, 1])
    filtro_tag = f1.multiselect("Filtrar por ocorrência", sorted({t for e in eventos for t in e["tags"]}), key="comp_filtro_tag")
    so_com_fotos = f2.checkbox("Apenas eventos com fotos/vídeos", key="comp_so_fotos")

    filtrados = [
        e for e in eventos
        if (not filtro_tag or any(t in e["tags"] for t in filtro_tag))
        and (not so_com_fotos or bool(e["fotos"]))
    ]

    st.markdown(f"#### 🗂️ Ocorrências registradas ({len(filtrados)})")
    for ev in filtrados:
        cor_int = {"Grave": "🔴", "Moderada": "🟠", "Leve": "🟢"}.get(ev["intensidade"], "⚪")
        titulo = f"{ev['data'].strftime(FORMATO_DATA_BR)} {ev['hora']} — {cor_int} {ev['intensidade']}"
        if ev["tags"]:
            titulo += " · " + ", ".join(ev["tags"])

        with st.container(border=True):
            c_txt, c_del = st.columns([5, 1.2])
            with c_txt:
                st.markdown(f"**{titulo}**")
                metricas = []
                if ev["energia"]:
                    metricas.append(f"⚡ Energia {ev['energia']}/5")
                if ev["apetite"]:
                    metricas.append(f"🥣 Apetite {ev['apetite']}/5")
                if ev["sede"]:
                    metricas.append(f"💧 Sede {ev['sede']}/5")
                if ev["frr"]:
                    metricas.append(f"🫁 FRR {ev['frr']:g} mpm")
                if ev["temperatura"]:
                    metricas.append(f"🌡️ {ev['temperatura']:g} °C")
                if ev["duracao"]:
                    metricas.append(f"⏱️ {ev['duracao']}")
                if ev["escore_fecal"]:
                    metricas.append(f"💩 {ev['escore_fecal']}")
                if metricas:
                    st.caption(" · ".join(metricas))
                if ev["relato"]:
                    st.write(ev["relato"])
                if ev["descricao_visual_ia"]:
                    st.caption(f"👁️ Descrição visual (IA): {ev['descricao_visual_ia']}")

                if ev["fotos"]:
                    with st.expander(f"🖼️ Álbum do evento ({len(ev['fotos'])} mídia(s))", expanded=True):
                        cols = st.columns(min(3, len(ev["fotos"])))
                        for k, foto in enumerate(ev["fotos"]):
                            url = url_midia_storage(foto)
                            with cols[k % 3]:
                                if not url:
                                    st.warning(f"Não foi possível abrir {foto.get('nome', 'mídia')}.")
                                elif foto.get("tipo") == "video":
                                    st.video(url)
                                    if foto.get("legenda"):
                                        st.caption(foto["legenda"])
                                else:
                                    st.image(url, caption=foto.get("legenda") or foto.get("nome"), use_container_width=True)

            with c_del:
                chk = st.checkbox("Confirmar", key=f"chk_comp_{ev['id']}")
                if st.button("🗑️ Apagar", key=f"del_comp_{ev['id']}", use_container_width=True):
                    if chk:
                        remover_midias_storage(ev["fotos"])
                        if excluir_registro(ev["id"]):
                            st.toast("Ocorrência e mídias removidas.", icon="🗑️")
                            st.rerun()
                    else:
                        st.warning("Marque Confirmar.")


def renderizar_analise_integrada_completa(paciente, especie, df_ex, df_hist_pac, tend):
    """Motor Local Determinístico + Cruzamento Completo (Exames + Comportamento + Dieta + Medicamentos) + Agente de IA."""
    perfil = perfil_parametros(df_ex, tend) if (df_ex is not None and not df_ex.empty and tend is not None and not tend.empty) else []
    alterados = sorted([x for x in perfil if x["alterado"]], key=lambda x: (-x["gravidade"], x["parametro"]))
    eventos_60 = extrair_eventos_comportamento(df_hist_pac, dias=60)

    if not alterados and not eventos_60:
        st.info(
            "Nenhum parâmetro alterado nos exames e nenhuma ocorrência comportamental nos últimos 60 dias. "
            "Registre exames ou ocorrências na aba **🐾 Comportamento**, ou use o modo **Investigar um único parâmetro**."
        )
        return

    sel_params = []
    if alterados:
        st.markdown("#### 1️⃣ Parâmetros alterados considerados")
        nomes = [x["parametro"] for x in alterados]
        chave_p = f"int_params_{paciente}"
        st.session_state.setdefault(chave_p, nomes[:6])
        _limpar_multiselect(chave_p, nomes)
        esc_p = st.multiselect("Parâmetros alterados (máx. 6)", nomes, key=chave_p)
        sel_params = [x for x in alterados if x["parametro"] in esc_p][:6]
    else:
        st.caption("Nenhum exame laboratorial alterado; a análise integrará comportamento, dieta e medicamentos.")

    dia_ref = max((x["data_ultimo"] for x in sel_params), default=pd.Timestamp(_hoje_br()))
    meds = medicamentos_para_cruzamento(montar_tratamentos(df_hist_pac), dia_ref)
    sel_meds = []
    if meds:
        rotulos = {f"{m['medicamento']} · {m['dose'] or 'dose n/d'} · início {m['_ini'].strftime(FORMATO_DATA_BR)}": m for m in meds}
        chave_m = f"int_meds_{paciente}"
        st.session_state.setdefault(chave_m, [r for r, m in rotulos.items() if m["em_uso_na_ultima_coleta"]])
        _limpar_multiselect(chave_m, list(rotulos))
        esc_m = st.multiselect("Medicamentos incluídos", list(rotulos), key=chave_m)
        sel_meds = [rotulos[r] for r in esc_m]

    # ---------- CAMADA 1: MOTOR LOCAL (ZERO IA) ----------
    local = construir_dossie_clinico_local(paciente, especie, df_ex, df_hist_pac, tend, sel_meds, sel_params)

    st.markdown("---")
    st.markdown("#### 2️⃣ Pré-análise Clínica Integrada")

    if local["alertas_urgencia"]:
        st.error("🚨 **Alertas de urgência nos últimos 14 dias:**\n" + "\n".join(f"- {a}" for a in local["alertas_urgencia"]))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exames alterados", len(sel_params))
    k2.metric("Ocorrências (60d)", len(local["eventos"]))
    k3.metric("Medicamentos", len(sel_meds))
    k4.metric("Dieta atual", local["dieta_atual"]["marca"][:18] if local["dieta_atual"] else "Não cadastrada")

    with st.expander("🔎 Correlações temporais e lacunas identificadas", expanded=True):
        alguma_correlacao = False
        if local["cruz_med_exame"] is not None and not local["cruz_med_exame"].empty:
            alguma_correlacao = True
            st.markdown("**💊 Medicamento × Exame (antes e depois do início)**")
            st.dataframe(local["cruz_med_exame"], hide_index=True, use_container_width=True)
        if not local["cruz_med_sintoma"].empty:
            alguma_correlacao = True
            st.markdown("**💊 Medicamento × Sintomas nos 21 dias seguintes**")
            st.dataframe(local["cruz_med_sintoma"], hide_index=True, use_container_width=True)
        if local["cruz_dieta"]:
            alguma_correlacao = True
            st.markdown("**🥩 Dieta atual × Evolução clínica**")
            for linha in local["cruz_dieta"]:
                st.markdown(f"- {linha}")
        if local["eventos"]:
            tags_res = local["dossie_json"]["comportamento_60d"]["sintomas_frequentes"]
            if tags_res:
                alguma_correlacao = True
                st.markdown("**🐾 Sintomas mais frequentes (60 dias):** " + ", ".join(f"{t} ({n}×)" for t, n in tags_res[:6]))
        if local["exames_regras"]:
            alguma_correlacao = True
            st.markdown("**🧪 Lacunas detectadas por regras clínicas (exames a discutir):**")
            for idx_r, sug in enumerate(local["exames_regras"]):
                c_r1, c_r2 = st.columns([4, 1.5])
                c_r1.markdown(f"- **{sug['exame']}** ({sug['prioridade']}) — {sug['motivo']}")
                if c_r2.button("➕ Solicitar", key=f"regra_sol_{paciente}_{idx_r}", use_container_width=True):
                    ok, msg = salvar_exame_solicitado(
                        paciente, sug["exame"], sug["motivo"], sug["prioridade"], sug["preparo"],
                        origem="Triagem clínica automática",
                    )
                    if ok:
                        st.toast("Adicionado à aba Exames a Solicitar!", icon="🧪")
                    else:
                        st.info(msg)
        if not alguma_correlacao:
            st.caption("Nenhuma correlação temporal direta detectada ainda; adicione mais datas de exames, dieta ou comportamento para enriquecer a análise clínica.")

    # ---------- CAMADA 2/3: AGENTE DE IA + LITERATURA ----------
    st.markdown("---")
    st.markdown("#### 3️⃣ Agente de IA + Literatura Científica (hipóteses diagnósticas diferenciais)")
    st.caption(
        "Envia o resumo clínico consolidado (exames + comportamento + dieta + medicamentos) "
        "junto com resumos científicos do Europe PMC/PubMed. O nome do pet não é enviado."
    )

    assinatura = hashlib.sha1(json.dumps(local["dossie_json"], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    chave = f"agente_int_{assinatura}"

    if st.button("🧠 Executar Agente de IA (Análise Integrada Completa)", type="primary", use_container_width=True, key="btn_agente_completo"):
        try:
            with st.spinner("1/2 Buscando artigos veterinários para exames, sintomas e medicamentos..."):
                artigos, erros_lit = buscar_literatura_integrada(sel_params, sel_meds, local["eventos"], especie)
            st.session_state[chave + "_artigos"] = artigos
            st.session_state[chave + "_erros"] = erros_lit

            if tem_gemini or tem_groq:
                with st.spinner("2/2 Cruzando os 4 pilares com o Agente de IA..."):
                    st.session_state[chave + "_analise"] = gerar_sintese_integrada_ia(local["dossie_json"], artigos)
            else:
                st.warning("Configure GEMINI_API_KEY ou GROQ_API_KEY nos Secrets para rodar o Agente de IA.")
        except Exception as e:
            st.error(f"Falha na análise integrada: {str(e)[:400]}")

    analise = st.session_state.get(chave + "_analise")
    artigos = st.session_state.get(chave + "_artigos", [])
    erros_lit = st.session_state.get(chave + "_erros", [])
    if erros_lit:
        st.caption("Avisos na consulta de literatura: " + " · ".join(erros_lit[:3]))

    if isinstance(analise, dict):
        if analise.get("sinais_de_alerta_urgente"):
            st.error("🚨 **Atenção urgente:**\n" + "\n".join(f"- {s_al}" for s_al in analise["sinais_de_alerta_urgente"]))
        if analise.get("resumo_integrado"):
            st.info(analise["resumo_integrado"])

        hips = analise.get("hipoteses_diagnosticas") or []
        if hips:
            st.markdown("##### 🧭 Hipóteses Diagnósticas Diferenciais (para discutir com o veterinário)")
            for h in hips:
                if not isinstance(h, dict):
                    continue
                comp_tag = str(h.get("compatibilidade", "")).upper()
                with st.expander(f"{h.get('hipotese', 'Hipótese')} — compatibilidade: {comp_tag or 'n/d'}", expanded=(comp_tag == "ALTA")):
                    if h.get("explicacao"):
                        st.write(h["explicacao"])
                    if h.get("evidencias_a_favor"):
                        st.markdown("**Corrobora:** " + "; ".join(str(x) for x in h["evidencias_a_favor"]))
                    if h.get("pontos_nao_explicados"):
                        st.markdown("**Não explica:** " + "; ".join(str(x) for x in h["pontos_nao_explicados"]))
                    if h.get("exames_para_diferenciar"):
                        st.markdown("**Exames que diferenciam:** " + ", ".join(str(x) for x in h["exames_para_diferenciar"]))
                    if h.get("evidencia_literatura"):
                        st.caption(f"Evidência na literatura recuperada: {h['evidencia_literatura']}")
                    ids = h.get("fontes") or []
                    validas = [artigos[int(j) - 1] for j in ids if str(j).isdigit() and 1 <= int(j) <= len(artigos)]
                    if validas:
                        st.markdown("**Fontes:** " + " · ".join(f"[{f.get('titulo', 'Artigo')[:60]}]({f['url']})" for f in validas))

        imp = analise.get("impacto_medicamentos_e_dieta") or []
        if imp:
            st.markdown("##### 💊🥩 Possível influência de Medicamentos e Dieta")
            for item in imp:
                if isinstance(item, dict):
                    st.markdown(f"- **{item.get('fator', 'Fator')}:** {item.get('relacao', '')} *(Discutir: {item.get('ponto_para_veterinario', '—')})*")

        sug_ia = analise.get("exames_sugeridos_para_discutir") or []
        if sug_ia:
            st.markdown("##### 🧪 Exames sugeridos pelo Agente para discutir na consulta")
            for idx_s, ex in enumerate(sug_ia):
                if not isinstance(ex, dict) or not ex.get("exame"):
                    continue
                c_e1, c_e2 = st.columns([4, 1.6])
                c_e1.markdown(
                    f"**{ex['exame']}** ({ex.get('prioridade', 'Média')})  \n"
                    f"Motivo: {ex.get('motivo', '—')} · Preparo: {ex.get('preparo', 'Confirmar com a clínica')}"
                )
                if c_e2.button("➕ Enviar p/ Solicitar", key=f"ia_sol_{chave}_{idx_s}", use_container_width=True):
                    ok, msg = salvar_exame_solicitado(
                        paciente, ex["exame"], ex.get("motivo", ""),
                        ex.get("prioridade", "Média") if ex.get("prioridade") in PRIORIDADES_EXAME else "Média",
                        ex.get("preparo", ""), origem="Sugestão IA (Análise Integrada)",
                    )
                    if ok:
                        st.toast(f"'{ex['exame']}' enviado para a aba Exames a Solicitar!", icon="🧪")
                    else:
                        st.info(msg)

        if analise.get("perguntas_para_o_veterinario"):
            st.markdown("##### ❓ Perguntas para levar à consulta")
            for p_q in analise["perguntas_para_o_veterinario"]:
                st.markdown(f"- {p_q}")

        if analise.get("limites_da_analise"):
            st.caption("Limites da análise: " + str(analise["limites_da_analise"]))

    if artigos:
        with st.expander(f"📚 Publicações consultadas ({len(artigos)})"):
            for i, a in enumerate(artigos, start=1):
                st.markdown(f"**[{i}] [{a.get('titulo', 'Artigo')}]({a['url']})** ({a.get('ano') or 's.d.'}) — *{a.get('_consulta', '')}*")


def renderizar_aba_exames_solicitar(nome_perfil_atual):
    st.markdown("### 🧪 Exames a Solicitar e Checklist de Coleta")
    st.caption("Centralize exames pedidos pelo veterinário, exames de controle das receitas e sugestões da análise integrada.")

    df_all = carregar_historico()
    pacientes = []
    if not df_all.empty and "paciente" in df_all.columns:
        pacientes = sorted({str(p).strip() for p in df_all["paciente"].dropna() if str(p).strip()})
    if nome_perfil_atual not in pacientes:
        pacientes.insert(0, nome_perfil_atual)
    paciente = st.selectbox("🐶 Paciente", pacientes, index=pacientes.index(nome_perfil_atual), key="sol_paciente")
    df_pac = df_all[df_all["paciente"].astype(str).str.strip() == paciente] if not df_all.empty else pd.DataFrame()

    with st.container(border=True):
        st.subheader("➕ Adicionar Exame à Lista")
        with st.form("form_exame_solicitado"):
            c1, c2 = st.columns([2, 1])
            nome_ex = c1.text_input("Nome do exame", placeholder="Ex.: Relação Proteína/Creatinina Urinária (UPC), Ecocardiograma")
            prio_ex = c2.selectbox("Prioridade", PRIORIDADES_EXAME, index=1)
            c3, c4, c5 = st.columns(3)
            origem_ex = c3.text_input("Solicitado / Sugerido por", value="Veterinário / Consulta")
            prazo_ex = c4.date_input("Prazo alvo", value=_hoje_br() + datetime.timedelta(days=15), format="DD/MM/YYYY")
            status_ex = c5.selectbox("Status inicial", STATUS_EXAME_SOLICITADO, index=0)
            motivo_ex = st.text_input("Motivo / Hipótese a investigar", placeholder="Ex.: Acompanhar creatinina e sede aumentada")
            preparo_ex = st.text_input("Preparo necessário", placeholder="Ex.: Jejum de 8h (água liberada) / 1ª urina da manhã")

            if st.form_submit_button("💾 Adicionar à Lista", type="primary", use_container_width=True):
                if not nome_ex.strip():
                    st.warning("Informe o nome do exame.")
                else:
                    ok, msg = salvar_exame_solicitado(paciente, nome_ex, motivo_ex, prio_ex, preparo_ex, origem_ex, prazo_ex, status_ex)
                    if ok:
                        st.toast("Exame adicionado!", icon="🧪")
                        st.rerun()
                    else:
                        st.warning(msg)

    retornos_exames = []
    if not df_pac.empty:
        for _, r in df_pac.iterrows():
            dt_doc = parse_data(r.get("data"))
            for ret in normalizar_itens(r.get("itens")).get("retornos", []):
                desc = str(ret.get("descricao", ""))
                if re.search(r"exame|sangue|urina|hemograma|bioqu|ultra|raio|eco|citolog|press[aã]o|cultura|perfil", desc, re.I):
                    prazo_d = ret.get("prazo_min_dias") or ret.get("prazo_max_dias")
                    dt_alvo = dt_doc + datetime.timedelta(days=int(prazo_d)) if (dt_doc and prazo_d) else _hoje_br()
                    retornos_exames.append({"desc": desc, "dt_doc": dt_doc, "dt_alvo": dt_alvo})

    if retornos_exames:
        with st.expander(f"📥 Exames mencionados em receitas anteriores ({len(retornos_exames)})"):
            for i, rx in enumerate(retornos_exames):
                cr1, cr2 = st.columns([4, 1.5])
                cr1.markdown(
                    f"- **{rx['desc']}** (receita de {rx['dt_doc'].strftime(FORMATO_DATA_BR) if rx['dt_doc'] else '—'} "
                    f"· alvo: {rx['dt_alvo'].strftime(FORMATO_DATA_BR)})"
                )
                if cr2.button("➕ Importar", key=f"imp_ret_{paciente}_{i}", use_container_width=True):
                    ok, msg = salvar_exame_solicitado(
                        paciente, rx["desc"],
                        f"Previsto na receita de {rx['dt_doc'].strftime(FORMATO_DATA_BR) if rx['dt_doc'] else ''}",
                        "Média", "Confirmar preparo com a clínica", "Receita veterinária", rx["dt_alvo"],
                    )
                    if ok:
                        st.toast("Importado para Exames a Solicitar!", icon="✅")
                        st.rerun()
                    else:
                        st.info(msg)

    st.markdown("---")
    lista = extrair_exames_solicitados(df_pac)
    if not lista:
        st.info("Nenhum exame na lista ainda. Cadastre acima ou envie sugestões a partir da aba **🧬 Possíveis causas**.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Pendentes", sum(1 for x in lista if x["status"] == "Pendente"))
    m2.metric("Agendados / Coletados", sum(1 for x in lista if x["status"] in ("Agendado", "Coletado")))
    m3.metric("Concluídos", sum(1 for x in lista if x["status"] == "Concluído"))

    filtro_st = st.multiselect("Filtrar por status", STATUS_EXAME_SOLICITADO, default=["Pendente", "Agendado", "Coletado"], key="sol_filtro_st")
    exibidos = [x for x in lista if not filtro_st or x["status"] in filtro_st]

    for ex in exibidos:
        cor_p = {"Alta": "🔴", "Média": "🟠", "Rotina": "🟢"}.get(ex["prioridade"], "⚪")
        with st.container(border=True):
            c_info, c_st, c_del = st.columns([3.8, 1.5, 1.0])
            with c_info:
                prazo_txt = ex["prazo"].strftime(FORMATO_DATA_BR) if ex["prazo"] else "sem prazo"
                st.markdown(f"**{cor_p} {ex['exame']}** · `{ex['status']}`")
                st.caption(f"Origem: {ex['origem']} · Prioridade: {ex['prioridade']} · Alvo: {prazo_txt}")
                if ex["motivo"]:
                    st.markdown(f"**Motivo:** {ex['motivo']}")
                if ex["preparo"]:
                    st.markdown(f"**Preparo:** {ex['preparo']}")

            with c_st:
                novo_st = st.selectbox(
                    "Status", STATUS_EXAME_SOLICITADO,
                    index=STATUS_EXAME_SOLICITADO.index(ex["status"]) if ex["status"] in STATUS_EXAME_SOLICITADO else 0,
                    key=f"st_sol_{ex['id']}", label_visibility="collapsed",
                )
                if novo_st != ex["status"]:
                    if st.button("Salvar status", key=f"btn_st_sol_{ex['id']}", use_container_width=True):
                        itens_novo = {
                            "exame_solicitado": {
                                "exame": ex["exame"], "motivo": ex["motivo"], "prioridade": ex["prioridade"],
                                "preparo": ex["preparo"], "origem": ex["origem"], "status": novo_st,
                                "prazo": ex["prazo"].isoformat() if ex["prazo"] else "",
                            }
                        }
                        resumo_novo = f"{ex['exame']} | Prioridade: {ex['prioridade']} | Status: {novo_st}" + (f" | Motivo: {ex['motivo']}" if ex["motivo"] else "")
                        if atualizar_registro(
                            ex["id"], paciente, ex["data"].isoformat(), ex["origem"],
                            TIPO_EXAME_SOLICITADO, resumo_novo, {}, itens_novo,
                        ):
                            st.toast("Status atualizado!", icon="✅")
                            st.rerun()

            with c_del:
                if st.button("🗑️", key=f"del_sol_{ex['id']}", help="Remover exame da lista", use_container_width=True):
                    if excluir_registro(ex["id"]):
                        st.toast("Exame removido!", icon="🗑️")
                        st.rerun()

    ativos = [x for x in lista if x["status"] in ("Pendente", "Agendado")]
    if ativos:
        linhas_chk = [f"CHECKLIST DE EXAMES A DISCUTIR / SOLICITAR — {paciente.upper()} ({_hoje_br().strftime(FORMATO_DATA_BR)})", ""]
        for x in ativos:
            linhas_chk.append(f"[ ] {x['exame']} (Prioridade: {x['prioridade']} | Status: {x['status']})")
            if x["motivo"]:
                linhas_chk.append(f"    Motivo: {x['motivo']}")
            if x["preparo"]:
                linhas_chk.append(f"    Preparo: {x['preparo']}")
        txt_chk = "\n".join(linhas_chk)
        st.download_button(
            "📋 Baixar checklist para levar ao veterinário (.txt)",
            data=txt_chk.encode("utf-8"),
            file_name=f"exames_solicitar_{_slug_arquivo(paciente)}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def painel_hoje(paciente):
    """Painel de acompanhamento imediato: doses do dia, lembretes configuráveis, exames alterados e pendências."""
    df = carregar_historico()
    if df.empty or "paciente" not in df.columns:
        return
    df_p = df[df["paciente"].astype(str).str.strip() == paciente]
    if df_p.empty:
        return

    hoje = _hoje_br()
    todos_lemb = lembretes_do_paciente(df_p, paciente)
    doses = doses_do_dia(montar_tratamentos(df_p), hoje)

    configurar_catalogo_parametros(carregar_catalogo_parametros(paciente))
    df_ex = montar_df_exames(df_p, especie_do_paciente(paciente))
    fora = []
    if not df_ex.empty:
        resumo = resumo_ultimos_exames(df_ex[df_ex["data"].dt.date <= hoje]) if (df_ex["data"].dt.date <= hoje).any() else None
        if resumo is not None:
            fora = list(resumo.loc[resumo["status"].isin(["abaixo", "acima"]), "Parâmetro"])

    exames_pend = [x for x in extrair_exames_solicitados(df_p) if x["status"] in ("Pendente", "Agendado")]
    especie_p = especie_do_paciente(paciente)
    ev_7d = extrair_eventos_comportamento(df_p, dias=7)
    alertas_7d = []
    for ev in ev_7d:
        for al in avaliar_alertas_urgencia_evento(ev["tags"], ev["intensidade"], ev["frr"], ev["energia"], especie_p):
            alertas_7d.append(f"{ev['data'].strftime('%d/%m')}: {al}")

    tem_lembrete_60d = any(0 <= (x["data"] - hoje).days <= 60 for x in todos_lemb)
    if not (doses or tem_lembrete_60d or fora or exames_pend or alertas_7d):
        return

    col_tit, col_per = st.columns([4, 1.3], vertical_alignment="bottom")
    with col_tit:
        st.markdown("##### Resumo de Acompanhamento")
    with col_per:
        dias_lemb = st.selectbox(
            "Janela de lembretes",
            options=[7, 14, 30, 60],
            index=1,
            format_func=lambda d: f"Próximos {d} dias",
            key=f"janela_lembretes_{paciente}",
            label_visibility="collapsed",
        )

    proximos = [x for x in todos_lemb if 0 <= (x["data"] - hoje).days <= dias_lemb]

    if alertas_7d:
        st.error("🚨 **Alerta comportamental recente (7 dias):** " + " | ".join(alertas_7d[:2]))

    if doses:
        html_doses = "".join(
            f"<div class='clin-item'>• <b>{html.escape(str(m))}</b> — {n}× hoje</div>"
            for m, n in doses
        )
    else:
        html_doses = "<span class='clin-empty'>Nenhuma dose prevista hoje</span>"

    if proximos:
        html_lemb = "".join(
            f"<div class='clin-item'>• <b>{x['data'].strftime('%d/%m')} {x['hora'].strftime('%H:%M')}</b> · {html.escape(str(x['item']))}</div>"
            for x in proximos[:5]
        )
        if len(proximos) > 5:
            html_lemb += f"<div class='clin-empty'>+{len(proximos) - 5} lembrete(s)</div>"
    else:
        html_lemb = f"<span class='clin-empty'>Nada agendado nos próximos {dias_lemb} dias</span>"

    if fora:
        badges = "".join(
            f"<span class='clin-badge'>{html.escape(str(p))}</span>"
            for p in fora[:6]
        )
        if len(fora) > 6:
            badges += f"<span class='clin-badge clin-badge-more'>+{len(fora) - 6}</span>"
        html_fora = badges
    else:
        html_fora = "<span class='clin-empty'>Todos dentro da faixa</span>"

    if exames_pend:
        html_pend = "".join(
            f"<div class='clin-item'>• {html.escape(str(x['exame'][:36]))} <span class='clin-empty'>({html.escape(str(x['status']))})</span></div>"
            for x in exames_pend[:4]
        )
        if len(exames_pend) > 4:
            html_pend += f"<div class='clin-empty'>+{len(exames_pend) - 4} exame(s)</div>"
    else:
        html_pend = "<span class='clin-empty'>Nenhum exame pendente</span>"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"<div class='clin-card teal'><div class='clin-card-title'>💊 Doses de hoje</div>"
        f"<div class='clin-card-body'>{html_doses}</div></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div class='clin-card amber'><div class='clin-card-title'>🔔 Próximos {dias_lemb} dias</div>"
        f"<div class='clin-card-body'>{html_lemb}</div></div>",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"<div class='clin-card red'><div class='clin-card-title'>🩺 Fora da faixa (último exame)</div>"
        f"<div class='clin-card-body'>{html_fora}</div></div>",
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"<div class='clin-card slate'><div class='clin-card-title'>🧪 Exames a solicitar</div>"
        f"<div class='clin-card-body'>{html_pend}</div></div>",
        unsafe_allow_html=True,
    )

painel_hoje(nome_perfil)
st.markdown("---")

tab1, tab2, tab_comp, tab3, tab4, tab5, tab6, tab7, tab_sol, tab8 = st.tabs([
    "📝 Adicionar Registo",
    "🗂️ Histórico",
    "🐾 Comportamento",
    "⏰ Lembretes",
    "📊 Dashboard",
    "🩺 Consultas",
    "💊 Medicamentos",
    "🥩 Nutrição",
    "🧪 Exames a Solicitar",
    "🧬 Possíveis causas"
])

# ==========================================
# SEPARADOR 1: NOVO REGISTO
# ==========================================
def _banner_coluna_itens():
    if st.session_state.get("coluna_itens_ausente"):
        st.warning("⚠️ A tabela `historico` ainda não tem a coluna `itens`, por isso o tratamento estruturado "
                   "(medicamentos, achados, retornos) não está sendo guardado. No SQL Editor do Supabase rode:")
        st.code(SQL_COLUNA_ITENS, language="sql")

with tab1:
    st.markdown("### 📸 Digitalizar Documento")
    _banner_coluna_itens()
    nome_paciente = st.text_input("👤 Nome do Paciente / Pet:", value=nome_perfil)
    configurar_catalogo_parametros(carregar_catalogo_parametros(nome_paciente))

    if st.session_state.get("erro_catalogo_parametros"):
        st.warning("O cadastro permanente ainda não está disponível. No SQL Editor do Supabase, rode o comando abaixo. "
                   "O registro do exame continua funcionando, mas as definições não serão reutilizadas até criar a coluna.")
        st.code(SQL_COLUNA_PARAMETROS_PERSONALIZADOS, language="sql")
        st.caption("Detalhe técnico: " + str(st.session_state.get("erro_catalogo_parametros"))[:250])

    arquivo_upload = st.file_uploader("Arraste a foto ou ficheiro PDF do exame", type=["jpg", "jpeg", "png", "pdf"])

    imagem_carregada = None

    if arquivo_upload:
        if arquivo_upload.type == "application/pdf":
            st.info(f"📄 Ficheiro PDF carregado: {arquivo_upload.name}")
        else:
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                imagem_carregada = Image.open(arquivo_upload)
                st.image(imagem_carregada, caption="Documento Carregado", use_container_width=True)

    if arquivo_upload and (tem_gemini or tem_groq):
        if st.button("✨ Ler com Inteligência Artificial", use_container_width=True, type="primary"):
            with st.spinner("Lendo o documento e organizando os dados..."):
                try:
                    st.session_state.pop("pendente_salvar", None)
                    st.session_state.dados_ia = ler_exame_com_ia(arquivo_upload, imagem_carregada, usar_visao=tem_gemini)
                    st.toast("✅ Leitura estruturada concluída!", icon="🤖")
                except Exception as e:
                    st.error(f"Erro no processamento da IA: {e}")

    if not st.session_state.dados_ia:
        if st.button("✍️ Registrar manualmente", use_container_width=True, key="registro_manual"):
            st.session_state.dados_ia = {"data": _hoje_br().isoformat(), "tipo_documento": "Exame", "medico": "",
                                         "resumo": "", "parametros": {}, "itens": {}, "_origem": "preenchimento manual"}
            st.rerun()

    if st.session_state.dados_ia:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("⚙️ Rever e Confirmar Dados")

            dados = st.session_state.dados_ia

            colisoes_ia = dados.get("_duplicidades_parametros", [])
            if colisoes_ia:
                st.warning("A leitura encontrou nomes diferentes para um mesmo parâmetro. "
                           "Confira a lista e remova/corrija a repetição no JSON antes de guardar.")
                st.dataframe(pd.DataFrame(colisoes_ia), hide_index=True, use_container_width=True)

            for av in dados.get("_avisos", []):
                st.warning(av)
            if dados.get("_origem"):
                st.caption(f"🔎 Leitura feita por: {dados['_origem']}")

            df_conf = tabela_conferencia(dados.get("parametros", {}), especie_do_paciente(nome_paciente))
            if not df_conf.empty:
                st.markdown("**Valores lidos** — confira com a foto antes de guardar (para corrigir, edite o JSON abaixo):")
                st.dataframe(df_conf, hide_index=True, use_container_width=True)
            elif "exame" in str(dados.get("tipo_documento", "")).lower():
                st.warning("A IA não encontrou valores numéricos neste exame. Confira a nitidez e o enquadramento "
                           "da foto, ou preencha os parâmetros no JSON abaixo.")

            for titulo_t, df_t in tabelas_itens(dados.get("itens")).items():
                st.markdown(f"**{titulo_t} lidos** — confira com o documento (para corrigir, edite o JSON dos itens abaixo):")
                st.dataframe(df_t, hide_index=True, use_container_width=True)

            pend = st.session_state.get("pendente_salvar")
            if pend:
                with st.container(border=True):
                    st.warning("⚠️ Já existe um registo parecido (mesmo paciente, data e tipo). "
                               "Pode ser o mesmo documento sendo guardado de novo:")
                    st.dataframe(pd.DataFrame(pend["dups"]), hide_index=True, use_container_width=True)
                    cd1, cd2 = st.columns(2)
                    if cd1.button("💾 Salvar mesmo assim", key="dup_salvar", type="primary", use_container_width=True):
                        if salvar_registro(**pend["payload"], forcar=True):
                            st.session_state.pop("pendente_salvar", None)
                            st.session_state.dados_ia = None
                            st.toast("Registo guardado com sucesso!", icon="🎉")
                            st.rerun()
                    if cd2.button("🗑️ Descartar esta leitura", key="dup_descartar", use_container_width=True):
                        st.session_state.pop("pendente_salvar", None)
                        st.session_state.dados_ia = None
                        st.rerun()

            data_padrao = parse_data(dados.get("data", "")) or _hoje_br()
            if not parse_data(dados.get("data", "")):
                st.warning("Não consegui ler a data do documento: o campo abaixo está com a data de hoje. Confira.")
            if st.button("✖️ Descartar e começar de novo", key="descartar_leitura"):
                st.session_state.dados_ia = None
                st.session_state.pop("pendente_salvar", None)
                st.rerun()

            # Limpa os campos do formulário auxiliar no rerun seguinte à inclusão.
            if st.session_state.pop("_limpar_form_param_manual", False):
                for _k in ("novo_param_nome", "novo_param_valor", "novo_param_unidade",
                           "novo_param_ref_min", "novo_param_ref_max", "novo_param_aliases",
                           "novo_param_grupo", "novo_param_guardar_catalogo"):
                    st.session_state.pop(_k, None)

            with st.expander("➕ Adicionar parâmetro que a IA não reconheceu", expanded=False):
                st.caption("Cadastre aqui um resultado que aparece no laudo, mas não foi identificado pela IA. "
                           "O parâmetro será salvo junto com este documento e aparecerá nos gráficos (grupo Outros, "
                           "até receber uma classificação específica). Para Peso, use o campo próprio abaixo.")
                with st.form("form_parametro_manual"):
                    _c_nome, _c_valor = st.columns([2, 1])
                    with _c_nome:
                        novo_param_nome = st.text_input("Nome do parâmetro", key="novo_param_nome",
                                                        placeholder="Ex.: Proteína C reativa")
                    with _c_valor:
                        novo_param_valor_txt = st.text_input("Resultado numérico", key="novo_param_valor",
                                                             placeholder="Ex.: 12,5")
                    _c_unid, _c_min, _c_max = st.columns([1.2, 1, 1])
                    with _c_unid:
                        novo_param_unidade = st.text_input("Unidade", key="novo_param_unidade",
                                                           placeholder="Ex.: mg/L")
                    with _c_min:
                        novo_param_ref_min_txt = st.text_input("Referência mínima (opcional)",
                                                               key="novo_param_ref_min", placeholder="Ex.: 0")
                    with _c_max:
                        novo_param_ref_max_txt = st.text_input("Referência máxima (opcional)",
                                                               key="novo_param_ref_max", placeholder="Ex.: 10")
                    novo_param_aliases = st.text_input(
                        "Abreviações ou outros nomes (opcional, separados por vírgula)",
                        key="novo_param_aliases", placeholder="Ex.: PCR, CRP, proteína C reativa")
                    novo_param_grupo = st.selectbox(
                        "Grupo para os gráficos", _GRUPOS_PARAMETROS_CATALOGO,
                        index=_GRUPOS_PARAMETROS_CATALOGO.index("Outros"), key="novo_param_grupo")
                    guardar_no_catalogo = st.checkbox(
                        "Salvar nome, abreviações, unidade e grupo no cadastro permanente deste paciente",
                        value=True, key="novo_param_guardar_catalogo")
                    adicionar_param = st.form_submit_button("➕ Adicionar ao documento", use_container_width=True)

                if adicionar_param:
                    nome_digitado = novo_param_nome.strip()
                    nome_pad = normalizar_nome_parametro(nome_digitado) if nome_digitado else ""
                    valor_digitado = para_numero(novo_param_valor_txt)
                    ref_min_digitada = para_numero(novo_param_ref_min_txt) if novo_param_ref_min_txt.strip() else None
                    ref_max_digitada = para_numero(novo_param_ref_max_txt) if novo_param_ref_max_txt.strip() else None
                    parametros_existentes = normalizar_parametros(dados.get("parametros", {}))
                    chaves_existentes = {_chave_param(n) for n in parametros_existentes}

                    if not nome_digitado:
                        st.error("Informe o nome do parâmetro.")
                    elif nome_pad == "Peso":
                        st.error("O Peso já tem um campo próprio. Informe-o em Peso (kg), abaixo.")
                    elif _chave_param(nome_pad) in chaves_existentes:
                        st.error(f"O parâmetro '{nome_pad}' já está neste documento. "
                                 "Edite o JSON existente para corrigir o valor, em vez de criar uma segunda entrada.")
                    elif valor_digitado is None:
                        st.error("Informe um resultado numérico válido. Pode usar vírgula decimal, por exemplo 12,5.")
                    elif bool(novo_param_ref_min_txt.strip()) != bool(novo_param_ref_max_txt.strip()):
                        st.error("Preencha as duas referências (mínima e máxima) ou deixe ambas vazias.")
                    elif (novo_param_ref_min_txt.strip() and
                          (ref_min_digitada is None or ref_max_digitada is None or
                           ref_max_digitada <= ref_min_digitada)):
                        st.error("A faixa de referência é inválida: o máximo deve ser maior que o mínimo.")
                    elif motivo_parametro_ignorado(nome_pad):
                        st.error("Esse campo não é uma medida clínica e não será incluído nos gráficos.")
                    else:
                        unidade_digitada = novo_param_unidade.strip()
                        erro_persistencia_catalogo = ""
                        erro_validacao_catalogo = ""
                        guardou_no_catalogo = False
                        if guardar_no_catalogo:
                            aliases_digitados = [x.strip() for x in re.split(r"[,;]", novo_param_aliases) if x.strip()]
                            try:
                                _, catalogo_atualizado = registrar_parametro_personalizado(
                                    nome_digitado, aliases_digitados, unidade_digitada,
                                    novo_param_grupo, nome_paciente)
                                configurar_catalogo_parametros(catalogo_atualizado)
                                guardou_no_catalogo = True
                                st.session_state.pop("erro_catalogo_parametros", None)
                            except RuntimeError as e:
                                # A medição atual continua válida; apenas o cadastro permanente depende do SQL.
                                erro_persistencia_catalogo = str(e)
                                st.session_state["erro_catalogo_parametros"] = erro_persistencia_catalogo
                            except ValueError as e:
                                erro_validacao_catalogo = str(e)
                                st.error(erro_validacao_catalogo)

                        if not erro_validacao_catalogo:
                            if not unidade_digitada:
                                unidade_digitada = _CATALOGO_UNIDADES_ATIVO.get(_chave_param(nome_pad), "")
                            novo_bruto = {"valor": valor_digitado,
                                          "unidade": unidade_digitada,
                                          "ref_min": ref_min_digitada,
                                          "ref_max": ref_max_digitada}
                            parametros_existentes[nome_pad] = novo_bruto
                            st.session_state.dados_ia["parametros"] = parametros_existentes
    
                            brutos_atuais = st.session_state.dados_ia.get("_parametros_brutos", {})
                            if isinstance(brutos_atuais, dict):
                                brutos_atuais[nome_digitado] = novo_bruto
                            elif isinstance(brutos_atuais, list):
                                brutos_atuais.append({"parametro": nome_digitado, **novo_bruto})
                            else:
                                brutos_atuais = {nome_digitado: novo_bruto}
                            st.session_state.dados_ia["_parametros_brutos"] = brutos_atuais
                            st.session_state.dados_ia["_duplicidades_parametros"] = detectar_duplicidades_parametros(brutos_atuais)
                            st.session_state.pop("pendente_salvar", None)
                            st.session_state["_limpar_form_param_manual"] = True
                            if erro_persistencia_catalogo:
                                st.warning("O resultado foi incluído neste documento, mas não foi salvo no cadastro permanente. "
                                           "Execute o SQL mostrado acima para ativar a reutilização futura.")
                                st.toast(f"Parâmetro '{nome_pad}' adicionado ao documento.", icon="✅")
                            elif guardou_no_catalogo:
                                st.toast(f"Parâmetro '{nome_pad}' adicionado ao documento e ao cadastro permanente.", icon="✅")
                            else:
                                st.toast(f"Parâmetro '{nome_pad}' adicionado somente a este documento.", icon="✅")
                            st.rerun()
            with st.expander("📚 Parâmetros personalizados já cadastrados", expanded=False):
                catalogo_pet = carregar_catalogo_parametros(nome_paciente)
                if catalogo_pet:
                    df_catalogo = pd.DataFrame([
                        {"Nome oficial": x.get("nome_padrao", ""),
                         "Abreviações": ", ".join(x.get("aliases") or []),
                         "Unidade padrão": x.get("unidade_padrao", ""),
                         "Grupo": x.get("grupo", "Outros")}
                        for x in catalogo_pet
                    ])
                    st.dataframe(df_catalogo, hide_index=True, use_container_width=True)
                    nomes_catalogo = [str(x.get("nome_padrao")) for x in catalogo_pet if x.get("nome_padrao")]
                    if nomes_catalogo:
                        remover_nome = st.selectbox("Remover definição do catálogo", nomes_catalogo,
                                                    key="remover_parametro_catalogo")
                        if st.button("🗑️ Remover do cadastro permanente", key="btn_remover_param_catalogo"):
                            ok, erro = remover_parametro_personalizado(remover_nome, nome_paciente)
                            if ok:
                                st.session_state.pop("remover_parametro_catalogo", None)
                                st.toast("Definição removida. Os resultados antigos foram preservados.", icon="✅")
                                st.rerun()
                            else:
                                st.error(f"Não foi possível remover: {erro}")
                else:
                    st.caption("Nenhum parâmetro personalizado cadastrado para este paciente ainda.")

            with st.form("form_confirmacao"):
                col_data, col_tipo = st.columns(2)
                with col_data:
                    data_final = st.date_input("🗓️ Data do Registo", value=data_padrao, format="DD/MM/YYYY",
                                               min_value=datetime.date(1990, 1, 1))
                with col_tipo:
                    tipo_final = st.text_input("📄 Tipo de Documento", value=dados.get("tipo_documento", ""))

                medico_final = st.text_input("👨‍⚕️ Médico / Clínica", value=dados.get("medico", ""))
                resumo_final = st.text_area("📝 Resumo / Medicamentos", value=dados.get("resumo", ""), height=100)

                parametros_extraidos = dict(dados.get("parametros", {}) or {})
                peso_lido = parametros_extraidos.pop("Peso", None)       # o peso tem campo próprio, logo abaixo
                peso_inicial = para_numero(peso_lido.get("valor") if isinstance(peso_lido, dict) else peso_lido)
                peso_final = st.number_input(
                    "⚖️ Peso (kg)", min_value=0.0, max_value=300.0, value=float(peso_inicial or 0.0),
                    step=0.1, format="%.3f",
                    help="Peso do animal que consta no cabeçalho. Deixe 0 se o documento não trouxer o peso.")

                # Mostra o JSON bruto para que o utilizador possa corrigir colisões
                # (ex.: HGB e Hemoglobina) sem perder a segunda entrada.
                parametros_para_editar = dados.get("_parametros_brutos", parametros_extraidos)
                # O Peso normalmente fica no campo próprio. Se a IA encontrar duas
                # grafias de Peso, porém, mantemos as entradas no JSON para que a
                # validação permita ao utilizador identificar e corrigir a colisão.
                tem_colisao_peso = any(
                    x.get("Parâmetro padronizado") == "Peso"
                    for x in dados.get("_duplicidades_parametros", [])
                )
                if not tem_colisao_peso and isinstance(parametros_para_editar, dict):
                    parametros_para_editar = {
                        k: v for k, v in parametros_para_editar.items()
                        if normalizar_nome_parametro(k) != "Peso"
                    }
                elif not tem_colisao_peso and isinstance(parametros_para_editar, list):
                    parametros_para_editar = [
                        item for item in parametros_para_editar
                        if not isinstance(item, dict)
                        or normalizar_nome_parametro(next((item.get(k) for k in _CHAVES_NOME_PARAM if item.get(k)), "")) != "Peso"
                    ]
                parametros_str = json.dumps(parametros_para_editar, ensure_ascii=False, indent=2)
                parametros_finais_txt = st.text_area(
                    "📊 Parâmetros Numéricos (JSON)", value=parametros_str,
                    help="Corrija os valores ou remova nomes repetidos. Para incluir um exame novo, use o formulário 'Adicionar parâmetro' acima.")
                with st.expander("🧾 Tratamento, achados e retornos (JSON)"):
                    itens_txt = st.text_area(
                        "Itens estruturados", value=json.dumps(dados.get("itens") or {}, ensure_ascii=False, indent=2),
                        height=220, help="Medicamentos (dose e fases), achados da citologia e retornos. Corrija se a IA errou.")

                confirmar = st.form_submit_button("☁️ Guardar na Nuvem", use_container_width=True)

                if confirmar:
                    try:
                        parametros_brutos_final = json.loads(parametros_finais_txt)
                        colisoes_finais = detectar_duplicidades_parametros(parametros_brutos_final)
                        if colisoes_finais:
                            st.error("Não foi possível guardar: há parâmetros repetidos com nomes diferentes. "
                                     "Remova a repetição no JSON e tente novamente.")
                            st.dataframe(pd.DataFrame(colisoes_finais), hide_index=True, use_container_width=True)
                            parametros_validos = False
                            parametros_finais = {}
                        else:
                            parametros_finais = normalizar_parametros(parametros_brutos_final)
                            parametros_validos = True
                    except Exception as e:
                        st.error(f"JSON dos parâmetros inválido. Corrija o campo antes de guardar. Detalhe: {e}")
                        parametros_validos = False
                        parametros_finais = {}

                    if parametros_validos:
                        if peso_final and peso_final > 0:
                            parametros_finais["Peso"] = {"valor": round(float(peso_final), 3), "unidade": "kg",
                                                         "ref_min": None, "ref_max": None}

                        try:
                            itens_finais = normalizar_itens(json.loads(itens_txt))
                        except Exception as e:
                            st.error(f"Nada foi salvo: o JSON de tratamento/achados/retornos está inválido ({e}).")
                            parametros_validos = False
                            itens_finais = {}

                    if parametros_validos:

                        payload = dict(paciente=nome_paciente, data=str(data_final), medico=medico_final,
                                       tipo_documento=tipo_final, resumo=resumo_final, parametros=parametros_finais,
                                       itens=itens_finais)
                        _buscar_historico.clear()               # compara com o banco de agora, não com o cache de 5 min
                        dups = buscar_duplicados(carregar_historico(), nome_paciente, str(data_final), tipo_final,
                                                 parametros_finais, resumo_final, medico=medico_final)
                        if dups:                                # não grava ainda: o utilizador decide acima do formulário
                            st.session_state.pendente_salvar = {"payload": payload, "dups": dups}
                            st.rerun()
                        elif salvar_registro(**payload):
                            st.session_state.pop("pendente_salvar", None)
                            st.session_state.dados_ia = None
                            st.toast("Registo guardado com sucesso!", icon="🎉")
                            st.rerun()

# ==========================================
# SEPARADOR 2: HISTÓRICO
# ==========================================
@st.dialog("✏️ Editar Registo do Histórico", width="large")
def modal_editar_registro(row, idx):
    data_padrao_edit = parse_data(row['data']) or _hoje_br()

    with st.form(key=f"form_edit_modal_{row['id']}_{idx}"):
        col_m1, col_m2 = st.columns(2)

        with col_m1:
            nova_data = st.date_input("🗓️ Data do Documento", value=data_padrao_edit, format="DD/MM/YYYY",
                                      min_value=datetime.date(1990, 1, 1), key=f"md_{row['id']}_{idx}")
            novo_tipo = st.text_input("📄 Tipo de Documento", value=_s(row.get('tipo_documento')), key=f"mt_{row['id']}_{idx}")
            novo_paciente = st.text_input("🐶 Paciente", value=_s(row.get('paciente')), key=f"mpac_{row['id']}_{idx}")

        with col_m2:
            novo_medico = st.text_input("👨‍⚕️ Médico / Clínica", value=_s(row.get('medico')), key=f"mm_{row['id']}_{idx}")

        novo_resumo = st.text_area("📝 Resumo / Detalhes", value=_s(row.get('resumo')), height=120, key=f"mr_{row['id']}_{idx}")

        params_atuais = row.get("parametros", {})
        if isinstance(params_atuais, str):
            try:
                params_atuais = json.loads(params_atuais)
            except Exception:
                params_atuais = {}

        with st.expander("⚙️ Opções Avançadas (Dados Técnicos / JSON)"):
            st.caption("Esta secção é destinada a configurações estruturadas avançadas.")
            params_txt = json.dumps(params_atuais, ensure_ascii=False, indent=2)
            novos_params_txt = st.text_area("Parâmetros estruturados", value=params_txt, height=100, key=f"mp_{row['id']}_{idx}")
            itens_atuais = normalizar_itens(row.get("itens")) if "itens" in row.index else None
            novos_itens_txt = None
            if itens_atuais is not None:
                novos_itens_txt = st.text_area("Tratamento / achados / retornos (JSON)",
                                               value=json.dumps(itens_atuais, ensure_ascii=False, indent=2),
                                               height=160, key=f"mi_{row['id']}_{idx}")
            else:
                st.caption("A tabela ainda não tem a coluna `itens` (ver aviso na aba Adicionar Registo).")

        col_f1, col_f2 = st.columns([1, 1])
        with col_f1:
            btn_salvar_edit = st.form_submit_button("💾 Guardar Alterações", use_container_width=True, type="primary")

        if btn_salvar_edit:
            erros = []
            try:
                novos_params = json.loads(novos_params_txt)
            except Exception as e:
                erros.append(f"Parâmetros: {e}")
                novos_params = None
            novos_itens = None
            if novos_itens_txt is not None:
                try:
                    novos_itens = normalizar_itens(json.loads(novos_itens_txt))
                except Exception as e:
                    erros.append(f"Tratamento/achados/retornos: {e}")

            if erros:
                st.error("Nada foi salvo. Corrija o JSON: " + " | ".join(erros))
            elif not novo_paciente.strip():
                st.error("Informe o nome do paciente.")
            elif atualizar_registro(id_registro=row['id'], paciente=novo_paciente.strip(), data=nova_data.isoformat(),
                                    medico=novo_medico, tipo_documento=novo_tipo, resumo=novo_resumo,
                                    parametros=novos_params, itens=novos_itens):
                st.toast("Registo atualizado com sucesso!", icon="✅")
                st.rerun()


with tab2:
    df = carregar_historico()

    if not df.empty and "paciente" in df.columns:
        pacientes = sorted([str(p).strip() for p in df["paciente"].dropna().unique() if str(p).strip()])

        if not pacientes:
            st.warning("Nenhum paciente/pet válido foi encontrado no histórico.")
        else:
            col_filtro1, col_filtro2, col_filtro3 = st.columns([2, 2, 1.5])
            with col_filtro1:
                paciente_sel = st.selectbox("🐶 Selecione o Pet/Paciente:", pacientes,
                                            index=pacientes.index(nome_perfil) if nome_perfil in pacientes else 0)
            with col_filtro2:
                busca = st.text_input("🔍 Procurar:")
            with col_filtro3:
                ordem_ordem = st.selectbox("⏳ Ordem:", ["Cronológica (Mais antigo)", "Recentes Primeiro"])

            ordem_asc = (ordem_ordem == "Cronológica (Mais antigo)")

            df['data_dt'] = converter_coluna_data(df['data'])
            configurar_catalogo_parametros(carregar_catalogo_parametros(paciente_sel))
            especie_hist = especie_do_paciente(paciente_sel)
            df_filtrado = df[df["paciente"].astype(str).str.strip() == paciente_sel].sort_values(by="data_dt", ascending=ordem_asc)
            df_filtrado = df_filtrado[~df_filtrado["tipo_documento"].astype(str).str.contains(TIPO_FAIXA, case=False, na=False)]

            if busca:
                df_filtrado = df_filtrado[
                    df_filtrado['medico'].astype(str).str.contains(busca, case=False, na=False) |
                    df_filtrado['resumo'].astype(str).str.contains(busca, case=False, na=False) |
                    df_filtrado['tipo_documento'].astype(str).str.contains(busca, case=False, na=False)
                ]

            st.markdown("<br>", unsafe_allow_html=True)
            col_met1, col_met2, col_met3 = st.columns(3)
            col_met1.metric("Registos", len(df_filtrado))
            col_met2.metric("Locais/Clínicas", df_filtrado['medico'].nunique())

            df_csv = df_filtrado.drop(columns=['data_dt'], errors='ignore').copy()
            df_csv['data'] = df_csv['data'].map(formatar_data_br)
            csv = df_csv.to_csv(index=False, sep=";").encode('utf-8-sig')
            json_backup = gerar_backup_json(df.drop(columns=['data_dt'], errors='ignore'))

            with col_met3:
                st.download_button(
                    label="📥 Baixar CSV",
                    data=csv,
                    file_name=f"historico_{paciente_sel}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                if json_backup:
                    st.download_button(
                        label="🛡️ Backup (JSON)",
                        data=json_backup,
                        file_name=f"backup_completo_{_hoje_br().strftime('%d_%m_%Y')}.json",
                        mime="application/json",
                        use_container_width=True
                    )

            st.markdown("---")

            _grupos_dup = grupos_duplicados(df, paciente_sel)
            _n_rep = sum(len(g) - 1 for g in _grupos_dup)
            with st.expander(f"🧹 Verificar registos duplicados ({_n_rep} repetido(s) em {len(_grupos_dup)} grupo(s))"
                             if _grupos_dup else "🧹 Verificar registos duplicados (nenhum encontrado)"):
                if not _grupos_dup:
                    st.success("Nenhum registo repetido para este paciente.")
                else:
                    st.caption("Cada grupo reúne registos com a mesma data e valores praticamente iguais. "
                               "A primeira linha é a cópia mais completa e fica; as demais são as repetidas. "
                               "Baixe o 🛡️ Backup (JSON) antes de apagar.")
                    _ok_dup = st.checkbox("Confirmo que quero apagar os registos marcados como repetidos",
                                          key=f"chk_dup_{paciente_sel}")
                    for _n_g, _g in enumerate(_grupos_dup, start=1):
                        st.markdown(f"**Grupo {_n_g}** · {formatar_data_br(_g[0].get('data'))}")
                        _linhas = [{"Ação": "✅ manter" if _k == 0 else "🗑️ apagar", "ID": _r.get("id"),
                                    "Tipo": _s(_r.get("tipo_documento")), "Clínica/Médico": _s(_r.get("medico")),
                                    "Valores": len(_assinatura_valores(_r.get("parametros"))),
                                    "Salvo em": _s(_r.get("created_at"))[:16].replace("T", " ")}
                                   for _k, _r in enumerate(_g)]
                        st.dataframe(pd.DataFrame(_linhas), hide_index=True, use_container_width=True)
                        _nomes_g = {n for _r in _g for n in normalizar_parametros(_r.get("parametros"))}
                        if _nomes_g and _nomes_g <= set(_PARAMS_ACOMPANHAMENTO):
                            st.caption("⚠️ Só aferições (peso, pressão...): podem ser medições legítimas repetidas no mesmo dia. "
                                       "Confira antes de apagar.")
                        if st.button(f"🗑️ Apagar {len(_g) - 1} repetido(s) do grupo {_n_g}", key=f"btn_dup_{paciente_sel}_{_g[0].get('id')}"):
                            if _ok_dup:
                                _apagados = sum(1 for _r in _g[1:] if excluir_registro(_r.get("id")))
                                st.toast(f"{_apagados} registo(s) repetido(s) apagado(s).", icon="🧹")
                                st.rerun()
                            else:
                                st.warning("Marque 'Confirmo' antes de apagar.")

            if df_filtrado.empty:
                st.warning("Nenhum registo encontrado com essa palavra.")
            else:
                chave_lim = f"hist_limite_{paciente_sel}_{ordem_ordem}_{busca}"
                limite = st.session_state.get(chave_lim, 15)
                for idx, row in df_filtrado.head(limite).iterrows():
                    data_formatada = formatar_data_br(row['data'])

                    with st.container(border=True):
                        col_texto, col_botoes = st.columns([5, 2])

                        with col_texto:
                            st.subheader(f"🗓️ {data_formatada} - {row['tipo_documento']}")
                            st.markdown(f"**🏥 Clínica/Médico:** {_s(row.get('medico')) or '—'}")
                            st.markdown(f"**📝 Detalhes:** {_s(row.get('resumo')) or '—'}")
                            _vals = tabela_conferencia(row.get("parametros"), especie_hist)
                            if not _vals.empty:
                                _eh_exame = not re.search(r"nutri|medicament|lembrete|receita|consulta", str(row["tipo_documento"]), re.I)
                                _cols = list(_vals.columns.drop("Alerta")) if _eh_exame else ["Parâmetro", "Resultado", "Unidade"]
                                with st.expander(f"📊 Valores registados ({len(_vals)})"):
                                    st.dataframe(_vals[_cols], hide_index=True, use_container_width=True)
                            for _tit, _dft in tabelas_itens(row.get("itens")).items():
                                with st.expander(f"{_tit} ({len(_dft)})"):
                                    st.dataframe(_dft, hide_index=True, use_container_width=True)
                            _fotos_h = normalizar_itens(row.get("itens")).get("fotos") or []
                            if _fotos_h:
                                with st.expander(f"🖼️ Álbum do evento ({len(_fotos_h)} mídia(s))"):
                                    _cols_fh = st.columns(min(3, len(_fotos_h)))
                                    for _kf, _fh in enumerate(_fotos_h):
                                        _uf = url_midia_storage(_fh)
                                        with _cols_fh[_kf % 3]:
                                            if _uf and _fh.get("tipo") == "video":
                                                st.video(_uf)
                                            elif _uf:
                                                st.image(_uf, caption=_fh.get("legenda") or _fh.get("nome"), use_container_width=True)

                        with col_botoes:
                            st.write("")
                            if st.button("✏ Editar", key=f"btn_modal_edit_{row['id']}_{idx}"):
                                modal_editar_registro(row, idx)

                            st.write("")

                            key_chk = f"chk_{row['id']}_{idx}"
                            key_btn = f"excluir_{row['id']}_{idx}"

                            if st.button("🗑️ Apagar", key=key_btn, help="Marque a caixa abaixo para apagar"):
                                if st.session_state.get(key_chk, False):
                                    remover_midias_storage(normalizar_itens(row.get("itens")).get("fotos") or [])
                                    if excluir_registro(row['id']):
                                        st.toast("Registo apagado!", icon="🗑️")
                                        st.rerun()
                                else:
                                    st.warning("Marque 'Confirmar' 👇")

                            st.checkbox("Confirmar", key=key_chk)

                if len(df_filtrado) > limite:
                    st.caption(f"Mostrando {limite} de {len(df_filtrado)} registos.")
                    if st.button("⬇️ Mostrar mais", use_container_width=True, key="hist_mais"):
                        st.session_state[chave_lim] = limite + 15
                        st.rerun()

    else:
        st.info("O histórico está vazio. Adicione um novo registo!")

    with st.expander("♻️ Restaurar um backup (JSON)"):
        st.caption("Envie o arquivo gerado por **🛡️ Backup (JSON)**. Só entram os registros que ainda não existem; nada é apagado.")
        arq_backup = st.file_uploader("Arquivo de backup", type=["json"], key="restaurar_arquivo")
        if arq_backup:
            try:
                novos = registros_a_restaurar(arq_backup.getvalue().decode("utf-8-sig"), carregar_historico())
            except Exception as e:
                st.error(f"Não consegui ler o backup: {e}")
            else:
                if not novos:
                    st.success("Todos os registros deste backup já estão no banco.")
                else:
                    st.write(f"**{len(novos)}** registro(s) serão adicionados.")
                    st.dataframe(pd.DataFrame(novos)[["paciente", "data", "tipo_documento"]], hide_index=True, use_container_width=True)
                    if st.button("♻️ Restaurar agora", type="primary", key="restaurar_confirmar"):
                        ok, erros = restaurar_registros(novos)
                        if erros:
                            st.error(f"{ok} restaurado(s), {len(erros)} com erro: {erros[0]}")
                        else:
                            st.success(f"{ok} registro(s) restaurado(s).")

# ==========================================
# SEPARADOR 3: LEMBRETES
# ==========================================
with tab3:
    st.subheader(f"🐾 Lembretes para o {nome_perfil}")
    st.write("Agende a troca da coleira, vacinas ou medicamentos.")

    with st.container(border=True):
        with st.form("form_lembrete"):
            item = st.text_input("O que o pet precisa? (Ex: Coleira Seresto, Vacina V10)")

            col_d, col_h = st.columns(2)
            with col_d:
                data_lembrete = st.date_input("🗓️ Data", value=_hoje_br(), format="DD/MM/YYYY")
            with col_h:
                hora_lembrete = st.time_input("⏰ Horário", value=datetime.time(12, 0))

            notas = st.text_area("📝 Observações (Ex: Dar com a ração)")

            salvar_lembrete = st.form_submit_button("Criar Lembrete 🔔", use_container_width=True)

        if salvar_lembrete:
            if item.strip():
                notas_hora = f"⏰ {hora_lembrete.strftime('%H:%M')}" + (f" · {notas}" if notas.strip() else "")
                if salvar_registro(nome_perfil, str(data_lembrete), "Veterinário / Casa", f"Lembrete: {item.strip()}", notas_hora, {}):
                    st.success("Lembrete salvo! Use os botões abaixo para ativar o alarme no telemóvel.")
            else:
                st.warning("Por favor, preencha o nome do medicamento ou coleira.")

    todos_lemb = lembretes_do_paciente(carregar_historico(), nome_perfil)
    proximos = [x for x in todos_lemb if x["data"] >= _hoje_br()]
    passados = [x for x in todos_lemb if x["data"] < _hoje_br()]
    st.markdown(f"#### 📅 Próximos lembretes ({len(proximos)})")
    if not proximos:
        st.info("Nenhum lembrete futuro.")
    for x in proximos:
        inicio = datetime.datetime.combine(x["data"], x["hora"])
        titulo = f"🐶 Cuidar do {nome_perfil}: {x['item']}"
        with st.container(border=True):
            c_t, c_g, c_i, c_d = st.columns([3, 1.3, 1.3, 1.1])
            dias = (x["data"] - _hoje_br()).days
            quando = "hoje" if dias == 0 else "amanhã" if dias == 1 else f"em {dias} dias"
            c_t.markdown(f"**{x['item']}**  \n{x['data'].strftime(FORMATO_DATA_BR)} às {x['hora'].strftime('%H:%M')} · {quando}"
                         + (f"  \n{x['notas']}" if x["notas"] else ""))
            c_g.link_button("Google Agenda", link_google_agenda(titulo, inicio, x["notas"]), use_container_width=True)
            c_i.download_button("iPhone / outros", data=gerar_ics(titulo, inicio, x["notas"]), file_name=f"lembrete_{x['id']}.ics",
                                mime="text/calendar", key=f"ics_{x['id']}", use_container_width=True)
            if c_d.button("🗑️ Apagar", key=f"del_lemb_{x['id']}", use_container_width=True):
                st.session_state["apagar_lembrete"] = x["id"]
            if st.session_state.get("apagar_lembrete") == x["id"]:
                if st.button("Confirmar exclusão", key=f"conf_lemb_{x['id']}", type="primary"):
                    if excluir_registro(x["id"]):
                        st.session_state.pop("apagar_lembrete", None)
                        st.rerun()
    if passados:
        with st.expander(f"🕓 Lembretes passados ({len(passados)})"):
            st.dataframe(pd.DataFrame([{"Data": x["data"].strftime(FORMATO_DATA_BR), "Lembrete": x["item"], "Observações": x["notas"]}
                                       for x in reversed(passados)]), hide_index=True, use_container_width=True)

# ==========================================
# SEPARADOR 4: DASHBOARD DE EXAMES (análise local, sem IA)
# ==========================================
with tab4:
    st.markdown("### 📈 Painel Clínico Avançado")

    df_dash_raw = carregar_historico()
    pacientes_dash = []
    if not df_dash_raw.empty and {"parametros", "paciente"}.issubset(df_dash_raw.columns):
        pacientes_dash = sorted({str(p).strip() for p in df_dash_raw["paciente"].dropna() if str(p).strip()})

    if not pacientes_dash:
        st.info("Ainda não há exames com valores numéricos. Digitalize um exame na aba **Adicionar Registo**.")
    else:
        idx_dash = pacientes_dash.index(nome_perfil) if nome_perfil in pacientes_dash else 0
        paciente_dash_sel = st.selectbox("🐶 Selecione o Paciente:", pacientes_dash, index=idx_dash, key="dash_paciente")
        configurar_catalogo_parametros(carregar_catalogo_parametros(paciente_dash_sel))

        especie_dash = especie_do_paciente(paciente_dash_sel)
        nome_especie = "gatos" if especie_dash == "gato" else "cães"
        df_ex = montar_df_exames(
            df_dash_raw[df_dash_raw["paciente"].astype(str).str.strip() == paciente_dash_sel], especie_dash
        )

        # Datas futuras em registros de exame costumam indicar erro de digitação/coleta.
        # Não entram nas curvas até serem corrigidas no Histórico.
        if not df_ex.empty:
            hoje_ref_dash = _hoje_br()
            mascara_futura = df_ex["data"].dt.date > hoje_ref_dash
            n_futuras = int(mascara_futura.sum())
            if n_futuras:
                st.warning(f"{n_futuras} resultado(s) têm data futura em relação a {hoje_ref_dash.strftime(FORMATO_DATA_BR)}. Foram temporariamente excluídos das curvas; confira a data em Histórico → Editar.")
                df_ex = df_ex.loc[~mascara_futura].copy()
            repetidas_dia = df_ex.groupby(["data", "parametro"]).size()
            n_grupos_repetidos = int((repetidas_dia > 1).sum())
            if n_grupos_repetidos:
                st.info(f"{n_grupos_repetidos} combinação(ões) de parâmetro/data têm mais de uma medição. Todas as leituras são preservadas; os cálculos de tendência usam a mediana de cada data para evitar contar várias aferições do mesmo dia como dias diferentes.")
            series_curta = int((df_ex.groupby("parametro")["data"].nunique() < 2).sum())
            if series_curta:
                st.caption(f"ℹ️ {series_curta} parâmetro(s) têm apenas uma data de medição. Eles aparecem no painel, mas ainda não permitem avaliar evolução temporal.")

        df_pac_dash = df_dash_raw[df_dash_raw["paciente"].astype(str).str.strip() == paciente_dash_sel].copy()
        with st.expander("🔍 Conferir os últimos registros salvos (diagnóstico)"):
            st.caption("Se o registro novo aparece aqui com “Tem peso?” = — ou 0 parâmetros, ele foi salvo sem o peso. "
                       "Corrija em **Histórico → Editar**. Se nem aparece aqui, use **🔄 Atualizar dados** na barra lateral.")
            df_pac_dash["_dt"] = converter_coluna_data(df_pac_dash["data"])
            ult = df_pac_dash.sort_values("_dt", ascending=False).head(8)
            st.dataframe(pd.DataFrame({
                "Data": ult["data"].map(formatar_data_br),
                "Tipo": ult["tipo_documento"],
                "Nº de parâmetros": ult["parametros"].map(lambda x: len(normalizar_parametros(x))),
                "Tem peso?": ult["parametros"].map(lambda x: "✅" if "Peso" in normalizar_parametros(x) else "—"),
            }), hide_index=True, use_container_width=True)

        if df_ex.empty:
            st.info("Nenhum parâmetro numérico foi extraído nos registos deste paciente ainda.")
        else:
            st.caption(
                f"📄 Usa a faixa de referência impressa no laudo; quando não há, usa valores padrão para {nome_especie} "
                f"(definido pelo campo *Espécie / Raça* do perfil). Esta aba não chama a IA, exceto nos botões opcionais."
            )
            hoje_dash = _hoje_br()
            periodo_sel = st.radio("🗓️ Período", ["Tudo", "Últimos 12 meses", "Últimos 6 meses", "Últimos 3 meses", "Personalizado"],
                                   horizontal=True, key=f"dash_periodo_{paciente_dash_sel}")
            if periodo_sel != "Tudo":
                lim_min, lim_max = df_ex["data"].min().date(), max(df_ex["data"].max().date(), hoje_dash)
                if periodo_sel == "Personalizado":
                    faixa_p = st.date_input("Intervalo", value=(lim_min, lim_max), min_value=lim_min, max_value=lim_max,
                                            format="DD/MM/YYYY", key=f"dash_intervalo_{paciente_dash_sel}")
                    d_ini_p, d_fim_p = faixa_p if isinstance(faixa_p, (tuple, list)) and len(faixa_p) == 2 else (lim_min, lim_max)
                else:
                    dias_p = {"Últimos 12 meses": 365, "Últimos 6 meses": 183, "Últimos 3 meses": 92}[periodo_sel]
                    d_ini_p, d_fim_p = hoje_dash - datetime.timedelta(days=dias_p), hoje_dash
                df_per = df_ex[(df_ex["data"].dt.date >= d_ini_p) & (df_ex["data"].dt.date <= d_fim_p)]
                if df_per.empty:
                    st.warning("Nenhum exame neste período: mostrando todo o histórico.")
                else:
                    df_ex = df_per
                    st.caption(f"Período: {d_ini_p.strftime('%d/%m/%Y')} a {d_fim_p.strftime('%d/%m/%Y')} · "
                               f"{df_ex['data'].nunique()} data(s) de exame")
            df_ex_completo = df_ex
            grupos_presentes = [g for g in _ORDEM_GRUPOS if (df_ex_completo["grupo"] == g).any()]
            grupo_sel = st.radio("📂 Grupo de parâmetros", ["Todos"] + grupos_presentes, horizontal=True,
                                 key=f"dash_grupo_{paciente_dash_sel}")
            if grupo_sel != "Todos":
                df_ex = df_ex_completo[df_ex_completo["grupo"] == grupo_sel]
            n_unicos = int((df_ex.groupby("parametro").size() == 1).sum())
            st.caption(f"{df_ex['parametro'].nunique()} parâmetros neste grupo · {n_unicos} com uma única medição "
                       "(aparecem como um ponto, sem linha, até haver um 2º exame).")
            aba_geral, aba_expl, aba_tend, aba_timeline, aba_comp, aba_mini, aba_tabela = st.tabs(
                ["🌐 Visão geral", "🔎 Explorador de parâmetros", "📉 Tendências", "🧭 Linha do tempo clínica",
                 "🔀 Comparar datas", "🧩 Gráfico de cada exame", "📅 Tabela completa"]
            )
            tend = analisar_tendencias(df_ex, hoje_dash)
            trat_dash = montar_tratamentos(df_pac_dash)
            alertas_d = alertas_dashboard(tend)

            # ---------- VISÃO GERAL ----------
            with aba_geral:
                resumo_df = resumo_ultimos_exames(df_ex)
                fora = int(resumo_df["status"].isin(["abaixo", "acima"]).sum())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Datas de exame", int(df_ex["data"].nunique()))
                m2.metric("Parâmetros", len(resumo_df))
                m3.metric("Fora da faixa (último exame)", fora)
                m4.metric("Piorando", len(alertas_d["piorando"]))
                if alertas_d["piorando"] or alertas_d["persistente"] or alertas_d["desatualizado"]:
                    with st.expander("⚠️ Pontos de atenção", expanded=bool(alertas_d["piorando"])):
                        for titulo_a, chave_a in (("🔴 Piorando", "piorando"), ("🟠 Fora da faixa de forma persistente", "persistente"),
                                                  ("⏰ Sem medição recente", "desatualizado")):
                            if alertas_d[chave_a]:
                                st.markdown(f"**{titulo_a}**")
                                for linha_a in alertas_d[chave_a][:8]:
                                    st.markdown(f"- {linha_a}")
                        st.caption("Detalhes e números na aba **📉 Tendências**.")

                st.markdown("#### 🩺 Situação atual")
                st.dataframe(resumo_df.drop(columns=["status"]), hide_index=True, use_container_width=True)

                st.markdown("#### 📈 Gráficos: escolha o que quer ver")
                st.caption("Nada é desenhado até você escolher. Assim a página fica leve no celular e os botões ficam ao alcance.")
                nomes_pressao = nomes_pressao_presentes(df_ex)
                OPC_PRESSAO = "🩺 Pressão arterial (tabela por dia)"
                opcoes_graf = ([OPC_PRESSAO] if nomes_pressao else []) + sorted(
                    p_ for p_ in df_ex["parametro"].unique() if p_ not in nomes_pressao)
                escolha_graf = st.selectbox("Parâmetro", opcoes_graf, index=None, placeholder="Escolha um parâmetro para exibir",
                                            key=f"dash_graf_{paciente_dash_sel}")
                if escolha_graf == OPC_PRESSAO:
                    st.dataframe(tabela_medidas_diarias(df_ex, nomes_pressao), hide_index=True, use_container_width=True,
                                 column_config={"Média": st.column_config.NumberColumn(format="%.1f"),
                                                "Mediana": st.column_config.NumberColumn(format="%.1f")})
                    st.caption("Cada linha resume um dia: média e mediana de todas as aferições (mmHg). "
                               "A coluna “Valores do dia” mostra cada aferição, na ordem em que foi salva.")
                    if st.checkbox("Mostrar também como gráfico", key=f"dash_graf_pa_{paciente_dash_sel}"):
                        st.plotly_chart(construir_fig_serie(df_ex, nomes_pressao, "mmHg"), use_container_width=True)
                elif escolha_graf:
                    g_graf = df_ex[df_ex["parametro"] == escolha_graf]
                    unid_graf = str(g_graf["unidade"].iloc[-1] or "")
                    st.plotly_chart(construir_fig_serie(df_ex, [escolha_graf], unid_graf), use_container_width=True)
                    with st.expander("📅 Medições por dia (média e mediana)"):
                        st.dataframe(tabela_medidas_diarias(df_ex, [escolha_graf]), hide_index=True, use_container_width=True)

                st.markdown("#### 🔀 Comparar vários exames na mesma escala")
                todos_params = sorted(df_ex["parametro"].unique())
                chave_sel_multi = f"dash_multi_{paciente_dash_sel}"
                _limpar_multiselect(chave_sel_multi, todos_params)
                selecionados = st.multiselect("Parâmetros no gráfico", todos_params, key=chave_sel_multi,
                                              placeholder="Escolha dois ou mais parâmetros para comparar")
                if selecionados:
                    modo_txt = st.radio(
                        "Escala do gráfico",
                        ["Faixa de referência (0 = mínimo, 1 = máximo)", "Variação % desde a 1ª medição"],
                        horizontal=True, key=f"dash_escala_{paciente_dash_sel}",
                    )
                    modo_ref = modo_txt.startswith("Faixa")
                    fig_geral, ignorados = construir_fig_evolucao(df_ex, selecionados, modo_ref)
                    if len(ignorados) == len(selecionados):
                        st.info("Nenhum dos parâmetros escolhidos tem faixa de referência. Use a escala de variação %.")
                    else:
                        st.plotly_chart(fig_geral, use_container_width=True)
                    if ignorados:
                        st.caption("⚠️ Sem faixa de referência, por isso não cabem nesta escala: " + ", ".join(ignorados) +
                                   ". Troque a escala para **Variação %** para vê-los aqui, ou veja cada um na aba "
                                   "**🧩 Gráfico de cada exame**.")

            # ---------- TENDÊNCIAS ----------
            with aba_tend:
                st.caption("Compara a 1ª e a última medição de cada parâmetro no período escolhido. "
                           "“Evolução” diz se o valor está se aproximando ou se afastando da faixa saudável; "
                           "“Tendência” é só a direção do valor (±5% conta como estável).")
                t1, t2, t3, t4 = st.columns(4)
                t1.metric("🔴 Piorando", len(alertas_d["piorando"]))
                t2.metric("🟢 Melhorando", len(alertas_d["melhorando"]))
                t3.metric("🟠 Fora há 2+ medições", int((tend["fora_seguidas"] >= 2).sum()))
                t4.metric("⏰ Sem medição recente", len(alertas_d["desatualizado"]))
                so_atencao = st.checkbox("Mostrar só o que pede atenção (piorando ou fora da faixa)",
                                         key=f"tend_atencao_{paciente_dash_sel}")
                tv = tend[tend["evolucao"].isin(["piorando", "fora_estavel"])] if so_atencao else tend
                if tv.empty:
                    st.success("Nada pede atenção neste período. ✅")
                else:
                    st.dataframe(pd.DataFrame({
                        "Parâmetro": tv["parametro"], "Grupo": tv["grupo"], "Medições": tv["n"],
                        "Evolução": tv["evolucao"].map(ROTULO_EVOLUCAO), "Tendência": tv["tendencia"],
                        "Inicial": [f"{v:g} ({d.strftime('%d/%m/%y')})" for v, d in zip(tv["valor_ini"], tv["data_ini"])],
                        "Atual": [f"{v:g} {u} ({d.strftime('%d/%m/%y')})".replace("  ", " ") for v, u, d in zip(tv["valor_fim"], tv["unidade"], tv["data_fim"])],
                        "Δ": [f"{x:+g}" if n_ > 1 else "—" for x, n_ in zip(tv["delta"], tv["n"])],
                        "Δ %": [f"{x:+.1f}%" if x is not None and not pd.isna(x) and n_ > 1 else "—" for x, n_ in zip(tv["delta_pct"], tv["n"])],
                        "Ritmo (%/mês)": [f"{x:+.1f}%" if x is not None and not pd.isna(x) else "—" for x in tv["inclinacao_mes"]],
                        "Dentro da faixa": [f"{x:.0f}%" if x is not None and not pd.isna(x) else "—" for x in tv["pct_dentro"]],
                        "Última há": [f"{d} dias" for d in tv["dias_desde"]],
                        "Histórico": tv["historico"],
                    }), hide_index=True, use_container_width=True,
                        column_config={"Histórico": st.column_config.LineChartColumn("Histórico", width="small")})
                    st.caption("“Ritmo” é a inclinação da reta de tendência (precisa de 3+ medições). "
                               "“Dentro da faixa” é a % de medições normais.")

            # ---------- LINHA DO TEMPO CLÍNICA ----------
            with aba_timeline:
                st.caption("Vários parâmetros no MESMO eixo de tempo, com os tratamentos embaixo: dá para ver o que "
                           "mudou depois de começar (ou parar) um medicamento. Pontos verdes = normais, vermelhos = fora da faixa.")
                todos_tl = sorted(df_ex["parametro"].unique())
                padrao_tl = [p for p in tend["parametro"] if int(tend.loc[tend["parametro"] == p, "n"].iloc[0]) >= 2][:4] or list(tend["parametro"])[:3]
                chave_tl = f"{paciente_dash_sel}_{grupo_sel}_{periodo_sel}"
                _limpar_multiselect(f"tl_params_{chave_tl}", todos_tl)
                sel_tl = st.multiselect("Parâmetros (até 6)", todos_tl, key=f"tl_params_{chave_tl}",
                                        placeholder="Escolha até 6 parâmetros")
                o1, o2, o3 = st.columns(3)
                tl_tend = o1.checkbox("Linha de tendência", key=f"tl_tend_{chave_tl}")
                tl_trat = o2.checkbox("Mostrar tratamentos", value=True, key=f"tl_trat_{chave_tl}")
                tl_even = o3.checkbox("Marcar consultas e receitas", value=True, key=f"tl_even_{chave_tl}")
                if len(sel_tl) > 6:
                    st.warning("Mostrando só os 6 primeiros parâmetros para o gráfico ficar legível.")
                    sel_tl = sel_tl[:6]
                if not sel_tl:
                    st.info("Selecione ao menos um parâmetro.")
                else:
                    lo_tl, hi_tl = df_ex["data"].min() - pd.Timedelta(days=30), max(df_ex["data"].max(), pd.Timestamp(hoje_dash)) + pd.Timedelta(days=45)
                    trat_tl = None
                    if tl_trat and not trat_dash.empty:
                        trat_tl = trat_dash[[(t["fim"] is not None and pd.Timestamp(t["fim"]) >= lo_tl and pd.Timestamp(t["inicio"]) <= hi_tl)
                                              for _, t in trat_dash.iterrows()]]
                    eventos_tl = []
                    if tl_even:
                        for _, rr in df_pac_dash.iterrows():
                            tp, dt_ev = str(rr.get("tipo_documento", "")), parse_data(rr.get("data"))
                            if dt_ev and lo_tl <= pd.Timestamp(dt_ev) <= hi_tl:
                                if re.search(r"receita", tp, re.I):
                                    eventos_tl.append((dt_ev, "💊"))
                                elif re.search(r"consulta", tp, re.I):
                                    eventos_tl.append((dt_ev, "🩺"))
                    fig_tl = construir_fig_timeline(df_ex, sel_tl, trat_tl, eventos_tl, tl_tend)
                    if fig_tl is not None:
                        st.plotly_chart(fig_tl, use_container_width=True)
                    legenda = "Linha cinza tracejada = hoje. 💊 receita · 🩺 consulta."
                    if tl_trat and trat_dash.empty:
                        legenda += " Para ver tratamentos aqui, leia receitas com a IA (aba Adicionar Registo) ou cadastre em Medicamentos."
                    st.caption(legenda)

            # ---------- COMPARAR DATAS ----------
            with aba_comp:
                datas_cmp = sorted(df_ex["data"].dt.date.unique())
                if len(datas_cmp) < 2:
                    st.info("É preciso ter exames em pelo menos duas datas para comparar.")
                else:
                    chave_cmp = f"{paciente_dash_sel}_{grupo_sel}_{periodo_sel}"
                    ca, cb = st.columns(2)
                    d_a = ca.selectbox("📅 Data A (antes)", datas_cmp, index=len(datas_cmp) - 2,
                                       format_func=lambda d: d.strftime(FORMATO_DATA_BR), key=f"cmp_a_{chave_cmp}")
                    d_b = cb.selectbox("📅 Data B (depois)", datas_cmp, index=len(datas_cmp) - 1,
                                       format_func=lambda d: d.strftime(FORMATO_DATA_BR), key=f"cmp_b_{chave_cmp}")
                    df_cmp, so_a, so_b = comparar_datas(df_ex, d_a, d_b)
                    if df_cmp.empty:
                        st.info("Nenhum parâmetro foi medido nas duas datas escolhidas.")
                    else:
                        k1, k2, k3 = st.columns(3)
                        k1.metric("🟢 Melhoraram", int((df_cmp["resultado"] == "🟢 melhorou").sum()))
                        k2.metric("🔴 Pioraram", int((df_cmp["resultado"] == "🔴 piorou").sum()))
                        k3.metric("Parâmetros comparados", len(df_cmp))
                        st.dataframe(pd.DataFrame({
                            "Parâmetro": df_cmp["parametro"], "Grupo": df_cmp["grupo"],
                            f"A ({d_a.strftime('%d/%m/%y')})": [f"{v:g}" for v in df_cmp["valor_a"]],
                            f"B ({d_b.strftime('%d/%m/%y')})": [f"{v:g} {u}".strip() for v, u in zip(df_cmp["valor_b"], df_cmp["unidade"])],
                            "Δ": [f"{x:+g}" for x in df_cmp["delta"]],
                            "Δ %": [f"{x:+.1f}%" if x is not None and not pd.isna(x) else "—" for x in df_cmp["delta_pct"]],
                            "Situação A → B": [f"{a_} → {b_}" for a_, b_ in zip(df_cmp["situacao_a"], df_cmp["situacao_b"])],
                            "Resultado": df_cmp["resultado"],
                        }), hide_index=True, use_container_width=True)
                    if so_a:
                        st.caption("Só medidos na data A: " + ", ".join(so_a))
                    if so_b:
                        st.caption("Só medidos na data B: " + ", ".join(so_b))

            # ---------- MINI-GRÁFICOS ----------
            with aba_mini:
                st.caption("Um gráfico por parâmetro, só dos que você escolher. A faixa verde é a referência saudável.")
                params_mini = sorted(df_ex["parametro"].unique())
                chave_mini = f"mini_params_{paciente_dash_sel}_{grupo_sel}_{periodo_sel}"
                _limpar_multiselect(chave_mini, params_mini)
                sel_mini = st.multiselect("Parâmetros", params_mini, key=chave_mini, placeholder="Escolha um ou mais parâmetros")
                todos_mini = st.checkbox(f"Mostrar todos os {len(params_mini)} parâmetros do filtro atual",
                                         key=f"mini_todos_{chave_mini}")
                if todos_mini and len(params_mini) > 12:
                    st.info("Há muitos parâmetros. Escolher um **grupo** acima (Hemograma, Urina...) deixa a página mais leve.")
                sel_mini = params_mini if todos_mini else sel_mini
                if sel_mini:
                    st.plotly_chart(construir_fig_mini(df_ex[df_ex["parametro"].isin(sel_mini)], colunas=min(2, len(sel_mini))),
                                    use_container_width=True)

            # ---------- EXPLORADOR DE PARÂMETROS ----------
            with aba_expl:
                chave_exp = f"{paciente_dash_sel}_{grupo_sel}_{periodo_sel}"
                todos_exp = sorted(df_ex["parametro"].unique())
                termo_exp = st.text_input("🔎 Buscar parâmetro", key=f"exp_busca_{chave_exp}",
                                          placeholder="Digite parte do nome: peso, creat, pressão, urina...")
                opcoes_exp = filtrar_parametros(todos_exp, termo_exp)
                st.caption(f"{len(opcoes_exp)} de {len(todos_exp)} parâmetros" +
                           (f" para “{termo_exp.strip()}”" if termo_exp.strip() else "") +
                           " · todos recebem a mesma análise: histórico por data, faixa, tendência e documento de origem.")
                if not opcoes_exp:
                    st.warning("Nenhum parâmetro encontrado. Tente outra parte do nome.")
                else:
                    sel_key = f"exp_param_{chave_exp}"
                    cat = tend[tend["parametro"].isin(opcoes_exp)].reset_index(drop=True)
                    df_cat = pd.DataFrame({
                        "Parâmetro": cat["parametro"], "Grupo": cat["grupo"], "Medições": cat["n"],
                        "Última data": [d.strftime(FORMATO_DATA_BR) for d in cat["data_fim"]],
                        "Último valor": [f"{v:g} {u}".strip() for v, u in zip(cat["valor_fim"], cat["unidade"])],
                        "Evolução": cat["evolucao"].map(ROTULO_EVOLUCAO), "Histórico": cat["historico"]})
                    cfg_cat = {"Histórico": st.column_config.LineChartColumn("Histórico", width="small")}
                    ev_cat = None
                    with st.expander("📚 Catálogo de parâmetros — clique numa linha para abrir",
                                     expanded=bool(termo_exp.strip()) and len(opcoes_exp) > 1):
                        try:
                            ev_cat = st.dataframe(df_cat, hide_index=True, use_container_width=True, column_config=cfg_cat,
                                                  on_select="rerun", selection_mode="single-row",
                                                  key=f"exp_cat_{chave_exp}_{termo_exp.strip()}")
                        except TypeError:                       # Streamlit antigo, sem seleção de linhas
                            st.dataframe(df_cat, hide_index=True, use_container_width=True, column_config=cfg_cat)
                    if ev_cat is not None and ev_cat.selection.rows:
                        p_cat = cat["parametro"].iloc[ev_cat.selection.rows[0]]
                        if st.session_state.get(f"exp_cat_ult_{chave_exp}") != p_cat:
                            st.session_state[f"exp_cat_ult_{chave_exp}"] = p_cat
                            st.session_state[sel_key] = p_cat
                    if st.session_state.get(sel_key) not in opcoes_exp:
                        st.session_state.pop(sel_key, None)
                    param_sel = st.selectbox("📌 Parâmetro em análise", opcoes_exp, index=None,
                                             placeholder="Escolha um parâmetro para ver o gráfico", key=sel_key)
                    if param_sel is None:
                        st.info("Escolha um parâmetro na lista (ou clique numa linha do catálogo) para ver o gráfico e a análise.")
                    else:
                        g = df_ex[df_ex["parametro"] == param_sel].sort_values("data").reset_index(drop=True)
                        unid = str(g["unidade"].iloc[-1] or "")
                        origem = g["origem_ref"].iloc[-1]
                        ref_min0 = 0.0 if pd.isna(g["ref_min"].iloc[-1]) else float(g["ref_min"].iloc[-1])
                        ref_max0 = 0.0 if pd.isna(g["ref_max"].iloc[-1]) else float(g["ref_max"].iloc[-1])
                        ia_key = f"ia_ref_{paciente_dash_sel}_{param_sel}"
                        if origem == "—" and ia_key in st.session_state:
                            ref_min0, ref_max0 = st.session_state[ia_key]["min"], st.session_state[ia_key]["max"]
                            unid = unid or st.session_state[ia_key].get("unid", "")
                            origem = "IA"

                        with st.expander("⚙️ Faixa de referência: ajustar e guardar para este paciente"):
                            st.caption(ROTULO_ORIGEM.get(origem, "") + (
                                " — a do seu laboratório pode ser diferente." if origem == "padrão" else
                                " — confirme com o veterinário." if origem == "IA" else
                                " — preencha abaixo (ex.: peso ideal indicado pelo veterinário)." if origem == "—" else "."))
                            col_ref1, col_ref2 = st.columns(2)
                            with col_ref1:
                                ref_min = st.number_input("Mínimo saudável", value=ref_min0, step=0.1,
                                                          key=f"rmin_{paciente_dash_sel}_{param_sel}_{origem}")
                            with col_ref2:
                                ref_max = st.number_input("Máximo saudável", value=ref_max0, step=0.1,
                                                          key=f"rmax_{paciente_dash_sel}_{param_sel}_{origem}")
                            cb1, cb2, cb3 = st.columns(3)
                            if cb1.button("💾 Guardar faixa", key=f"btn_salvar_faixa_{chave_exp}_{param_sel}",
                                          disabled=not ref_valida(ref_min, ref_max), use_container_width=True,
                                          help="Fica salva no histórico e vale para todas as análises deste paciente."):
                                if salvar_registro(paciente_dash_sel, str(hoje_dash), "—", TIPO_FAIXA,
                                                   f"Faixa de referência de {param_sel}: {ref_min:g}–{ref_max:g} {unid}".strip(),
                                                   {param_sel: {"valor": None, "unidade": unid, "ref_min": ref_min, "ref_max": ref_max}}):
                                    st.toast("Faixa guardada!", icon="✅")
                                    st.rerun()
                            if origem == "personalizada" and cb2.button("🗑️ Remover faixa", key=f"btn_rem_faixa_{chave_exp}_{param_sel}",
                                                                        use_container_width=True):
                                if salvar_registro(paciente_dash_sel, str(hoje_dash), "—", TIPO_FAIXA,
                                                   f"Faixa personalizada de {param_sel} removida",
                                                   {param_sel: {"valor": None, "unidade": unid, "ref_min": None, "ref_max": None}}):
                                    st.rerun()
                            if origem == "—" and (tem_gemini or tem_groq):
                                if cb3.button("🤖 Sugerir (IA)", key=f"btn_ref_ia_{paciente_dash_sel}_{param_sel}", use_container_width=True):
                                    prompt_ref = (
                                        f"Forneça a faixa de referência saudável padrão na medicina veterinária ({nome_especie}) "
                                        f"para o exame '{param_sel}'. Retorne APENAS um JSON no formato exato: "
                                        '{"min": 10.5, "max": 25.0, "unid": "mg/dL"}'
                                    )
                                    try:
                                        resp_ref = executar_ia_com_fallback(prompt_ref, json_mode=True)
                                        st.session_state[ia_key] = {
                                            "min": float(para_numero(resp_ref.get("min")) or 0.0),
                                            "max": float(para_numero(resp_ref.get("max")) or 0.0),
                                            "unid": str(resp_ref.get("unid", "")),
                                        }
                                        st.rerun()
                                    except Exception as e:
                                        st.error(f"Não foi possível obter a faixa: {e}")

                        tem_faixa = ref_valida(ref_min, ref_max)
                        est = estatisticas_parametro(g, ref_min, ref_max)
                        valor_atual = float(g["valor"].iloc[-1])
                        valor_anterior = float(g["valor"].iloc[-2]) if len(g) > 1 else None
                        sufixo = f" {unid}" if unid.strip() else ""
                        situacao = classificar_valor(valor_atual, ref_min, ref_max)
                        linha_t = tend[tend["parametro"] == param_sel]

                        st.markdown(f"### {param_sel}")
                        st.caption(f"{g['grupo'].iloc[-1]} · {est['n']} medição(ões) · de {est['primeira'].strftime(FORMATO_DATA_BR)} "
                                   f"a {est['ultima'].strftime(FORMATO_DATA_BR)}" +
                                   (f" · faixa {ref_min:g}–{ref_max:g}{sufixo} ({ROTULO_ORIGEM.get(origem, origem)})" if tem_faixa
                                    else " · sem faixa de referência (defina acima para comparar)"))
                        q1, q2, q3, q4 = st.columns(4)
                        q1.metric(f"Último ({est['ultima'].strftime('%d/%m/%y')})", f"{valor_atual:g}{sufixo}",
                                  delta=f"{valor_atual - valor_anterior:+.2f} vs anterior" if valor_anterior is not None else None)
                        q2.metric("Situação", ROTULO_STATUS[situacao].split(" ", 1)[1] if situacao != "sem_ref" else "Sem faixa")
                        q3.metric("Variação total", f"{est['var_pct']:+.1f}%" if est["var_pct"] is not None and est["n"] > 1 else "—")
                        q4.metric("Evolução", ROTULO_EVOLUCAO[linha_t.iloc[0]["evolucao"]].split(" ", 1)[1] if not linha_t.empty else "—")

                        e1, e2, e3 = st.columns(3)
                        opt_tend = e1.checkbox("Linha de tendência", key=f"exp_tend_{chave_exp}")
                        opt_mm = e2.checkbox("Média móvel (3)", key=f"exp_mm_{chave_exp}")
                        opt_rot = e3.checkbox("Valores nos pontos", value=len(g) <= 12, key=f"exp_rot_{chave_exp}")
                        e4, e5 = st.columns(2)
                        opt_trat = e4.checkbox("Marcar início de tratamentos", value=True, key=f"exp_trat_{chave_exp}")
                        opt_even = e5.checkbox("Marcar consultas e receitas", key=f"exp_even_{chave_exp}")
                        lo_e, hi_e = g["data"].min() - pd.Timedelta(days=45), g["data"].max() + pd.Timedelta(days=45)
                        marcas_e = []
                        if opt_trat and not trat_dash.empty:
                            marcas_e = [(t_["inicio"], "💊 " + t_["medicamento"][:18]) for _, t_ in trat_dash.iterrows()
                                        if lo_e <= pd.Timestamp(t_["inicio"]) <= hi_e]
                        eventos_e = []
                        if opt_even:
                            for _, rr in df_pac_dash.iterrows():
                                tp, dt_ev = str(rr.get("tipo_documento", "")), parse_data(rr.get("data"))
                                if dt_ev and lo_e <= pd.Timestamp(dt_ev) <= hi_e:
                                    if re.search(r"receita", tp, re.I):
                                        eventos_e.append((dt_ev, "💊"))
                                    elif re.search(r"consulta", tp, re.I):
                                        eventos_e.append((dt_ev, "🩺"))
                        st.plotly_chart(construir_fig_parametro(g, unid, ref_min, ref_max, opt_tend, opt_mm, opt_rot, marcas_e, eventos_e),
                                        use_container_width=True, config=CONFIG_PLOTLY)
                        st.caption("Use os botões 1m/3m/6m/1a/tudo, arraste o mini-mapa embaixo ou dê zoom com a roda do mouse. "
                                   "Passe o cursor num ponto para ver a data, o Δ e o documento de origem.")

                        tab_med, tab_est, tab_sit, tab_ia = st.tabs(["📅 Medições por data", "📊 Estatísticas", "🎯 Situação atual", "🧠 Ajuda da IA"])

                        with tab_med:
                            dif_dias = g["data"].diff().dt.days
                            dfm = pd.DataFrame({
                                "Data": g["data"].dt.strftime(FORMATO_DATA_BR),
                                "Valor": [f"{v:g}{sufixo}" for v in g["valor"]],
                                "Situação": [ROTULO_STATUS[classificar_valor(v, ref_min, ref_max)] for v in g["valor"]],
                                "Δ vs anterior": [f"{d:+g}" if pd.notna(d) else "—" for d in g["valor"].diff()],
                                "Δ %": [f"{(v / a - 1) * 100:+.1f}%" if pd.notna(a) and a else "—"
                                        for v, a in zip(g["valor"], g["valor"].shift())],
                                "Dias desde a anterior": [f"{int(d)}" if pd.notna(d) else "—" for d in dif_dias],
                                "Documento de origem": g["documento"],
                            }).iloc[::-1]
                            st.dataframe(dfm, hide_index=True, use_container_width=True)
                            st.download_button("📥 Baixar este parâmetro (CSV)", data=dfm.to_csv(sep=";", index=False).encode("utf-8-sig"),
                                               file_name=f"{param_sel}_{paciente_dash_sel}.csv".replace(" ", "_"), mime="text/csv",
                                               use_container_width=True)

                        with tab_est:
                            def _fmt(x, f="{:.2f}"):
                                return f.format(x) if x is not None and not pd.isna(x) else "—"
                            st.dataframe(pd.DataFrame([
                                ("Medições", str(est["n"])),
                                ("Período", f"{est['primeira'].strftime(FORMATO_DATA_BR)} → {est['ultima'].strftime(FORMATO_DATA_BR)}"),
                                ("Mínimo", f"{est['min'][0]:g}{sufixo} em {est['min'][1].strftime(FORMATO_DATA_BR)}"),
                                ("Máximo", f"{est['max'][0]:g}{sufixo} em {est['max'][1].strftime(FORMATO_DATA_BR)}"),
                                ("Média", _fmt(est["media"]) + sufixo), ("Mediana", _fmt(est["mediana"]) + sufixo),
                                ("Desvio padrão", _fmt(est["desvio"])),
                                ("Coeficiente de variação", _fmt(est["cv"], "{:.1f}%")),
                                ("Intervalo médio entre medições", _fmt(est["intervalo_medio"], "{:.0f} dias")),
                                ("Maior intervalo sem medir", _fmt(est["maior_intervalo"], "{:.0f} dias")),
                                ("Medições dentro da faixa", _fmt(est["pct_dentro"], "{:.0f}%")),
                                ("Variação total", f"{est['var_total']:+g}{sufixo}" + (f" ({est['var_pct']:+.1f}%)" if est["var_pct"] is not None else "")),
                            ], columns=["Indicador", "Valor"]), hide_index=True, use_container_width=True)

                        with tab_sit:
                            col_info, col_gauge = st.columns([1.2, 1], gap="medium")
                            with col_info:
                                if situacao == "sem_ref":
                                    st.info("ℹ️ Defina a faixa de referência acima para ver a análise automática.")
                                elif situacao == "abaixo":
                                    st.error(f"**Atenção:** valor abaixo do normal (mín.: {ref_min:g}) ⬇️")
                                elif situacao == "acima":
                                    st.error(f"**Atenção:** valor acima do normal (máx.: {ref_max:g}) ⬆️")
                                else:
                                    st.success("**Excelente:** valor dentro dos parâmetros saudáveis! ✅")
                            with col_gauge:
                                if tem_faixa:
                                    limite_max_grafico = max(ref_max * 1.3, valor_atual * 1.2)
                                    passos = [{'range': [0, ref_min], 'color': "#ffb7a1"}, {'range': [ref_min, ref_max], 'color': "#a1ffb7"},
                                              {'range': [ref_max, limite_max_grafico], 'color': "#ff9494"}]
                                else:
                                    limite_max_grafico = valor_atual * 1.5 if valor_atual > 0 else 1
                                    passos = []
                                fig_gauge = go.Figure(go.Indicator(
                                    mode="gauge+number", value=valor_atual, number={'suffix': sufixo, 'font': {'size': 26}},
                                    gauge={'axis': {'range': [0, limite_max_grafico], 'tickwidth': 1}, 'bar': {'color': "rgba(0,0,0,0)"},
                                           'steps': passos, 'threshold': {'line': {'color': "#1f77b4", 'width': 6}, 'thickness': 0.8, 'value': valor_atual}}))
                                fig_gauge.update_layout(margin=dict(l=15, r=15, t=15, b=15), height=200)
                                st.plotly_chart(fig_gauge, use_container_width=True)

                        with tab_ia:
                            st.markdown(f"**O que significa o parâmetro '{param_sel}'?**")
                            st.caption("Esta é uma explicação geral gerada por IA. Para hipóteses vinculadas a artigos científicos, use a aba independente **🧬 Possíveis causas**.")
                            expl_key = f"expl_{param_sel}"
                            if expl_key not in st.session_state:
                                if st.button("Gerar Explicação Médica (usa IA)", use_container_width=True, key=f"btn_expl_{param_sel}"):
                                    with st.spinner("A gerar explicação geral..."):
                                        prompt_explica = (
                                            f"O utilizador está a ver o parâmetro sanguíneo/exame '{param_sel}' num dashboard veterinário. "
                                            "Explique de forma muito resumida (máximo 3 parágrafos curtos) o que é este parâmetro, "
                                            "qual a sua função no organismo do animal, e o que pode significar se estiver demasiado alto ou demasiado baixo."
                                        )
                                        try:
                                            st.session_state[expl_key] = executar_ia_com_fallback(prompt_explica, json_mode=False)
                                            st.rerun()
                                        except Exception as e:
                                            st.error(f"Erro ao gerar explicação: {e}")
                            else:
                                st.info(st.session_state[expl_key])

            # ---------- TABELA COMPLETA ----------
            with aba_tabela:
                tabela = df_ex.pivot_table(index="data", columns="parametro", values="valor", aggfunc="median").sort_index(ascending=False)
                st.caption("Dias com mais de uma medição do mesmo parâmetro mostram a mediana do dia.")
                tabela.index = [d.strftime(FORMATO_DATA_BR) for d in tabela.index]
                tabela.index.name = "Data"
                st.dataframe(tabela, use_container_width=True)
                st.download_button(
                    "📥 Baixar tabela (CSV para Excel)",
                    data=tabela.to_csv(sep=";", decimal=",").encode("utf-8-sig"),
                    file_name=f"exames_{paciente_dash_sel}.csv", mime="text/csv", use_container_width=True,
                )

# ==========================================
# SEPARADOR 8: POSSÍVEIS CAUSAS (LITERATURA CIENTÍFICA)
# ==========================================
with tab8:
    st.markdown("### 🧬 Possíveis causas: análise apoiada em literatura veterinária")
    st.caption("O painel pesquisa publicações no Europe PMC e usa a IA apenas para organizar hipóteses ligadas às fontes encontradas.")
    st.warning("Este recurso não estabelece diagnóstico nem substitui a avaliação veterinária. Um resultado fora da referência, isoladamente, não identifica a causa.")
    st.markdown("Diretriz de referência para avaliação renal: [IRIS Guidelines 2026](https://www.iris-kidney.com/iris-guidelines-1). O estadiamento renal exige diagnóstico confirmado e paciente clinicamente estável; não deve ser inferido de um único resultado isolado.")

    df_lit_raw = carregar_historico()
    if df_lit_raw.empty or not {"paciente", "parametros"}.issubset(df_lit_raw.columns):
        st.info("Ainda não há histórico disponível para pesquisar possíveis causas.")
    else:
        pacientes_lit = sorted({str(x).strip() for x in df_lit_raw["paciente"].dropna() if str(x).strip()})
        if not pacientes_lit:
            st.info("Não há pacientes cadastrados no histórico.")
        else:
            idx_lit = pacientes_lit.index(nome_perfil) if nome_perfil in pacientes_lit else 0
            paciente_lit = st.selectbox("🐾 Paciente", pacientes_lit, index=idx_lit, key="lit_paciente")
            configurar_catalogo_parametros(carregar_catalogo_parametros(paciente_lit))
            especie_lit = especie_do_paciente(paciente_lit)
            df_p_lit = df_lit_raw[df_lit_raw["paciente"].astype(str).str.strip() == paciente_lit].copy()
            df_ex_lit = montar_df_exames(df_p_lit, especie_lit)

            eventos_lit = extrair_eventos_comportamento(df_p_lit, dias=60)
            if df_ex_lit.empty and not eventos_lit:
                st.info("Não há parâmetros numéricos válidos nem ocorrências comportamentais recentes para este paciente.")
            else:
                resumo_lit = resumo_ultimos_exames(df_ex_lit) if not df_ex_lit.empty else pd.DataFrame()
                tend_lit = analisar_tendencias(df_ex_lit, _hoje_br()) if not df_ex_lit.empty else pd.DataFrame()
                mapa_tend = {r["parametro"]: r for _, r in tend_lit.iterrows()} if not tend_lit.empty else {}
                candidatos = []
                if not resumo_lit.empty:
                    for _, rr in resumo_lit.iterrows():
                        tr = mapa_tend.get(rr["Parâmetro"])
                        fora_ref = rr["status"] in ("abaixo", "acima")
                        tendencia_alerta = bool(tr is not None and tr["evolucao"] == "piorando" and int(tr["n"]) >= 2)
                        fora_persistente = bool(tr is not None and int(tr["fora_seguidas"]) >= 2)
                        if fora_ref or tendencia_alerta or fora_persistente:
                            candidatos.append(rr["Parâmetro"])
                todos_lit = sorted(df_ex_lit["parametro"].dropna().unique().tolist()) if not df_ex_lit.empty else []
                opcoes_lit = candidatos + [x for x in todos_lit if x not in candidatos]

                if candidatos:
                    st.markdown("**Parâmetros que merecem revisão**")
                    st.dataframe(resumo_lit[resumo_lit["Parâmetro"].isin(candidatos)][
                        ["Parâmetro", "Último valor", "Referência", "Situação", "Variação", "Data", "Medições"]
                    ], hide_index=True, use_container_width=True)
                elif not df_ex_lit.empty:
                    st.info("Nenhum parâmetro foi classificado fora da faixa atual ou como tendência de piora com os dados disponíveis. Você ainda pode analisar comportamento/dieta ou pesquisar qualquer parâmetro.")

                modo_lit = st.radio(
                    "Tipo de análise",
                    [
                        "🔀 Análise integrada completa (exames + comportamento + dieta + medicamentos)",
                        "🔬 Investigar um único parâmetro",
                    ],
                    key="lit_modo",
                )
                if modo_lit.startswith("🔀"):
                    renderizar_analise_integrada_completa(paciente_lit, especie_lit, df_ex_lit, df_p_lit, tend_lit)
                else:
                    if df_ex_lit.empty:
                        st.info("Não há parâmetros numéricos válidos para investigar isoladamente.")
                        parametro_lit = None
                    else:
                        col_param, col_btn = st.columns([3, 1])
                        with col_param:
                            parametro_lit = st.selectbox("Parâmetro para investigar", opcoes_lit, index=None,
                                                         placeholder="Escolha um parâmetro", key="lit_parametro")
                        if parametro_lit is None:
                            st.info("Escolha um parâmetro para ver o histórico e pesquisar a literatura.")
                    if parametro_lit is not None:
                        g_lit = df_ex_lit[df_ex_lit["parametro"] == parametro_lit].sort_values("data").reset_index(drop=True)
                        ultima_lit = g_lit.iloc[-1]
                        status_lit = classificar_valor(ultima_lit["valor"], ultima_lit["ref_min"], ultima_lit["ref_max"])
                        tendencia_linha = mapa_tend.get(parametro_lit)
                        hist_lit = [{
                            "data": pd.Timestamp(r["data"]).strftime(FORMATO_DATA_BR),
                            "valor": float(r["valor"]),
                            "unidade": str(r["unidade"] or ""),
                            "referencia_min": None if pd.isna(r["ref_min"]) else float(r["ref_min"]),
                            "referencia_max": None if pd.isna(r["ref_max"]) else float(r["ref_max"]),
                            "origem_referencia": str(r["origem_ref"]),
                        } for _, r in g_lit.iterrows()]
                        tend_ctx = {
                            "numero_de_dias_com_medicao": int(tendencia_linha["n"]) if tendencia_linha is not None else len(g_lit),
                            "evolucao": str(tendencia_linha["evolucao"]) if tendencia_linha is not None else "não calculada",
                            "tendencia_do_valor": str(tendencia_linha["tendencia"]) if tendencia_linha is not None else "não calculada",
                            "variacao_percentual": None if tendencia_linha is None or pd.isna(tendencia_linha["delta_pct"]) else float(tendencia_linha["delta_pct"]),
                            "fora_da_referencia_em_sequencia": int(tendencia_linha["fora_seguidas"]) if tendencia_linha is not None else 0,
                        }

                        unidades_param = sorted({str(u).strip() for u in g_lit["unidade"].dropna() if str(u).strip()})
                        unidades_mistas = len(unidades_param) > 1
                        if unidades_mistas:
                            st.error("Este parâmetro possui unidades diferentes no histórico. As séries foram separadas para evitar uma comparação matemática inválida. Escolha uma série com unidade consistente.")
                        if ("Urinária" in parametro_lit or "Urinário" in parametro_lit) and any(u.lower() == "g/dl" for u in unidades_param):
                            st.warning("Foi encontrada unidade g/dL em um parâmetro urinário. Confira a unidade original no laudo antes de interpretar o valor.")
                        st.markdown("#### Histórico observado")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Último resultado", f"{float(ultima_lit['valor']):g} {ultima_lit['unidade'] or ''}".strip())
                        c2.metric("Situação", ROTULO_STATUS[status_lit])
                        c3.metric("Medições", len(g_lit))
                        c4.metric("Datas distintas", g_lit["data"].nunique())
                        st.plotly_chart(
                            construir_fig_parametro(g_lit, str(ultima_lit["unidade"] or ""),
                                                     ultima_lit["ref_min"], ultima_lit["ref_max"],
                                                     tendencia=True, media_movel=False, rotulos=len(g_lit) <= 8),
                            use_container_width=True, config=CONFIG_PLOTLY
                        )
                        if g_lit["data"].nunique() < 2:
                            st.caption("Há apenas uma data de medição: não é possível avaliar uma tendência temporal confiável.")

                        with col_btn:
                            executar_busca_lit = st.button("🔎 Pesquisar literatura", type="primary",
                                                           use_container_width=True, key="lit_buscar",
                                                           disabled=unidades_mistas)

                        assinatura_lit = json.dumps({
                            "paciente": paciente_lit, "parametro": parametro_lit, "especie": especie_lit,
                            "status": status_lit, "historico": hist_lit,
                        }, ensure_ascii=False, sort_keys=True)
                        chave_lit = "lit_resultado_" + hashlib.sha1(assinatura_lit.encode("utf-8")).hexdigest()[:16]
                        if executar_busca_lit:
                            consulta_lit = termos_busca_veterinaria(parametro_lit, status_lit, especie_lit)
                            try:
                                with st.spinner("Consultando artigos científicos no Europe PMC..."):
                                    artigos_lit = buscar_artigos_europepmc(consulta_lit, limite=6)
                                st.session_state[chave_lit + "_artigos"] = artigos_lit
                                st.session_state.pop(chave_lit + "_analise", None)
                                if not artigos_lit:
                                    st.warning("A pesquisa não retornou artigos para esta combinação. Tente outro parâmetro ou consulte diretamente o PubMed.")
                                elif (tem_gemini or tem_groq) and any(a.get("resumo") for a in artigos_lit):
                                    with st.spinner("Relacionando os resultados ao que a literatura descreve..."):
                                        analise_lit = gerar_sintese_causas_literatura(
                                            "gato" if especie_lit == "gato" else "cão", parametro_lit,
                                            ROTULO_STATUS[status_lit], hist_lit, tend_ctx, artigos_lit
                                        )
                                    st.session_state[chave_lit + "_analise"] = analise_lit
                                elif not (tem_gemini or tem_groq):
                                    st.info("Os artigos foram recuperados. Configure GEMINI_API_KEY ou GROQ_API_KEY para gerar a síntese assistida por IA.")
                                else:
                                    st.warning("Os artigos recuperados não disponibilizaram resumos. Para evitar inferências a partir apenas dos títulos, não foi gerada uma lista de possíveis causas.")
                            except Exception as e:
                                st.error(f"Não foi possível concluir a pesquisa: {str(e)[:500]}")

                        artigos_salvos = st.session_state.get(chave_lit + "_artigos", [])
                        analise_salva = st.session_state.get(chave_lit + "_analise")
                        if artigos_salvos:
                            st.markdown("#### 📚 Publicações encontradas")
                            fontes_api_lit = sorted({str(a.get("_fonte_api")) for a in artigos_salvos if a.get("_fonte_api")})
                            if fontes_api_lit:
                                st.caption("Fonte de recuperação: " + " + ".join(fontes_api_lit))
                            if any("PubMed" in str(a.get("_fonte_api", "")) for a in artigos_salvos):
                                st.info("O Europe PMC não estava disponível ou não retornou resultados; os artigos foram recuperados pela API de reserva do PubMed.")
                            for i, art in enumerate(artigos_salvos, start=1):
                                with st.expander(f"[{i}] {art.get('titulo', 'Artigo sem título')} ({art.get('ano') or 's.d.'})"):
                                    meta = " · ".join(x for x in [art.get("autores", ""), art.get("revista", ""), art.get("ano", "")] if x)
                                    if meta:
                                        st.caption(meta)
                                    if art.get("resumo"):
                                        st.write(art["resumo"])
                                    else:
                                        st.caption("O registro recuperado não disponibiliza resumo no Europe PMC.")
                                    st.markdown(f"[Abrir publicação]({art['url']})")
                            if analise_salva:
                                st.markdown("---")
                                st.markdown("#### 🧭 Possíveis causas: síntese assistida por IA")
                                if isinstance(analise_salva, dict):
                                    interpretacao = analise_salva.get("interpretacao")
                                    if interpretacao:
                                        st.write(interpretacao)
                                    causas = analise_salva.get("possiveis_causas", [])
                                    if causas:
                                        for causa in causas:
                                            titulo_causa = causa.get("causa", "Hipótese não especificada") if isinstance(causa, dict) else str(causa)
                                            with st.expander(titulo_causa):
                                                if isinstance(causa, dict):
                                                    if causa.get("relacao_com_o_parametro"):
                                                        st.write(causa["relacao_com_o_parametro"])
                                                    if causa.get("evidencia"):
                                                        st.caption("Força da evidência indicada pela síntese: " + str(causa["evidencia"]))
                                                    if causa.get("o_que_diferenciar"):
                                                        st.markdown("**O que ajuda a diferenciar:** " + str(causa["o_que_diferenciar"]))
                                                    ids_fontes = causa.get("fontes", [])
                                                    if ids_fontes:
                                                        fontes_validas = [artigos_salvos[int(j)-1] for j in ids_fontes
                                                                          if str(j).isdigit() and 1 <= int(j) <= len(artigos_salvos)]
                                                        if fontes_validas:
                                                            st.markdown("**Fontes:**")
                                                            for fonte in fontes_validas:
                                                                st.markdown(f"- [{fonte.get('titulo','Publicação')}]({fonte['url']}) ({fonte.get('ano') or 's.d.'})")
                                    for rotulo, chave in [
                                        ("Contextos que podem influenciar", "contextos_que_podem_influenciar"),
                                        ("Dados que ainda faltam", "dados_que_faltam"),
                                        ("Pontos para discutir com o veterinário", "pontos_para_discutir_com_o_veterinario"),
                                    ]:
                                        itens = analise_salva.get(chave, [])
                                        if itens:
                                            st.markdown(f"**{rotulo}**")
                                            for item in itens:
                                                st.markdown(f"- {item}")
                                    if analise_salva.get("limites_da_analise"):
                                        st.info("Limites: " + str(analise_salva["limites_da_analise"]))
                                else:
                                    st.write(analise_salva)
                            else:
                                st.caption("A literatura foi recuperada. A síntese clínica será exibida quando houver uma chave de IA configurada.")

                        st.markdown("#### 🔗 Pesquisar diretamente")
                        q_pubmed = urllib.parse.quote(termos_busca_veterinaria(parametro_lit, status_lit, especie_lit))
                        st.markdown(f"[Abrir esta busca no PubMed](https://pubmed.ncbi.nlm.nih.gov/?term={q_pubmed}) · [Abrir no Europe PMC](https://europepmc.org/search?query={q_pubmed})")
                        st.caption("A consulta à base científica utiliza apenas espécie e nome do parâmetro. O nome do paciente e os dados identificáveis não são enviados à API de literatura.")

# ==========================================
# SEPARADOR 5: CONSULTAS E RELATÓRIO DA IA
# ==========================================
with tab5:
    st.markdown("### 🩺 Histórico de Consultas Veterinárias")
    st.write("Registe o que foi falado nas consultas e gere um resumo inteligente com a IA (Consultas, Exames e Medicações).")

    with st.container(border=True):
        st.subheader("➕ Registar Nova Consulta")
        with st.form("form_consulta"):
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                data_consulta = st.date_input("🗓️ Data da Consulta", value=_hoje_br(), format="DD/MM/YYYY")
            with col_c2:
                medico_consulta = st.text_input("👨‍⚕️ Veterinário / Clínica", value="Dr. Veterinário")

            detalhes_consulta = st.text_area("📝 O que foi dito na consulta?", height=120)
            btn_salvar_consulta = st.form_submit_button("💾 Guardar Consulta", use_container_width=True)

            if btn_salvar_consulta:
                if detalhes_consulta.strip():
                    if salvar_registro(nome_perfil, str(data_consulta), medico_consulta, "Consulta", detalhes_consulta, {}):
                        st.toast("Consulta registrada com sucesso!", icon="✅")
                        st.rerun()
                else:
                    st.warning("Descreva o que foi dito na consulta.")

    st.markdown("---")
    df_todas = carregar_historico()
    if not df_todas.empty:
        df_todas["_data_dt"] = converter_coluna_data(df_todas["data"])

    if not df_todas.empty:
        df_consultas = df_todas[
            (df_todas["paciente"].astype(str).str.strip() == nome_perfil) &
            (df_todas["tipo_documento"].str.contains("Consulta", case=False, na=False))
        ].sort_values(by="_data_dt", ascending=False)

        if not df_consultas.empty:
            st.subheader(f"📋 Registo das Consultas ({len(df_consultas)})")
            for idx, row in df_consultas.iterrows():
                data_formatada = formatar_data_br(row['data'])

                with st.expander(f"🗓️ {data_formatada} — {row['medico']}"):
                    st.markdown(f"**Relato:** {row['resumo']}")

        df_pet_completo = df_todas[
            (df_todas["paciente"].astype(str).str.strip() == nome_perfil)
            & ~df_todas["tipo_documento"].astype(str).str.contains(TIPO_FAIXA, case=False, na=False)
        ].sort_values(by="_data_dt", ascending=True)

        if not df_pet_completo.empty:
            chave_resumo = f"resumo_consultas_{nome_perfil}"
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### 🤖 Gerar Relatório Completo (IA)")
            st.write("A IA vai ler **Consultas**, **Exames Numéricos** e **Medicamentos** para criar o panorama geral.")

            if st.button("✨ Gerar/Atualizar Resumo do Histórico", type="primary", use_container_width=True):
                if tem_gemini or tem_groq:
                    with st.spinner("A analisar o perfil, exames, medicações e histórico com a IA..."):
                        try:
                            blocos = []
                            for _, r in df_pet_completo.iterrows():
                                bloco = (f"- Data: {formatar_data_br(r['data'])} | Tipo: {r['tipo_documento']} | Vet/Clínica: {r['medico']}\n"
                                         f"  Detalhes/Doses: {r['resumo']}\n")
                                params = resumir_parametros(r.get("parametros"))
                                if params:
                                    bloco += f"  Parâmetros do Exame: {params}\n"
                                blocos.append(bloco)
                            texto_historico = "\n".join(blocos)[-60000:]       # mantém o mais recente

                            idade_pet = calcular_idade(data_nasc_input) or "idade desconhecida"
                            raca_pet = raca_input or "espécie desconhecida"

                            prompt_resumo = f"""
                            Você é um médico veterinário experiente. Analise o seguinte histórico médico do paciente e crie um relatório clínico geral, claro e estruturado.

                            🐶 DADOS DO PACIENTE:
                            - Nome: {nome_perfil}
                            - Espécie/Raça: {raca_pet}
                            - Idade Atual: {idade_pet}

                            🏥 HISTÓRICO MÉDICO REGISTADO:
                            {texto_historico}

                            Com base nestes dados, crie um resumo do estado de saúde geral do paciente.
                            Avalie a evolução dos exames tendo em conta os parâmetros ideais esperados para a raça ({raca_pet}) e a idade ({idade_pet}).
                            Destaque os principais pontos de atenção, alertas para parâmetros anormais e sugira recomendações gerais de acompanhamento.
                            Não invente dados que não estejam no histórico e deixe claro que o relatório não substitui o veterinário.
                            Formate a resposta de forma bonita e profissional usando Markdown.
                            """

                            st.session_state[chave_resumo] = executar_ia_com_fallback(prompt_resumo, json_mode=False)
                            st.toast("Relatório completo gerado!", icon="🩺")
                        except Exception as e:
                            st.error(f"Erro ao gerar resumo: {e}")
                else:
                    st.error("Nenhuma chave de IA configurada nos Secrets.")

            if st.session_state.get(chave_resumo):
                st.info(st.session_state[chave_resumo])

            st.markdown("### 📄 Relatório para levar ao veterinário")
            datas_validas = df_pet_completo["_data_dt"].dropna()
            if not datas_validas.empty:
                c_ini, c_fim = st.columns(2)
                rel_ini = c_ini.date_input("De", value=datas_validas.min().date(), format="DD/MM/YYYY",
                                           min_value=datetime.date(1990, 1, 1), key=f"rel_ini_{nome_perfil}")
                rel_fim = c_fim.date_input("Até", value=max(datas_validas.max().date(), _hoje_br()), format="DD/MM/YYYY",
                                           min_value=datetime.date(1990, 1, 1), key=f"rel_fim_{nome_perfil}")
                usar_ia = st.checkbox("Incluir a síntese da IA", value=True, key=f"rel_ia_{nome_perfil}",
                                      disabled=not st.session_state.get(chave_resumo))
                periodo = df_pet_completo[(df_pet_completo["_data_dt"] >= pd.Timestamp(rel_ini))
                                          & (df_pet_completo["_data_dt"] <= pd.Timestamp(rel_fim))]
                texto_rel = construir_texto_relatorio(nome_perfil, rel_ini, rel_fim, usar_ia, True,
                                                      st.session_state.get(chave_resumo), periodo)
                nome_arq = re.sub(r"\W+", "_", f"relatorio_{nome_perfil}")
                c_pdf, c_txt = st.columns(2)
                if FPDF_DISPONIVEL:
                    try:
                        c_pdf.download_button("📄 Baixar PDF", data=gerar_pdf_bytes(texto_rel), file_name=f"{nome_arq}.pdf",
                                              mime="application/pdf", use_container_width=True, type="primary")
                    except Exception as e:
                        c_pdf.error(f"Não consegui montar o PDF: {e}")
                else:
                    c_pdf.caption("Para gerar PDF, inclua `fpdf2` no requirements.txt.")
                c_txt.download_button("📝 Baixar texto", data=texto_rel.encode("utf-8"), file_name=f"{nome_arq}.txt",
                                      mime="text/plain", use_container_width=True)
    else:
        st.info("O histórico está vazio.")

# ==========================================
# SEPARADOR 6: MEDICAMENTOS
# ==========================================
with tab6:
    st.markdown("### 💊 Gestão de Medicamentos")
    st.write("Adicione remédios contínuos, desparasitantes ou tratamentos temporários para o pet.")

    with st.container(border=True):
        st.subheader("➕ Adicionar Medicamento / Tratamento")
        with st.form("form_medicamento"):
            col_med1, col_med2 = st.columns(2)
            with col_med1:
                nome_remedio = st.text_input("💊 Nome do Medicamento / Vacina / Desparasitante:", placeholder="Ex: Apoquel, Simparic, Amoxicilina")
                dosagem = st.text_input("📏 Dosagem e Frequência:", placeholder="Ex: 1 comprimido de 12h em 12h")
            with col_med2:
                tipo_uso = st.selectbox("🏷️ Tipo de Uso:", ["Tratamento Temporário", "Uso Contínuo", "Desparasitante / Antipulgas", "Vacina"])
                prescrito_por = st.text_input("👨‍⚕️ Prescrito Por / Clínica:", value="Veterinário Responsável")

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                data_inicio = st.date_input("🗓️ Data de Início / Aplicação", value=_hoje_br(), format="DD/MM/YYYY")
            with col_d2:
                duracao = st.text_input("⏳ Duração do Tratamento:", placeholder="Ex: 7 dias, Contínuo, Anual")

            obs_med = st.text_area("📝 Instruções / Observações:", placeholder="Ex: Dar com o alimento, conservar na frigorífico.")

            btn_salvar_med = st.form_submit_button("💊 Guardar Medicamento", use_container_width=True)

            if btn_salvar_med:
                if nome_remedio.strip():
                    resumo_formatado = f"Remédio: {nome_remedio} | Dose: {dosagem} | Uso: {tipo_uso} | Duração: {duracao} | Obs: {obs_med}"
                    itens_manual = {"medicamentos": [{
                        "nome": nome_remedio.strip(), "dose": dosagem, "uso": "Uso Contínuo" if "continu" in _chave(duracao) else tipo_uso, "inicio": str(data_inicio),
                        "observacao": obs_med,
                        "fases": [{"frequencia": dosagem, "intervalo_horas": parse_intervalo_horas(dosagem),
                                   "duracao_dias": parse_duracao_dias(duracao)}]}]}
                    if salvar_registro(nome_perfil, str(data_inicio), prescrito_por, "Medicamento", resumo_formatado, {}, itens_manual):
                        st.toast("Medicamento guardado no histórico!", icon="💊")
                        st.rerun()
                else:
                    st.warning("Por favor, introduza o nome do medicamento.")

    st.markdown("---")
    st.subheader(f"📆 Tratamentos e calendário ({nome_perfil})")
    _banner_coluna_itens()
    _DIAS_PT = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
    df_trat_raw = carregar_historico()
    if not df_trat_raw.empty and "paciente" in df_trat_raw.columns:
        df_trat_raw = df_trat_raw[df_trat_raw["paciente"].astype(str).str.strip() == nome_perfil]
    trat = montar_tratamentos(df_trat_raw)
    if trat.empty:
        st.info("Ainda não há tratamentos estruturados. Ao ler uma receita com a IA (aba Adicionar Registo) ou ao "
                "guardar um medicamento aqui, a linha do tempo, o calendário de doses e os retornos aparecem neste painel.")
    else:
        hoje = _hoje_br()
        doses_hoje = doses_do_dia(trat, hoje)
        if doses_hoje:
            st.success(f"📌 **Hoje ({hoje.strftime('%d/%m')}):** " + " · ".join(f"{m} — {n}×" for m, n in doses_hoje))
        else:
            st.caption(f"📌 Nenhuma dose prevista para hoje ({hoje.strftime('%d/%m')}).")

        sub_t1, sub_t2, sub_t3 = st.tabs(["📆 Linha do tempo", "🗓️ Calendário de doses", "🔔 Retornos e exames"])
        with sub_t1:
            fig_trat = construir_fig_tratamentos(trat)
            if fig_trat is not None:
                st.plotly_chart(fig_trat, use_container_width=True)
                st.caption("Barras claras = fase sem fim definido (até a reavaliação ou uso contínuo): "
                           "o fim é uma previsão até a data da reavaliação.")
            st.dataframe(pd.DataFrame({
                "Receita": trat["data_doc"].map(lambda d: d.strftime("%d/%m/%Y")),
                "Medicamento": trat["medicamento"], "Dose": trat["dose"].replace("", "—"),
                "Via": trat["via"].replace("", "—"), "Esquema": trat["esquema"],
                "Observações": [" · ".join(x for x in (c, o) if x) or "—" for c, o in zip(trat["condicional"], trat["observacao"])],
            }).sort_values("Receita", ascending=False), hide_index=True, use_container_width=True)

        with sub_t2:
            receitas = trat[["registro_id", "data_doc", "medico"]].drop_duplicates("registro_id").sort_values("data_doc", ascending=False)
            rotulos = {r.registro_id: f"{r.data_doc.strftime('%d/%m/%Y')} — {r.medico or 'sem médico'}" for r in receitas.itertuples()}
            escolhido = st.selectbox("Receita / tratamento", list(rotulos), format_func=lambda i: rotulos[i], key="cal_receita")
            trat_sel = trat[trat["registro_id"] == escolhido]
            df_cal, sem_freq = calendario_doses(trat_sel)
            if df_cal.empty:
                st.info("Esta receita não traz frequências definidas, então não há calendário de doses.")
            else:
                df_show = df_cal.copy()
                df_show.index = [("📍 " if d == hoje else "") + f"{d.strftime('%d/%m')} ({_DIAS_PT[d.weekday()]})" for d in df_cal.index]
                st.dataframe(df_show, use_container_width=True, height=min(720, 38 * (len(df_show) + 1)))
                st.caption("O número é a quantidade de doses previstas no dia. Fases sem fim definido aparecem até a data da reavaliação.")
            if sem_freq:
                st.caption("Sem frequência definida (fora do calendário): " + ", ".join(sem_freq))
            for _, t in trat_sel[trat_sel["condicional"] != ""].iterrows():
                st.warning(f"⚠️ {t['medicamento']}: {t['condicional']}. O calendário assume início em "
                           f"{t['inicio'].strftime('%d/%m/%Y')}; se for outra data, ajuste o campo `inicio` em Histórico → Editar.")

        with sub_t3:
            retornos = []
            for _, r in df_trat_raw.iterrows():
                data_doc = parse_data(r.get("data"))
                if not data_doc:
                    continue
                for i, ret in enumerate(normalizar_itens(r.get("itens")).get("retornos", [])):
                    a, b = ret.get("prazo_min_dias"), ret.get("prazo_max_dias")
                    d_ini = data_doc + datetime.timedelta(days=int(a)) if a is not None else parse_data(ret.get("data"))
                    d_fim = data_doc + datetime.timedelta(days=int(b)) if b is not None else d_ini
                    if d_ini:
                        retornos.append({"id": r.get("id"), "i": i, "doc": data_doc, "descricao": ret["descricao"],
                                         "ini": d_ini, "fim": d_fim or d_ini})
            if not retornos:
                st.info("Nenhum retorno ou exame de controle foi identificado nas receitas.")
            else:
                retornos.sort(key=lambda x: x["ini"])
                for ret in retornos:
                    if ret["fim"] < hoje:
                        situacao = "⏳ prazo já passou"
                    elif ret["ini"] <= hoje:
                        situacao = "🔔 dentro do prazo, agora"
                    else:
                        situacao = f"📅 em {(ret['ini'] - hoje).days} dias"
                    periodo = ret["ini"].strftime("%d/%m/%Y") + (f" a {ret['fim'].strftime('%d/%m/%Y')}" if ret["fim"] != ret["ini"] else "")
                    c_r1, c_r2 = st.columns([4, 1.6])
                    c_r1.markdown(f"**{ret['descricao']}** — {periodo}  \n"
                                  f"{situacao} · receita de {ret['doc'].strftime('%d/%m/%Y')}")
                    titulo_lemb = f"Lembrete: {ret['descricao']}"
                    ja_existe = (not df_trat_raw.empty and ((df_trat_raw["tipo_documento"].astype(str) == titulo_lemb) &
                                 (df_trat_raw["resumo"].astype(str).str.contains(
                                     f"Prazo da receita de {ret['doc'].strftime('%d/%m/%Y')}", regex=False))).any())
                    if ja_existe:
                        c_r2.caption("✅ lembrete criado")
                    elif ret["fim"] >= hoje and c_r2.button("🔔 Criar lembrete", key=f"lemb_ret_{ret['id']}_{ret['i']}",
                                                            use_container_width=True):
                        if salvar_registro(nome_perfil, str(max(ret["ini"], hoje)), "Veterinário / Casa", titulo_lemb,
                                           f"Prazo da receita de {ret['doc'].strftime('%d/%m/%Y')}", {}):
                            st.toast("Lembrete criado!", icon="🔔")
                            st.rerun()

    st.markdown("---")
    st.subheader(f"📋 Tratamentos Registados ({nome_perfil})")

    df_meds = carregar_historico()
    if not df_meds.empty:
        df_meds["_data_dt"] = converter_coluna_data(df_meds["data"])
    if not df_meds.empty:
        df_meds_filtrado = df_meds[
            (df_meds["paciente"].astype(str).str.strip() == nome_perfil) &
            (df_meds["tipo_documento"].str.contains("Medicamento", case=False, na=False))
        ].sort_values(by="_data_dt", ascending=False)

        if not df_meds_filtrado.empty:
            for idx, row in df_meds_filtrado.iterrows():
                data_fmt = formatar_data_br(row['data'])

                with st.container(border=True):
                    col_m1, col_m2 = st.columns([4, 1.2])
                    with col_m1:
                        st.markdown(f"##### 💊 {data_fmt} — {row['medico']}")
                        st.markdown(f"{row['resumo']}")
                    with col_m2:
                        chk_del_med = st.checkbox("Confirmar", key=f"chk_med_{row['id']}")
                        if st.button("🗑️ Apagar", key=f"del_med_{row['id']}"):
                            if chk_del_med:
                                if excluir_registro(row['id']):
                                    st.toast("Medicamento apagado!", icon="🗑️")
                                    st.rerun()
                            else:
                                st.warning("Marque a caixa para confirmar.")
        else:
            st.info("Nenhum medicamento ou tratamento foi registado ainda.")
    else:
        st.info("O histórico está vazio.")

# ==========================================
# SEPARADOR 7: NUTRIÇÃO (guardada no Supabase)
# ==========================================
CAMPOS_NUTRI = ["proteina_bruta_percentual", "extrato_etereo_percentual", "fosforo_percentual",
                "sodio_percentual", "calcio_percentual"]
NOMES_CAMPOS_NUTRI = {"proteina_bruta_percentual": "Proteína bruta", "extrato_etereo_percentual": "Extrato etéreo (gordura)",
                      "fosforo_percentual": "Fósforo", "sodio_percentual": "Sódio", "calcio_percentual": "Cálcio"}
# nome gravado em "parametros" -> é a ordem em que aparecem no gráfico
NUTRIENTES_DIETA = ["Proteína Bruta", "Gordura (Extrato Etéreo)", "Fósforo", "Sódio", "Cálcio"]

def _preparar_foto_rotulo(imagem_bytes):
    """Corrige a rotação EXIF das fotos de celular e limita o tamanho (sem perder o texto pequeno)."""
    img = ImageOps.exif_transpose(Image.open(BytesIO(imagem_bytes))).convert("RGB")
    img.thumbnail((2400, 2400))
    return img

def _sanear_rotulo(d):
    """Valores impossíveis (>100 %) viram null, para serem pesquisados ou digitados à mão."""
    for c in CAMPOS_NUTRI:
        v = para_numero(d.get(c))
        d[c] = None if (v is None or v <= 0 or v > 100) else v
    return d

def _faltando_rotulo(d):
    return [c for c in CAMPOS_NUTRI if not para_numero(d.get(c))]

def _ler_rotulo_por_visao(img):
    resp = _gemini_generate([PROMPT_ROTULO, _foto_para_part(img)],
                            types.GenerateContentConfig(response_mime_type="application/json"))
    return _carregar_json(resp.text)

def _ler_rotulo_por_ocr(img):
    """Reserva: OCR local + IA de texto (Gemini -> Groq), caso a visão do Gemini falhe."""
    texto = extrair_texto_imagem(img)
    if not texto.strip():
        raise ValueError("O OCR não encontrou texto legível na foto.")
    prompt = (PROMPT_ROTULO + "\n\n(Em vez da imagem, você receberá o texto extraído por OCR do rótulo.)"
              "\n\nTEXTO DO RÓTULO:\n" + texto[:8000])
    return executar_ia_com_fallback(prompt, json_mode=True)

def _prompt_pesquisa_rotulo(marca, tipo, indicacao, faltantes):
    return (
        f"Pesquise na internet (site oficial do fabricante ou lojas confiáveis) os NÍVEIS DE GARANTIA da ração "
        f"'{marca}' (tipo: {tipo}; indicação: {indicacao or 'n/d'}). "
        f"Preciso apenas de: {', '.join(NOMES_CAMPOS_NUTRI[c].lower() for c in faltantes)}. "
        "Use os valores mínimos/máximos como publicados, em %. Se não encontrar com segurança, use null — nunca invente. "
        'Responda SOMENTE com JSON: {"' + '": 0.0, "'.join(faltantes) + '": 0.0, "fonte": "site consultado"}'
    )

def _pesquisar_gemini(prompt):
    """Agente 1: Gemini + Google Search (usa a cota de 'grounding' da sua chave Gemini)."""
    cfg = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
    resp = _gemini_generate(prompt, cfg, tentativas=2)   # JSON mode e Google Search não combinam em todos os modelos
    fontes = []
    try:
        for ch in resp.candidates[0].grounding_metadata.grounding_chunks or []:
            if ch.web and ch.web.uri:
                fontes.append((ch.web.title or ch.web.uri, ch.web.uri))
    except Exception:
        pass
    return resp.text, fontes

def _pesquisar_groq(prompt):
    """Agente 2: Groq Compound (pesquisa na web feita no servidor da Groq)."""
    api_key = st.secrets.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Chave GROQ_API_KEY não encontrada nos Secrets.")
    modelo = st.secrets.get("GROQ_SEARCH_MODEL", "groq/compound-mini")
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key, timeout=60)
    resp = client.chat.completions.create(model=modelo, messages=[{"role": "user", "content": prompt}])
    msg = resp.choices[0].message
    fontes = []
    try:
        extra = getattr(msg, "model_extra", None) or {}
        for ferramenta in extra.get("executed_tools") or []:
            resultados = ((ferramenta.get("search_results") or {}).get("results")) or []
            for r in resultados:
                if r.get("url"):
                    fontes.append((r.get("title") or r["url"], r["url"]))
    except Exception:
        pass
    return msg.content, fontes

def pesquisar_rotulo_na_internet(marca, tipo, indicacao, faltantes):
    """Tenta os agentes de pesquisa na ordem definida em PESQUISA_PROVEDOR ('gemini' ou 'groq';
    padrão: gemini primeiro). Se um falhar (ex.: 429 sem cota), usa o outro automaticamente."""
    prompt = _prompt_pesquisa_rotulo(marca, tipo, indicacao, faltantes)
    agentes = [("Gemini", _pesquisar_gemini, "GEMINI_API_KEY"), ("Groq", _pesquisar_groq, "GROQ_API_KEY")]
    if str(st.secrets.get("PESQUISA_PROVEDOR", "gemini")).strip().lower() == "groq":
        agentes.reverse()
    notas = []
    for nome, funcao, secret in agentes:
        if not st.secrets.get(secret):
            continue
        try:
            texto, fontes = funcao(prompt)
            achados = _carregar_json(texto)
            if not isinstance(achados, dict):
                raise ValueError("resposta fora do formato JSON")
            return achados, fontes[:4], nome, notas
        except Exception as e:
            motivo = "cota esgotada" if _erro_transitorio(e) is False and ("quota" in str(e).lower() or "resource_exhausted" in str(e).lower()) else str(e)[:120]
            notas.append(f"Pesquisa via {nome} falhou ({motivo}).")
    raise RuntimeError(" ".join(notas) or "Nenhuma chave de IA disponível para pesquisar.")

def analisar_rotulo_com_ia(imagem_bytes, pesquisar_web=True, usar_cache=True):
    """1) lê a foto (visão; se falhar, OCR+texto)  2) se faltar campo, pesquisa na internet.
    Só leituras COMPLETAS e sem falhas entram no cache: antes, uma leitura incompleta (ou com a IA
    fora do ar) ficava guardada e voltava igual a cada clique, sem chance de tentar de novo."""
    chave = _chave_cache(PROMPT_ROTULO, True, f"{hashlib.sha256(imagem_bytes).hexdigest()}|web={pesquisar_web}")
    cache = _cache_ia()
    if usar_cache and chave in cache:
        return copy.deepcopy(cache[chave])

    img = _preparar_foto_rotulo(imagem_bytes)
    origem, avisos = "foto", []
    try:
        dados = _ler_rotulo_por_visao(img)
    except Exception as e:
        avisos.append(f"A leitura por imagem falhou ({str(e)[:120]}); usei OCR local + IA de texto.")
        dados = _ler_rotulo_por_ocr(img)
        origem = "ocr"
    if not isinstance(dados, dict):
        raise ValueError("A IA devolveu um formato inesperado para o rótulo.")
    dados = _sanear_rotulo(dados)

    dados["_fontes"], dados["_campos_web"] = [], []
    faltantes = _faltando_rotulo(dados)
    marca = str(dados.get("marca") or "")
    if pesquisar_web and faltantes and marca and "identificado" not in marca.lower():
        try:
            achados, fontes, agente, notas = pesquisar_rotulo_na_internet(marca, dados.get("tipo", ""), dados.get("indicacao", ""), faltantes)
            avisos.extend(notas)
            dados["_agente_web"] = agente
            for c in faltantes:
                v = para_numero((achados or {}).get(c))
                if v and 0 < v <= 100:
                    dados[c] = v
                    dados["_campos_web"].append(c)
            dados["_fontes"] = fontes
            origem += "+web"
        except Exception as e:
            avisos.append(f"A pesquisa na internet falhou: {str(e)[:160]}")
    dados["_origem"] = origem

    completo = not _faltando_rotulo(dados) and not avisos
    if _faltando_rotulo(dados):
        avisos.append("Alguns níveis de garantia não foram encontrados — preencha à mão (campos em 0 não são salvos).")
    dados["_avisos"] = avisos
    if completo:
        _guardar_cache(chave, dados)
    return dados


def _num_dieta(valor):
    return float(para_numero(valor) or 0.0)

def _marca_do_resumo(resumo):
    m = re.match(r"\s*Ração:\s*(.+?)\s*\(", str(resumo))
    return m.group(1) if m else ""

def montar_df_dietas(df_dietas):
    """Uma linha por data x nutriente. Valores 0/ausentes (campo não lido) ficam de fora do gráfico."""
    linhas = []
    for _, rd in df_dietas.iterrows():
        data = rd.get("_data_dt")
        if data is None or pd.isna(data):
            continue
        marca = _marca_do_resumo(rd.get("resumo"))
        for nome, bruto in _como_dict(rd.get("parametros")).items():
            v, _u, _a, _b = extrair_valor_param(bruto)
            if v is not None and v > 0:
                linhas.append({"data": data, "param": nome, "valor": v, "marca": marca})
    return pd.DataFrame(linhas, columns=["data", "param", "valor", "marca"])

def construir_fig_dietas(df_ev):
    """1 dieta -> barras com os níveis de garantia; 2+ dietas -> evolução de cada nutriente no tempo."""
    params = set(df_ev["param"])
    presentes = [n for n in NUTRIENTES_DIETA if n in params] or sorted(params)
    fundo = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

    if df_ev["data"].nunique() == 1:
        valores = [float(df_ev[df_ev["param"] == n].sort_values("data")["valor"].iloc[-1]) for n in presentes]
        fig = go.Figure(go.Bar(
            x=presentes, y=valores, text=[f"{v:g}%" for v in valores], textposition="outside",
            marker_color="#2E86C1", hovertemplate="%{x}<br>%{y}%<extra></extra>",
        ))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                          yaxis=dict(title="% no produto", showgrid=True, gridcolor="rgba(200,200,200,0.2)"), **fundo)
        return fig

    colunas = 3
    n_linhas = max(1, math.ceil(len(presentes) / colunas))
    fig = make_subplots(rows=n_linhas, cols=colunas, subplot_titles=[f"{n} (%)" for n in presentes],
                        vertical_spacing=0.2 if n_linhas > 1 else 0.1, horizontal_spacing=0.08)
    for i, n in enumerate(presentes):
        r, c = divmod(i, colunas)
        gd = df_ev[df_ev["param"] == n].sort_values("data")
        fig.add_trace(go.Scatter(
            x=gd["data"], y=gd["valor"], mode="lines+markers", showlegend=False,
            customdata=gd["marca"].tolist(), line=dict(color="#2E86C1", width=3), marker=dict(size=8, color="#1B4F72"),
            hovertemplate="%{x|%d/%m/%Y}<br>%{y}%<br>%{customdata}<extra></extra>",
        ), row=r + 1, col=c + 1)
    fig.update_xaxes(tickformat="%d/%m/%y", nticks=3, showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(200,200,200,0.2)")
    fig.update_annotations(font_size=12)
    fig.update_layout(height=max(280, 260 * n_linhas), margin=dict(l=10, r=10, t=40, b=10), **fundo)
    return fig


with tab7:
    st.markdown("### 🥩 Histórico Alimentar e Nutrição")
    st.write("Registe a dieta fotografando os **Níveis de Garantia** da embalagem da ração — ou preencha à mão, sem usar IA.")

    df_nutri_all = carregar_historico()
    lista_pacientes = []
    if not df_nutri_all.empty and "paciente" in df_nutri_all.columns:
        lista_pacientes = sorted({str(p).strip() for p in df_nutri_all["paciente"].dropna() if str(p).strip()})
    if nome_perfil not in lista_pacientes:
        lista_pacientes.insert(0, nome_perfil)

    paciente_nutri = st.selectbox("🐶 Selecione o Paciente:", lista_pacientes + ["Outro..."],
                                  index=lista_pacientes.index(nome_perfil), key="nutri_paciente")
    if paciente_nutri == "Outro...":
        paciente_nutri = st.text_input("Digite o nome do paciente:", key="nutri_paciente_outro").strip()
    if not paciente_nutri:
        st.info("Digite o nome do paciente para continuar.")
        st.stop()

    st.markdown("---")
    foto_upload = st.file_uploader("📂 Envie uma foto do rótulo (opcional)", type=["jpg", "jpeg", "png"], key="nutri_foto")

    col_ia, col_manual = st.columns(2)
    with col_ia:
        if foto_upload is not None:
            st.image(foto_upload, caption="Rótulo Carregado", use_container_width=True)
            st.caption("💡 Dica: fotografe de frente, bem iluminado, com o quadro de *Níveis de Garantia* nítido e sem reflexo.")
            if tem_gemini or tem_groq:
                buscar_web = st.checkbox("🌐 Completar com pesquisa na internet", value=tem_gemini, disabled=not tem_gemini,
                                         help="Se a foto não mostrar algum nível de garantia, a IA pesquisa o produto na web.")
                c_ler, c_reler = st.columns(2)
                ler_rotulo = c_ler.button("🧠 Ler rótulo com IA", type="primary", use_container_width=True)
                reler_rotulo = c_reler.button("🔁 Ler de novo", use_container_width=True,
                                              help="Ignora o resultado guardado desta foto e consulta a IA outra vez.")
                if ler_rotulo or reler_rotulo:
                    with st.spinner("A ler o rótulo e a pesquisar o que faltar..."):
                        try:
                            st.session_state["dados_dieta_temp"] = analisar_rotulo_com_ia(
                                foto_upload.getvalue(), pesquisar_web=bool(buscar_web and tem_gemini),
                                usar_cache=not reler_rotulo)
                        except Exception as e:
                            st.error(f"Erro ao analisar a imagem: {e}")
            else:
                st.info("Sem chave de IA nos Secrets: preencha manualmente.")
    with col_manual:
        if st.button("✍️ Preencher manualmente", use_container_width=True):
            st.session_state["dados_dieta_temp"] = dict(DIETA_VAZIA)

    if "dados_dieta_temp" in st.session_state:
        dados_d = st.session_state["dados_dieta_temp"]
        marca_ia = str(dados_d.get("marca", "") or "")
        tipo_ia = str(dados_d.get("tipo", "")).lower()
        idx_tipo = 0 if "seca" in tipo_ia else (1 if ("mida" in tipo_ia or "umid" in tipo_ia) else 2)

        with st.container(border=True):
            st.subheader("⚙️ Rever e Confirmar a Dieta")
            for av in dados_d.get("_avisos", []):
                st.warning(av)
            campos_web = dados_d.get("_campos_web") or []
            if campos_web:
                st.caption(
                    f"🌐 Preenchidos pela internet (pesquisa via {dados_d.get('_agente_web', '—')}): "
                    + ", ".join(NOMES_CAMPOS_NUTRI[c].lower() for c in campos_web) + " — confira antes de guardar."
                    + (" Fontes: " + " · ".join(f"[{t}]({u})" for t, u in dados_d.get("_fontes", [])) if dados_d.get("_fontes") else "")
                )
            trechos = dados_d.get("trechos_lidos")
            if isinstance(trechos, dict) and any(trechos.get(c) for c in CAMPOS_NUTRI):
                with st.expander("🔎 Linhas que a IA leu no rótulo (confira com a foto)"):
                    for c in CAMPOS_NUTRI:
                        if trechos.get(c):
                            st.markdown(f"- **{NOMES_CAMPOS_NUTRI[c]}:** {trechos[c]}")
            st.caption("Campos deixados em 0 não são salvos (ficam como “n/d” e não entram no gráfico).")
            with st.form("form_dieta"):
                c1, c2 = st.columns(2)
                marca = c1.text_input("🍲 Marca / Linha", value="" if "identificado" in marca_ia.lower() else marca_ia)
                tipo_racao = c2.selectbox("Tipo", ["Seca", "Húmida", "Outra"], index=idx_tipo)
                c3, c4, c5 = st.columns(3)
                prot = c3.number_input("Proteína bruta (%)", min_value=0.0, value=_num_dieta(dados_d.get("proteina_bruta_percentual")), step=0.1)
                gord = c4.number_input("Gordura / extrato etéreo (%)", min_value=0.0, value=_num_dieta(dados_d.get("extrato_etereo_percentual")), step=0.1)
                fosf = c5.number_input("Fósforo (%)", min_value=0.0, value=_num_dieta(dados_d.get("fosforo_percentual")), step=0.01)
                c6, c7 = st.columns(2)
                sodio = c6.number_input("Sódio (%)", min_value=0.0, value=_num_dieta(dados_d.get("sodio_percentual")), step=0.01)
                calcio = c7.number_input("Cálcio (%)", min_value=0.0, value=_num_dieta(dados_d.get("calcio_percentual")), step=0.01)
                indicacao = st.text_input("🎯 Indicação", value=str(dados_d.get("indicacao", "") or ""))
                ingredientes = st.text_input("🥣 Ingredientes principais", value=str(dados_d.get("ingredientes_principais", "") or ""))
                data_dieta = st.date_input("🗓️ Início desta dieta", value=_hoje_br(), format="DD/MM/YYYY")
                salvar_dieta = st.form_submit_button("💾 Guardar no Histórico Alimentar", use_container_width=True, type="primary")

            if salvar_dieta:
                if not marca.strip():
                    st.warning("Informe a marca/linha da ração.")
                else:
                    campos_dieta = {"Proteína Bruta": prot, "Gordura (Extrato Etéreo)": gord, "Fósforo": fosf,
                                    "Sódio": sodio, "Cálcio": calcio}
                    # só salva o que foi realmente informado: 0 = "não lido", e não "0 % de proteína"
                    parametros_dieta = {n: {"valor": v, "unidade": "%"} for n, v in campos_dieta.items() if v and v > 0}
                    fmt = lambda v: f"{v:g}%" if v and v > 0 else "n/d"
                    resumo_dieta = (
                        f"Ração: {marca} ({tipo_racao}) | Proteína {fmt(prot)} | Gordura {fmt(gord)} | Fósforo {fmt(fosf)} | "
                        f"Sódio {fmt(sodio)} | Cálcio {fmt(calcio)} | Indicação: {indicacao or '—'} | Ingredientes: {ingredientes or '—'}"
                    )
                    if salvar_registro(paciente_nutri, data_dieta.isoformat(), "Rótulo da ração", "Nutrição", resumo_dieta, parametros_dieta):
                        st.session_state.pop("dados_dieta_temp", None)
                        st.toast(f"Dieta de {paciente_nutri} guardada no histórico!", icon="🥩")
                        st.rerun()
            if st.button("❌ Descartar", key="descartar_dieta"):
                st.session_state.pop("dados_dieta_temp", None)
                st.rerun()

    # ---------- HISTÓRICO ALIMENTAR ----------
    st.markdown("---")
    st.subheader(f"📋 Histórico alimentar de {paciente_nutri}")
    df_dietas = pd.DataFrame()
    if not df_nutri_all.empty and {"paciente", "tipo_documento"}.issubset(df_nutri_all.columns):
        df_dietas = df_nutri_all[
            (df_nutri_all["paciente"].astype(str).str.strip() == paciente_nutri)
            & (df_nutri_all["tipo_documento"].astype(str).str.contains("Nutri", case=False, na=False))
        ].copy()

    if df_dietas.empty:
        st.info("Nenhuma dieta registada ainda para este paciente.")
    else:
        df_dietas["_data_dt"] = converter_coluna_data(df_dietas["data"])
        df_dietas = df_dietas.sort_values("_data_dt", ascending=False)

        df_ev = montar_df_dietas(df_dietas)
        if df_ev.empty:
            st.info("As dietas registadas ainda não têm níveis de garantia numéricos para o gráfico.")
        else:
            varias_datas = df_ev["data"].nunique() > 1
            st.markdown("#### 📈 Evolução dos níveis de garantia" if varias_datas else "#### 📊 Níveis de garantia da dieta atual")
            st.plotly_chart(construir_fig_dietas(df_ev), use_container_width=True)
            if not varias_datas:
                st.caption("Guarde outra dieta (com outra data) para ver a evolução ao longo do tempo.")

        for pos, (_, rd) in enumerate(df_dietas.iterrows()):
            with st.container(border=True):
                col_d1, col_d2 = st.columns([4, 1.2])
                with col_d1:
                    selo = " — **dieta atual**" if pos == 0 else ""
                    st.markdown(f"##### 🍲 {formatar_data_br(rd['data'])}{selo}")
                    st.markdown(str(rd["resumo"]))
                with col_d2:
                    chk_del = st.checkbox("Confirmar", key=f"chk_nutri_{rd['id']}")
                    if st.button("🗑️ Apagar", key=f"del_nutri_{rd['id']}"):
                        if chk_del:
                            if excluir_registro(rd["id"]):
                                st.toast("Dieta apagada!", icon="🗑️")
                                st.rerun()
                        else:
                            st.warning("Marque a caixa para confirmar.")

# ==========================================
# SEPARADOR COMPORTAMENTO: OCORRÊNCIAS E ÁLBUM DE FOTOS
# ==========================================
with tab_comp:
    renderizar_aba_comportamento(nome_perfil)

# ==========================================
# SEPARADOR EXAMES A SOLICITAR: CHECKLIST E CONTROLE
# ==========================================
with tab_sol:
    renderizar_aba_exames_solicitar(nome_perfil)
