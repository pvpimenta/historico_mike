import hashlib
import json
import re
import time
from google import genai
from google.genai import types
from openai import OpenAI
import streamlit as st

from core.config import _s, para_numero
from core.exams import normalizar_itens, normalizar_parametros
from core.ocr import _foto_para_part, extrair_texto_imagem

MODELOS_GEMINI_CANDIDATOS = [
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]
MODELO_GROQ_PADRAO = "llama-3.3-70b-versatile"
MODELO_GROQ_ECONOMICO = "llama-3.1-8b-instant"


def _carregar_json(texto):
    t = re.sub(r"```(?:json)?|```", "", (texto or "")).strip()
    if not t:
        raise ValueError("A IA devolveu resposta vazia.")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        inicio, fim = t.find("{"), t.rfind("}")
        if inicio >= 0 and fim > inicio:
            return json.loads(t[inicio:fim + 1])
        raise


def _cache_ia():
    return st.session_state.setdefault("_cache_ia", {})


def _chave_cache(prefixo, texto):
    return f"{prefixo}:{hashlib.sha256(str(texto).encode('utf-8')).hexdigest()[:16]}"


def _erro_cota(e):
    t = str(e).lower()
    return any(x in t for x in ("429", "resource_exhausted", "quota", "rate limit", "too many requests"))


def _erro_modelo_indisponivel(e):
    t = str(e).lower()
    return "404" in t or "not found" in t or "not supported" in t or "deprecated" in t


def _erro_temporario(e):
    t = str(e).lower()
    return any(x in t for x in ("503", "500", "unavailable", "overloaded", "deadline", "timeout", "connection"))


def _gemini_disponivel():
    return bool(str(st.secrets.get("GEMINI_API_KEY", "")).strip())


def _groq_disponivel():
    return bool(str(st.secrets.get("GROQ_API_KEY", "")).strip())


@st.cache_resource
def _cliente_gemini():
    return genai.Client(api_key=str(st.secrets["GEMINI_API_KEY"]).strip())


def _descobrir_modelos_gemini_flash(client):
    descobertos = []
    try:
        for m in client.models.list():
            nome = str(getattr(m, "name", "") or "").replace("models/", "").strip()
            acoes = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            acoes_txt = " ".join(str(a).lower() for a in acoes)
            if not nome or any(k in nome for k in ("embedding", "imagen", "veo", "tts")):
                continue
            if acoes and "generatecontent" not in acoes_txt:
                continue
            if "flash" in nome.lower():
                descobertos.append(nome)
    except Exception:
        pass
    return descobertos


def _lista_modelos_gemini():
    modelos = []
    preferido = st.session_state.get("_modelo_gemini_ativo")
    if preferido:
        modelos.append(preferido)
    do_secret = str(st.secrets.get("GEMINI_MODEL", "")).strip()
    if do_secret and do_secret not in modelos:
        modelos.append(do_secret)
    for m in MODELOS_GEMINI_CANDIDATOS:
        if m not in modelos:
            modelos.append(m)
    return modelos


def _gemini_generate(contents, config=None):
    client = _cliente_gemini()
    modelos = _lista_modelos_gemini()
    ultimo_erro, tentou_descoberta, idx = None, False, 0
    while idx < len(modelos):
        modelo = modelos[idx]
        idx += 1
        for tentativa in range(2):
            try:
                resp = client.models.generate_content(model=modelo, contents=contents, config=config)
                st.session_state["_modelo_gemini_ativo"] = modelo
                return resp
            except Exception as e:
                ultimo_erro = e
                if _erro_modelo_indisponivel(e):
                    if not tentou_descoberta and idx == len(modelos):
                        tentou_descoberta = True
                        for novo in _descobrir_modelos_gemini_flash(client):
                            if novo not in modelos:
                                modelos.append(novo)
                    break
                if _erro_temporario(e) and tentativa == 0:
                    time.sleep(1.5)
                    continue
                raise
    raise ultimo_erro


def _chamar_gemini(prompt, json_mode=False, busca_web=False):
    cfg = {}
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    if busca_web:
        cfg["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    resp = _gemini_generate(prompt, config=types.GenerateContentConfig(**cfg) if cfg else None)
    return resp.text or ""


def _chamar_groq(prompt, json_mode=False, economico=False):
    client = OpenAI(api_key=str(st.secrets["GROQ_API_KEY"]).strip(), base_url="https://api.groq.com/openai/v1")
    if economico:
        modelo = str(st.secrets.get("GROQ_MODEL_FAST", MODELO_GROQ_ECONOMICO)).strip() or MODELO_GROQ_ECONOMICO
    else:
        modelo = str(st.secrets.get("GROQ_MODEL", MODELO_GROQ_PADRAO)).strip() or MODELO_GROQ_PADRAO
    kwargs = {"model": modelo, "messages": [{"role": "user", "content": prompt}], "temperature": 0.15}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return client.chat.completions.create(**kwargs).choices[0].message.content or ""


def chamar_ia_economica(prompt, json_mode=False):
    if _groq_disponivel():
        try:
            return _chamar_groq(prompt, json_mode=json_mode, economico=True), "Groq (pré-triagem free)"
        except Exception:
            pass
    if _gemini_disponivel():
        return _chamar_gemini(prompt, json_mode=json_mode), f"Gemini ({st.session_state.get('_modelo_gemini_ativo', 'flash')})"
    raise RuntimeError("Nenhum provedor de IA configurado (GEMINI_API_KEY ou GROQ_API_KEY).")


def executar_ia_com_fallback(acao_gemini, acao_groq=None, descricao="IA"):
    erro_gemini = None
    if _gemini_disponivel():
        try:
            return acao_gemini(), f"Gemini ({st.session_state.get('_modelo_gemini_ativo', 'flash')})"
        except Exception as e:
            erro_gemini = e
            if not acao_groq or not _groq_disponivel():
                if _erro_cota(e):
                    st.warning("Cota do Gemini esgotada. Configure `GROQ_API_KEY` (gratuito) nos secrets para fallback automático.")
                else:
                    st.error(f"Erro no Gemini ({descricao}): {e}")
                return None, None
            st.info(f"Gemini indisponível ({type(e).__name__}) — continuando com Groq...")
    if acao_groq and _groq_disponivel():
        try:
            return acao_groq(), "Groq"
        except Exception as e:
            st.error(f"Erro no Groq ({descricao}): {e}")
            return None, None
    if not erro_gemini:
        st.error("Nenhuma chave de IA configurada nos secrets (`GEMINI_API_KEY` ou `GROQ_API_KEY`).")
    return None, None


PROMPT_EXTRACAO_EXAME = """Você é um assistente veterinário. Analise este documento veterinário e devolva APENAS um JSON com:
{
  "data": "YYYY-MM-DD",
  "tipo_documento": "Tipo (Exame, Receita, Consulta, Vacina, Prescrição, Citologia etc.)",
  "medico": "Nome do veterinário ou clínica",
  "resumo": "Resumo clínico curto em português",
  "parametros": {
    "Nome do Parâmetro": {"valor": 0.0, "unidade": "unidade do laudo", "ref_min": null, "ref_max": null}
  },
  "itens": {
    "medicamentos": [
      {
        "nome": "Nome do fármaco", "dose": "ex: 1 comprimido", "via": "oral, tópico etc.",
        "uso": "interno ou externo", "inicio": "YYYY-MM-DD ou null", "condicional": "", "observacao": "",
        "fases": [{"frequencia": "ex: 12 em 12 horas", "intervalo_horas": 12, "duracao_dias": 7}]
      }
    ],
    "achados": [{"exame": "", "estrutura": "", "quantidade": null, "unidade": "", "comparador": "", "descricao": ""}],
    "retornos": [{"descricao": "", "prazo_min_dias": null, "prazo_max_dias": null, "data": null}]
  }
}
Regras: Em exames, extraia TODOS os parâmetros numéricos com unidade e faixa de referência do laudo. Em receitas, só peso/sinais vitais em parametros; remédios vão em itens.medicamentos. Use ponto decimal."""


def ler_exame_com_ia(texto, imagens=None, data_fallback=None):
    imagens = list(imagens or [])
    chave = _chave_cache("exame", (texto or "")[:3000] + f"|imgs:{len(imagens)}")
    if chave in _cache_ia():
        return _cache_ia()[chave]

    def _via_gemini():
        partes = [PROMPT_EXTRACAO_EXAME]
        if texto and texto.strip():
            partes.append(f"\nTexto extraído:\n{texto[:14000]}")
        for img in imagens[:6]:
            partes.append(_foto_para_part(img))
        resp = _gemini_generate(partes, config=types.GenerateContentConfig(response_mime_type="application/json"))
        return _carregar_json(resp.text or "")

    def _via_groq():
        txt = texto or ""
        if not txt.strip() and imagens:
            txt = "\n".join(extrair_texto_imagem(im) for im in imagens[:4])
        if not txt.strip():
            raise ValueError("Sem texto legível para enviar ao Groq.")
        return _carregar_json(_chamar_groq(f"{PROMPT_EXTRACAO_EXAME}\n\nDocumento:\n{txt[:14000]}", json_mode=True))

    dados, prov = executar_ia_com_fallback(_via_gemini, _via_groq, "leitura de documento")
    if not isinstance(dados, dict):
        return None, prov
    dados["parametros"] = normalizar_parametros(dados.get("parametros"))
    dados["itens"] = normalizar_itens(dados.get("itens"))
    if not _s(dados.get("data")) and data_fallback:
        dados["data"] = data_fallback
    _cache_ia()[chave] = (dados, prov)
    return dados, prov


PROMPT_ROTULO = """Leia o rótulo / tabela de níveis de garantia desta ração ou alimento veterinário e devolva APENAS JSON:
{
  "marca_produto": "Marca e nome completo do produto",
  "indicacao": "ex: Renal, Hipoalergênica, Manutenção, Sênior etc.",
  "kcal_kg": 0, "proteina": 0.0, "gordura": 0.0, "fosforo": 0.0,
  "sodio": 0.0, "calcio": 0.0, "fibra": 0.0, "umidade": 0.0,
  "observacoes": "Resumo breve de ingredientes principais / restrições"
}
Regras: valores em % (exceto kcal_kg). Converta g/kg dividindo por 10 e mg/kg dividindo por 10000. Se não encontrar, use 0."""

DIETA_VAZIA = {
    "marca_produto": "", "indicacao": "", "kcal_kg": 0.0, "proteina": 0.0, "gordura": 0.0,
    "fosforo": 0.0, "sodio": 0.0, "calcio": 0.0, "fibra": 0.0, "umidade": 0.0, "observacoes": "",
}


def _normalizar_dieta(bruto):
    d = dict(DIETA_VAZIA)
    if not isinstance(bruto, dict):
        return d
    for k in ("marca_produto", "indicacao", "observacoes"):
        d[k] = _s(bruto.get(k))
    for k in ("kcal_kg", "proteina", "gordura", "fosforo", "sodio", "calcio", "fibra", "umidade"):
        v = para_numero(bruto.get(k), ponto_decimal=True)
        d[k] = float(v) if v is not None and v >= 0 else 0.0
    return d


def analisar_rotulo_com_ia(texto="", imagens=None):
    imagens = list(imagens or [])

    def _via_gemini():
        partes = [PROMPT_ROTULO]
        if texto and texto.strip():
            partes.append(f"\nTexto do rótulo:\n{texto[:10000]}")
        for img in imagens[:4]:
            partes.append(_foto_para_part(img))
        resp = _gemini_generate(partes, config=types.GenerateContentConfig(response_mime_type="application/json"))
        return _normalizar_dieta(_carregar_json(resp.text or ""))

    def _via_groq():
        txt = texto or ""
        if not txt.strip() and imagens:
            txt = "\n".join(extrair_texto_imagem(im) for im in imagens[:3])
        if not txt.strip():
            raise ValueError("Sem texto para leitura do rótulo.")
        return _normalizar_dieta(_carregar_json(_chamar_groq(f"{PROMPT_ROTULO}\n\nRótulo:\n{txt[:10000]}", json_mode=True)))

    return executar_ia_com_fallback(_via_gemini, _via_groq, "leitura de rótulo")


def pesquisar_rotulo_na_internet(marca_produto, nutrientes_faltantes=None):
    falt = ", ".join(nutrientes_faltantes or ["proteína", "gordura", "fósforo", "sódio", "cálcio", "kcal/kg"])
    prompt = f"Pesquise os níveis de garantia oficiais da ração veterinária '{marca_produto}'. Foque em: {falt}.\n{PROMPT_ROTULO}"
    return executar_ia_com_fallback(
        lambda: _normalizar_dieta(_carregar_json(_chamar_gemini(prompt, json_mode=False, busca_web=True))),
        lambda: _normalizar_dieta(_carregar_json(_chamar_groq(prompt, json_mode=True))),
        "pesquisa nutricional",
    )
