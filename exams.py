import datetime
import difflib
import json
import math
import re
import pandas as pd

from core.config import (
    FORMATO_DATA_BR,
    TIPO_FAIXA,
    _chave,
    _chave_param,
    _hoje_br,
    _s,
    formatar_data_br,
    para_numero,
    parse_data,
)

_CHAVES_NOME_PARAM = ("parametro", "nome", "name", "exame")

_APELIDOS = {
    "Hemácias": ["hemacias", "eritrocitos", "rbc", "hemacias totais", "contagem de hemacias"],
    "Hemoglobina": ["hemoglobina", "hgb", "hb"],
    "Hematócrito": ["hematocrito", "ht", "hct", "volume globular", "vg", "pcv"],
    "VCM": ["vcm", "mcv", "volume corpuscular medio"],
    "HCM": ["hcm", "mch", "hemoglobina corpuscular media"],
    "CHCM": ["chcm", "mchc", "concentracao de hemoglobina corpuscular media"],
    "Leucócitos": ["leucocitos", "leucocitos totais", "wbc", "global de leucocitos"],
    "Plaquetas": ["plaquetas", "plt", "contagem de plaquetas"],
    "Ureia": ["ureia"],
    "Creatinina": ["creatinina"],
    "ALT (TGP)": ["alt", "tgp", "alanina aminotransferase", "alt tgp", "tgp alt"],
    "Fosfatase Alcalina": ["fosfatase alcalina", "fa", "alp", "fal"],
    "Glicose": ["glicose", "glicemia", "glucose"],
    "Proteínas Totais": ["proteinas totais", "proteina total"],
    "Albumina": ["albumina"],
    "Fósforo": ["fosforo", "fosforo inorganico"],
    "Cálcio": ["calcio", "calcio total"],
    "Colesterol": ["colesterol", "colesterol total"],
    "Sódio": ["sodio"],
    "Potássio": ["potassio"],
    "SDMA": ["sdma"],
    "Bilirrubina Total": ["bilirrubina total"],
    "Peso": ["peso", "peso corporal", "peso vivo", "weight", "peso kg"],
    "Pressão Arterial Sistólica": ["pressao arterial sistolica", "pressao sistolica", "pas", "sistolica"],
    "Pressão Arterial Diastólica": ["pressao arterial diastolica", "pressao diastolica", "pad", "diastolica"],
    "Pressão Arterial Média": ["pressao media", "pressao arterial media", "pam"],
    "Pressão Arterial Máxima": ["pressao maxima", "pressao arterial maxima"],
    "Pressão Arterial Mínima": ["pressao minima", "pressao arterial minima"],
    "Temperatura": ["temperatura", "temperatura retal", "temp"],
    "Frequência Cardíaca": ["frequencia cardiaca", "fc"],
    "Frequência Respiratória": ["frequencia respiratoria", "fr", "frr"],
    "Neutrófilos": ["neutrofilos", "neutrofilos totais"],
    "Segmentados": ["segmentados", "neutrofilos segmentados"],
    "Bastonetes": ["bastonetes", "neutrofilos bastonetes"],
    "Linfócitos": ["linfocitos", "linfocitos totais"],
    "Monócitos": ["monocitos"],
    "Eosinófilos": ["eosinofilos"],
    "Basófilos": ["basofilos"],
    "Globulina": ["globulina", "globulinas"],
    "Relação Albumina/Globulina": ["relacao albumina/globulina", "relacao a/g", "relacao albumina globulina", "a/g"],
    "Cálcio Iônico": ["calcio ionico", "calcio ionizado"],
    "pH Urinário": ["ph", "ph urinario", "ph urina"],
    "Densidade Urinária": ["densidade", "densidade urinaria"],
    "Volume Urinário (mL)": ["volume", "volume ml", "volume urinario", "volume urinario ml"],
    "Proteína Urinária": [
        "proteina urinaria", "proteinas urinarias", "proteina urinaria mg dl",
        "proteinas urinarias mg dl", "proteina urinaria g dl", "proteinas urinarias g dl",
    ],
    "Creatinina Urinária": ["creatinina urinaria", "creatinina urinaria mg dl", "creatinina urinaria g dl"],
    "Relação Proteína/Creatinina Urinária": [
        "relacao proteina/creatinina", "relacao proteina creatinina",
        "relacao proteina/creatinina urinaria", "upc", "rpc",
    ],
    "Hemácias na Urina (por mL)": ["hemacias por ml", "hemacias urinarias"],
    "Cilindros Hialinos (por campo)": ["cilindros hialinos por cpa", "cilindros hialinos"],
    "Células Caudadas (por campo)": ["celulas caudadas por cga", "celulas caudadas"],
    "Células de Transição (por campo)": ["celulas transicionais por cga", "celulas transicionais"],
}

_ALIAS_MAP = {}
for _nome, _lista in _APELIDOS.items():
    _ALIAS_MAP[_chave_param(_nome)] = _nome
    for _ap in _lista:
        _ALIAS_MAP[_chave_param(_ap)] = _nome

_CATALOGO_ALIAS_ATIVO = {}
_CATALOGO_UNIDADES_ATIVO = {}
_CATALOGO_GRUPOS_ATIVO = {}

_GRUPOS_PARAMETROS_CATALOGO = ["Hemograma", "Bioquímica", "Urina", "Citologia", "Acompanhamento", "Outros"]

REFERENCIAS_PADRAO = {
    "Hemácias": {"cao": (5.5, 8.5), "gato": (5.0, 10.0), "unidade": "milhões/µL"},
    "Hemoglobina": {"cao": (12.0, 18.0), "gato": (8.0, 15.0), "unidade": "g/dL"},
    "Hematócrito": {"cao": (37.0, 55.0), "gato": (24.0, 45.0), "unidade": "%"},
    "VCM": {"cao": (60.0, 77.0), "gato": (39.0, 55.0), "unidade": "fL"},
    "HCM": {"cao": (19.5, 24.5), "gato": (13.0, 17.0), "unidade": "pg"},
    "CHCM": {"cao": (32.0, 36.0), "gato": (30.0, 36.0), "unidade": "g/dL"},
    "Leucócitos": {"cao": (6000, 17000), "gato": (5500, 19500), "unidade": "/µL", "milhar": True},
    "Plaquetas": {"cao": (200000, 500000), "gato": (300000, 800000), "unidade": "/µL", "milhar": True},
    "Ureia": {"cao": (21.0, 60.0), "gato": (42.0, 64.0), "unidade": "mg/dL"},
    "Creatinina": {"cao": (0.5, 1.5), "gato": (0.8, 1.8), "unidade": "mg/dL"},
    "ALT (TGP)": {"cao": (10.0, 100.0), "gato": (10.0, 100.0), "unidade": "U/L"},
    "Fosfatase Alcalina": {"cao": (20.0, 150.0), "gato": (10.0, 100.0), "unidade": "U/L"},
    "Glicose": {"cao": (70.0, 120.0), "gato": (70.0, 150.0), "unidade": "mg/dL"},
    "Proteínas Totais": {"cao": (5.5, 7.5), "gato": (6.0, 8.0), "unidade": "g/dL"},
    "Albumina": {"cao": (2.3, 3.8), "gato": (2.5, 3.9), "unidade": "g/dL"},
    "Fósforo": {"cao": (2.5, 6.8), "gato": (3.0, 7.0), "unidade": "mg/dL"},
    "Cálcio": {"cao": (9.0, 11.8), "gato": (8.5, 11.5), "unidade": "mg/dL"},
    "Colesterol": {"cao": (110.0, 320.0), "gato": (65.0, 225.0), "unidade": "mg/dL"},
    "Sódio": {"cao": (141.0, 152.0), "gato": (147.0, 156.0), "unidade": "mEq/L"},
    "Potássio": {"cao": (3.6, 5.6), "gato": (3.6, 5.5), "unidade": "mEq/L"},
    "SDMA": {"cao": (0.0, 14.0), "gato": (0.0, 14.0), "unidade": "µg/dL"},
    "Bilirrubina Total": {"cao": (0.0, 0.6), "gato": (0.0, 0.4), "unidade": "mg/dL"},
}

_PARAMS_ACOMPANHAMENTO = (
    "Peso", "Pressão Arterial Sistólica", "Pressão Arterial Diastólica",
    "Pressão Arterial Média", "Pressão Arterial Máxima", "Pressão Arterial Mínima",
    "Temperatura", "Frequência Cardíaca", "Frequência Respiratória",
)
_UNIDADE_PADRAO = {
    "Peso": "kg",
    "Temperatura": "°C",
    "Frequência Cardíaca": "bpm",
    "Frequência Respiratória": "mpm",
    **{n: "mmHg" for n in _PARAMS_ACOMPANHAMENTO if n.startswith("Pressão")},
}
_GRUPO_HEMOGRAMA = {
    "Hemácias", "Hemoglobina", "Hematócrito", "VCM", "HCM", "CHCM", "Leucócitos", "Plaquetas",
    "Neutrófilos", "Segmentados", "Bastonetes", "Linfócitos", "Monócitos", "Eosinófilos", "Basófilos",
    "Neutrófilos Segmentados", "Neutrófilos Bastonetes",
}
_GRUPO_BIOQUIMICA = {
    "Ureia", "Creatinina", "ALT (TGP)", "Fosfatase Alcalina", "Glicose", "Proteínas Totais",
    "Proteínas Totais Plasmáticas", "Albumina", "Globulina", "Relação Albumina/Globulina", "Fósforo",
    "Cálcio", "Cálcio Iônico", "Colesterol", "Sódio", "Potássio", "SDMA", "Bilirrubina Total",
}
_ORDEM_GRUPOS = ["Acompanhamento", "Hemograma", "Bioquímica", "Urina", "Citologia", "Outros"]
_CONTAGENS_ABSOLUTAS = {"Neutrófilos", "Segmentados", "Bastonetes", "Linfócitos", "Monócitos", "Eosinófilos", "Basófilos"}
_RE_PARAM_IGNORADO = re.compile(r"^(idade( |$)|numero (de )?afericoes)")
_RE_GATO = re.compile(r"\b(gat[oa]s?|gatinh[oa]s?|felin[oa]s?|cat|persa|siames|siamesa|maine coon|angora|sphynx|ragdoll|british shorthair)\b")
_RE_CAO = re.compile(r"\b(cao|caes|cachorr[oa]|canin[oa]|dog)\b")
_RE_PONTO_DECIMAL = re.compile(r"densidade|relacao|creatinina|\bph\b|\bu?pc\b|\brpc\b")

ROTULO_STATUS = {"normal": "🟢 Normal", "abaixo": "🔻 Abaixo", "acima": "🔺 Acima", "sem_ref": "⚪ Sem referência"}
_ORDEM_STATUS = {"acima": 0, "abaixo": 1, "normal": 2, "sem_ref": 3}
_COR_STATUS = {"normal": "#2E8B57", "abaixo": "#D64541", "acima": "#D64541", "sem_ref": "#1B4F72"}
ROTULO_EVOLUCAO = {
    "piorando": "🔴 Piorando",
    "fora_estavel": "🟠 Fora da faixa (estável)",
    "melhorando": "🟢 Melhorando",
    "dentro": "✅ Dentro da faixa",
    "sem_ref": "⚪ Sem faixa de referência",
}
_ORDEM_EVOLUCAO = {"piorando": 0, "fora_estavel": 1, "melhorando": 2, "dentro": 3, "sem_ref": 4}
ROTULO_ORIGEM = {
    "laudo": "📄 faixa lida do laudo",
    "padrão": "📚 faixa padrão genérica",
    "IA": "✨ faixa sugerida pela IA",
    "personalizada": "✏️ faixa personalizada",
    "—": "sem faixa",
}
_COLUNAS_EXAMES = ["data", "parametro", "valor", "unidade", "ref_min", "ref_max", "origem_ref", "grupo", "registro_id", "documento"]
_NUMEROS_EXTENSO = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4}
NUTRIENTES_DIETA = ["Proteína Bruta", "Gordura (Extrato Etéreo)", "Fósforo", "Sódio", "Cálcio"]


def configurar_catalogo_parametros(catalogo):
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


def _como_dict(params):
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
                convertido.setdefault(str(nome), {k: v for k, v in item.items() if k not in _CHAVES_NOME_PARAM})
        params = convertido
    return params if isinstance(params, dict) else {}


def normalizar_nome_parametro(nome):
    original = str(nome).strip()
    if re.search(r"\(\s*(%|abs|relat)", original, re.I):
        candidatos = [_chave_param(original)]
    else:
        candidatos = [_chave_param(original), _chave_param(re.sub(r"\(.*?\)", "", original))]
        candidatos += [_chave_param(m) for m in re.findall(r"\((.*?)\)", original)]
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
    base = re.sub(r"\s*\(.*?\)\s*", "", str(nome_pad)).strip()
    grupo_personalizado = _CATALOGO_GRUPOS_ATIVO.get(_chave_param(nome_pad))
    if grupo_personalizado:
        return grupo_personalizado
    if nome_pad in _PARAMS_ACOMPANHAMENTO:
        return "Acompanhamento"
    if "citolog" in _chave_param(nome_pad):
        return "Citologia"
    if re.search(r"urin|por campo|na urina", _chave_param(nome_pad)):
        return "Urina"
    if base in _GRUPO_HEMOGRAMA:
        return "Hemograma"
    if base in _GRUPO_BIOQUIMICA:
        return "Bioquímica"
    return "Outros"


def motivo_parametro_ignorado(nome_pad, tipo=""):
    if _RE_PARAM_IGNORADO.search(_chave_param(nome_pad)):
        return "não é medida clínica (idade / nº de aferições)"
    if re.search(r"receita|atestado|fatura", str(tipo), re.I) and nome_pad not in _PARAMS_ACOMPANHAMENTO:
        return "valor de receita (dose, quantidade etc.): só peso e sinais vitais entram"
    return ""


def _ajustar_escala(nome, valor, unid):
    base = re.sub(r"\s*\(.*?\)", "", nome).strip()
    eh_contagem = base in ("Leucócitos", "Plaquetas") or base in _CONTAGENS_ABSOLUTAS
    if not eh_contagem or "%" in nome or "%" in (unid or ""):
        return valor, unid, 1
    if re.search(r"10\s*(\^\s*3|³|e3)|mil/", (unid or "").lower()):
        return valor * 1000, "/µL", 1000
    if base in ("Leucócitos", "Plaquetas") and 0 < valor < 1000:
        return valor * 1000, "/µL", 1000
    if base in _CONTAGENS_ABSOLUTAS and 0 < valor < 100:
        milesimos = round(valor * 1000)
        if abs(valor * 1000 - milesimos) < 1e-6 and milesimos % 10 != 0:
            return float(milesimos), unid or "/µL", 1000
    return valor, unid, 1


def detectar_especie(texto):
    t = _chave(texto or "")
    if _RE_CAO.search(t):
        return "cao"
    return "gato" if _RE_GATO.search(t) else "cao"


def ref_valida(rmin, rmax):
    try:
        return (
            rmin is not None
            and rmax is not None
            and not pd.isna(rmin)
            and not pd.isna(rmax)
            and float(rmax) > float(rmin)
        )
    except (TypeError, ValueError):
        return False


def _normalizar_faixa(rmin, rmax):
    rmin = None if rmin is None or pd.isna(rmin) else float(rmin)
    rmax = None if rmax is None or pd.isna(rmax) else float(rmax)
    if rmax is None or rmax <= 0:
        return None, None
    if rmin is None:
        rmin = 0.0
    return (rmin, rmax) if rmax > rmin else (None, None)


def classificar_valor(valor, rmin, rmax):
    if not ref_valida(rmin, rmax):
        return "sem_ref"
    if valor < rmin:
        return "abaixo"
    if valor > rmax:
        return "acima"
    return "normal"


def extrair_valor_param(bruto, nome=""):
    dec = bool(nome) and bool(_RE_PONTO_DECIMAL.search(_chave_param(nome)))
    if isinstance(bruto, dict):
        return (
            para_numero(bruto.get("valor"), dec),
            str(bruto.get("unidade") or "").strip(),
            para_numero(bruto.get("ref_min"), dec),
            para_numero(bruto.get("ref_max"), dec),
        )
    return para_numero(bruto, dec), "", None, None


def _iterar_parametros(params):
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            return
    if isinstance(params, list):
        for item in params:
            if not isinstance(item, dict):
                continue
            nome = next((item.get(k) for k in _CHAVES_NOME_PARAM if item.get(k)), None)
            if nome:
                bruto = {k: v for k, v in item.items() if k not in _CHAVES_NOME_PARAM}
                yield str(nome), bruto
    elif isinstance(params, dict):
        yield from params.items()


def detectar_duplicidades_parametros(params):
    vistos, duplicados = {}, []
    for nome, bruto in _iterar_parametros(params):
        valor, _, _, _ = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome)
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


def normalizar_parametros(params):
    saida, vistos = {}, set()
    for nome, bruto in _iterar_parametros(params):
        valor, unid, rmin, rmax = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome)
        if not unid:
            unid = _CATALOGO_UNIDADES_ATIVO.get(_chave_param(nome_pad), "")
        if motivo_parametro_ignorado(nome_pad):
            continue
        chave = _chave_param(nome_pad)
        if chave in vistos:
            continue
        vistos.add(chave)
        saida[nome_pad] = {"valor": valor, "unidade": unid, "ref_min": rmin, "ref_max": rmax}
    return saida


def parse_intervalo_horas(texto):
    t = _chave(_s(texto))
    if not t:
        return None
    fator = lambda u: 1 if u.startswith("h") else 24 if u.startswith("d") else 168
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*h?\s*(?:em|/)\s*\1\s*h", t)
    if m:
        return float(m.group(1).replace(",", "."))
    m = re.search(r"\b(\d+)\s*(?:em|/)\s*\1\s*(horas?|dias?|semanas?)\b", t)
    if m:
        return float(m.group(1)) * fator(m.group(2))
    m = re.search(r"\b(sid|bid|tid|qid)\b", t)
    if m:
        return {"sid": 24.0, "bid": 12.0, "tid": 8.0, "qid": 6.0}[m.group(1)]
    m = re.search(r"\bq\s?(\d+)\s?h\b", t)
    if m:
        return float(m.group(1))
    m = re.search(r"\b(?:a cada|cada)\s+(\d+(?:[.,]\d+)?)\s*(horas?|hrs?|h|dias?|semanas?)\b", t)
    if m:
        return float(m.group(1).replace(",", ".")) * fator(m.group(2))
    m = re.search(r"\b(\d+|uma?|dois|duas|tres|quatro)\s*(?:x|vez(?:es)?)\s*(?:ao|por|/|na|no)?\s*(dia|semana|mes)", t)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _NUMEROS_EXTENSO[m.group(1)]
        return {"dia": 24, "semana": 168, "mes": 720}[m.group(2)] / max(n, 1)
    m = re.search(r"\bde\s+(\d+(?:[.,]\d+)?)\s*(horas?|hrs?|h)\b", t)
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
            brutas = [{
                "frequencia": m.get("frequencia"),
                "intervalo_horas": m.get("intervalo_horas"),
                "duracao_dias": m.get("duracao_dias"),
                "duracao": m.get("duracao"),
            }]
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
        meds.append({
            "nome": nome, "dose": _s(m.get("dose")), "via": _s(m.get("via")), "uso": _s(m.get("uso")),
            "inicio": ini.isoformat() if ini else "", "condicional": _s(m.get("condicional")),
            "observacao": _s(m.get("observacao")), "fases": fases,
        })
    for a in d.get("achados") or []:
        if not isinstance(a, dict):
            continue
        estrutura, desc = _s(a.get("estrutura")), _s(a.get("descricao"))
        if not (estrutura or desc):
            continue
        achados.append({
            "exame": _s(a.get("exame")), "estrutura": estrutura,
            "quantidade": para_numero(a.get("quantidade")), "unidade": _s(a.get("unidade")),
            "comparador": _s(a.get("comparador")), "descricao": desc,
        })
    for r in d.get("retornos") or []:
        if not isinstance(r, dict) or not _s(r.get("descricao")):
            continue
        pmin = para_numero(r.get("prazo_min_dias"))
        pmax = para_numero(r.get("prazo_max_dias"))
        pfix = para_numero(r.get("prazo_dias"))
        pmin = pmin if pmin is not None else pfix
        pmax = pmax if pmax is not None else pfix
        pmin = pmin if pmin is not None else pmax
        pmax = pmax if pmax is not None else pmin
        dt = parse_data(r.get("data"))
        retornos.append({
            "descricao": _s(r.get("descricao")),
            "prazo_min_dias": pmin,
            "prazo_max_dias": pmax,
            "data": dt.isoformat() if dt else "",
        })
    saida = {}
    if meds:
        saida["medicamentos"] = meds
    if achados:
        saida["achados"] = achados
    if retornos:
        saida["retornos"] = retornos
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
    it, saida = normalizar_itens(itens), {}
    if it.get("medicamentos"):
        saida["💊 Medicamentos"] = pd.DataFrame([{
            "Medicamento": m["nome"], "Dose": m["dose"] or "—", "Via": m["via"] or "—",
            "Esquema": _texto_esquema(m),
            "Observações": " · ".join(x for x in (m["condicional"], m["observacao"]) if x) or "—",
        } for m in it["medicamentos"]])
    if it.get("achados"):
        saida["🔬 Achados"] = pd.DataFrame([{
            "Exame": a["exame"] or "—", "Achado": a["estrutura"] or a["descricao"],
            "Quantidade": (
                f"{a['comparador']} {a['quantidade']:g} {a['unidade']}".strip()
                if a["quantidade"] is not None else (a["descricao"] or "—")
            ),
        } for a in it["achados"]])
    if it.get("retornos"):
        saida["🔔 Retornos e exames"] = pd.DataFrame([
            {"O quê": r["descricao"], "Prazo": _texto_prazo(r)} for r in it["retornos"]
        ])
    return saida


def _data_reavaliacao(itens, data_doc):
    prazos = [
        r.get("prazo_max_dias") or r.get("prazo_min_dias")
        for r in itens.get("retornos", [])
        if re.search(r"reavalia|retorn", _chave(r.get("descricao", "")))
    ]
    prazos = [p for p in prazos if p]
    return data_doc + datetime.timedelta(days=int(math.ceil(max(prazos)))) if prazos else None


def montar_tratamentos(df_hist):
    colunas = [
        "registro_id", "data_doc", "medico", "medicamento", "dose", "via",
        "inicio", "fim", "aberto", "condicional", "observacao", "esquema", "segmentos",
    ]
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
                else:
                    fim_seg = reav if reav and reav > t else t + datetime.timedelta(days=14)
                    texto_uso = _chave(f"{m.get('uso', '')} {m.get('observacao', '')} {f.get('frequencia', '')}")
                    if "continu" in texto_uso and not (reav and reav > t):
                        fim_seg = max(fim_seg, _hoje_br() + datetime.timedelta(days=30))
                    segmentos.append({"fase": f, "ini": t, "fim": fim_seg, "definido": False})
                    aberto, t = True, fim_seg
                    break
            linhas.append({
                "registro_id": r.get("id"), "data_doc": data_doc, "medico": _s(r.get("medico")),
                "medicamento": m["nome"], "dose": m["dose"], "via": m["via"], "inicio": inicio,
                "fim": segmentos[-1]["fim"] if segmentos else None, "aberto": aberto,
                "condicional": m["condicional"], "observacao": m["observacao"],
                "esquema": _texto_esquema(m), "segmentos": segmentos,
            })
    return pd.DataFrame(linhas, columns=colunas)


def _dias_com_dose(seg):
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
    if todos[-1] >= _hoje_br():
        ini = max(ini, _hoje_br() - datetime.timedelta(days=7))
    fim = min(todos[-1], ini + datetime.timedelta(days=max_dias - 1))
    idx = [ini + datetime.timedelta(days=k) for k in range((fim - ini).days + 1)]
    df = pd.DataFrame({m: [f"{v[d]}×" if d in v else "" for d in idx] for m, v in por_med.items()}, index=idx)
    return df, sorted(set(sem_freq))


def doses_do_dia(trat, dia):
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
    return {
        (_chave_param(n), round(v["valor"], 4), _chave(v.get("unidade", "")))
        for n, v in normalizar_parametros(parametros).items()
    }


def _dict_registro(r):
    return dict(
        paciente=_s(r.get("paciente")), data=r.get("data"), tipo=_s(r.get("tipo_documento")),
        medico=_s(r.get("medico")), parametros=r.get("parametros"), resumo=_s(r.get("resumo")),
    )


def _similaridade_registros(a, b, limiar_resumo=0.85, limiar_valores=0.8):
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


def buscar_duplicados(df_hist, paciente, data, tipo, parametros, resumo, limiar_resumo=0.85, limiar_valores=0.8, medico=""):
    if df_hist is None or df_hist.empty or "paciente" not in df_hist.columns:
        return []
    novo = dict(paciente=paciente, data=data, tipo=tipo, medico=medico, parametros=parametros, resumo=resumo)
    achados = []
    for _, r in df_hist.iterrows():
        res = _similaridade_registros(novo, _dict_registro(r), limiar_resumo, limiar_valores)
        if res:
            sim, motivo = res
            achados.append({
                "ID": r.get("id"), "Data": formatar_data_br(r.get("data")),
                "Tipo": _s(r.get("tipo_documento")), "Semelhança": f"{sim:.0%}", "Motivo": motivo,
            })
    return achados


def _pontuacao_registro(r):
    return (
        1 if normalizar_itens(r.get("itens")) else 0,
        len(_assinatura_valores(r.get("parametros"))),
        _s(r.get("created_at")),
        _s(r.get("id")),
    )


def grupos_duplicados(df_hist, paciente):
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
    linhas = []
    for nome, bruto in _como_dict(params).items():
        valor, unid, rmin, rmax = extrair_valor_param(bruto, nome)
        if valor is None:
            continue
        nome_pad = normalizar_nome_parametro(nome)
        a, b = _normalizar_faixa(rmin, rmax)
        situacao = classificar_valor(valor, a, b) if a is not None else "sem_ref"
        alerta = ""
        if a is not None and (valor == b or (a > 0 and valor == a)):
            alerta = "⚠️ igual ao limite da referência — confira"
        padrao = REFERENCIAS_PADRAO.get(nome_pad)
        if not alerta and padrao and not padrao.get("milhar"):
            lo, hi = padrao[especie]
            if valor > hi * 10 or (lo > 0 and valor < lo / 10):
                alerta = "⚠️ muito fora do esperado — confira com a foto"
        linhas.append({
            "Parâmetro": nome_pad, "Resultado": f"{valor:g}", "Unidade": unid or "—",
            "Referência do laudo": f"{a:g} – {b:g}" if a is not None else "—",
            "Situação": ROTULO_STATUS[situacao], "Alerta": alerta,
        })
    return pd.DataFrame(linhas)


def _texto_documento(r, tipo):
    partes = [tipo or "Registro"]
    medico = _s(r.get("medico"))
    if medico and medico not in ("—", "-"):
        partes.append(medico)
    return " · ".join(partes) + (f" (#{_s(r.get('id'))})" if _s(r.get("id")) else "")


def _inferir_unidade_parametro(nome_original, unidade, nome_pad):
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
                    a_, b_ = _normalizar_faixa(bruto.get("ref_min"), bruto.get("ref_max"))
                    overrides[normalizar_nome_parametro(nome)] = (a_, b_, _s(bruto.get("unidade"))) if a_ is not None else None
            continue
        if re.search(r"nutri|lembrete|medicament", tipo, re.I):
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
            nome_pad = normalizar_nome_parametro(nome)
            if motivo_parametro_ignorado(nome_pad, tipo):
                continue
            unid = _inferir_unidade_parametro(nome, unid, nome_pad)
            valor, unid, fator = _ajustar_escala(nome_pad, valor, unid)
            if fator != 1:
                rmin = rmin * fator if rmin is not None and abs(rmin) < 1000 else rmin
                rmax = rmax * fator if rmax is not None and abs(rmax) < 1000 else rmax
            linhas.append({
                "data": pd.Timestamp(data), "parametro": nome_pad, "valor": valor,
                "unidade": unid or _UNIDADE_PADRAO.get(nome_pad, ""), "ref_min": rmin, "ref_max": rmax,
                "registro_id": registro_id, "documento": documento,
            })
        for a in achados:
            if a["quantidade"] is None or not a["estrutura"]:
                continue
            nome_ach = f"{a['estrutura']} ({a['exame'] or 'citologia'}{', ' + a['unidade'] if a['unidade'] else ''})"
            linhas.append({
                "data": pd.Timestamp(data), "parametro": nome_ach, "valor": float(a["quantidade"]),
                "unidade": a["unidade"], "ref_min": None, "ref_max": None,
                "registro_id": registro_id, "documento": documento,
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

    for nome_base, grupo_unidades in df.groupby("parametro", sort=False):
        unidades = {str(x).strip() for x in grupo_unidades["unidade"] if str(x).strip()}
        tem_sem_unidade = grupo_unidades["unidade"].fillna("").astype(str).str.strip().eq("").any()
        if len(unidades) > 1 or (len(unidades) == 1 and tem_sem_unidade):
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
            "Parâmetro": p, "Grupo": ult["grupo"], "Último valor": f"{ult['valor']:g}{unid}",
            "Referência": ref_txt, "Situação": ROTULO_STATUS[status],
            "Variação": f"{ult['valor'] - ant:+g}" if ant is not None else "—",
            "Data": ult["data"].strftime(FORMATO_DATA_BR), "Medições": len(g),
            "status": status, "_ordem": _ORDEM_STATUS[status],
        })
    df = pd.DataFrame(linhas).sort_values(["_ordem", "Parâmetro"]).drop(columns="_ordem")
    return df.reset_index(drop=True)


def _dist_faixa(v, rmin, rmax):
    amp = float(rmax) - float(rmin)
    if v < rmin:
        return (rmin - v) / amp
    if v > rmax:
        return (v - rmax) / amp
    return 0.0


def _regressao(datas, valores):
    datas = list(datas)
    n = len(datas)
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
    datas = list(datas)
    reg = _regressao(datas, valores)
    if not reg:
        return None
    a, b, total = reg
    return datas[0], datas[-1], a, a + b * total


def analisar_tendencias(df_ex, hoje=None, limiar_pct=5.0):
    hoje = hoje or _hoje_br()
    linhas = []
    for p, g_bruto in df_ex.groupby("parametro"):
        g_bruto = g_bruto.sort_values("data", kind="stable")
        g = (
            g_bruto.groupby("data", as_index=False, sort=True)
            .agg(
                valor=("valor", "median"), unidade=("unidade", "last"),
                grupo=("grupo", "last"), ref_min=("ref_min", "last"), ref_max=("ref_max", "last"),
            )
        )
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
            "fora_seguidas": fora_seg, "dias_desde": (hoje - d1.date()).days, "historico": vals,
        })
    cols = [
        "parametro", "grupo", "n", "unidade", "data_ini", "valor_ini", "data_fim", "valor_fim",
        "delta", "delta_pct", "tendencia", "inclinacao_mes", "evolucao", "pct_dentro",
        "fora_seguidas", "dias_desde", "historico",
    ]
    df = pd.DataFrame(linhas, columns=cols)
    if df.empty:
        return df
    df["_o"] = df["evolucao"].map(_ORDEM_EVOLUCAO)
    return df.sort_values(["_o", "parametro"]).drop(columns="_o").reset_index(drop=True)


def alertas_dashboard(tend, dias_desatualizado=120):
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
    def _resumo_dia(data_ref):
        dia = df_ex[df_ex["data"] == pd.Timestamp(data_ref)]
        if dia.empty:
            return pd.DataFrame(columns=["valor", "grupo", "unidade", "ref_min", "ref_max"]).rename_axis("parametro")
        return (
            dia.groupby("parametro", as_index=True)
            .agg(valor=("valor", "median"), grupo=("grupo", "last"), unidade=("unidade", "last"),
                 ref_min=("ref_min", "last"), ref_max=("ref_max", "last"))
        )
    a, b = _resumo_dia(d_a), _resumo_dia(d_b)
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
        linhas.append({
            "parametro": p, "grupo": b.loc[p, "grupo"], "unidade": str(b.loc[p, "unidade"] or ""),
            "valor_a": va, "valor_b": vb, "delta": vb - va,
            "delta_pct": (vb - va) / abs(va) * 100 if va else None,
            "situacao_a": ROTULO_STATUS[sa], "situacao_b": ROTULO_STATUS[sb], "resultado": resultado,
        })
    cols = ["parametro", "grupo", "unidade", "valor_a", "valor_b", "delta", "delta_pct", "situacao_a", "situacao_b", "resultado"]
    return pd.DataFrame(linhas, columns=cols), sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))


def filtrar_parametros(lista, termo):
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
    return {
        "n": n, "primeira": g["data"].iloc[0], "ultima": g["data"].iloc[-1],
        "min": (vals[imin], g["data"].iloc[imin]), "max": (vals[imax], g["data"].iloc[imax]),
        "media": media, "mediana": float(serie.median()), "desvio": desvio,
        "cv": desvio / abs(media) * 100 if desvio is not None and media else None,
        "intervalo_medio": float(dif.mean()) if len(dif) else None,
        "maior_intervalo": int(dif.max()) if len(dif) else None,
        "pct_dentro": 100 * sum(dentro) / n if dentro else None,
        "var_total": vals[-1] - vals[0],
        "var_pct": (vals[-1] - vals[0]) / abs(vals[0]) * 100 if vals[0] else None,
    }


def nomes_pressao_presentes(df_ex):
    return [n for n in _PARAMS_ACOMPANHAMENTO if n.startswith("Pressão") and (df_ex["parametro"] == n).any()]


def tabela_medidas_diarias(df_ex, nomes):
    colunas = ["Data", "Parâmetro", "Aferições", "Média", "Mediana", "Mín–Máx", "Valores do dia"]
    if df_ex is None or df_ex.empty:
        return pd.DataFrame(columns=colunas)
    d = df_ex[df_ex["parametro"].isin(nomes)]
    ordem = {n: i for i, n in enumerate(nomes)}
    linhas = []
    for (dia, nome), g in d.groupby(["data", "parametro"], sort=False):
        v = [float(x) for x in g["valor"]]
        s = pd.Series(v)
        linhas.append({
            "_dia": dia, "_ord": ordem.get(nome, 99), "Data": dia.strftime(FORMATO_DATA_BR),
            "Parâmetro": nome, "Aferições": len(v), "Média": round(float(s.mean()), 1),
            "Mediana": round(float(s.median()), 1),
            "Mín–Máx": f"{min(v):g}–{max(v):g}" if len(v) > 1 else f"{v[0]:g}",
            "Valores do dia": ", ".join(f"{x:g}" for x in v),
        })
    if not linhas:
        return pd.DataFrame(columns=colunas)
    out = pd.DataFrame(linhas).sort_values(["_dia", "_ord"], ascending=[False, True], kind="stable")
    return out.drop(columns=["_dia", "_ord"]).reset_index(drop=True)


def _valores_por_dia(df_ex, parametro):
    g = df_ex[df_ex["parametro"] == parametro]
    return g.groupby("data")["valor"].median().sort_index()


def perfil_parametros(df_ex, tend):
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
        saida.append({
            "medicamento": _s(t["medicamento"]), "dose": _s(t["dose"]), "via": _s(t["via"]),
            "esquema": _s(t["esquema"]), "condicional": _s(t["condicional"]), "aberto": bool(t["aberto"]),
            "_ini": ini, "_fim": fim,
            "em_uso_na_ultima_coleta": bool(ini <= dia_ref and (fim is None or dia_ref <= fim)),
        })
    return saida


def cruzar_medicamentos_parametros(df_ex, meds, parametros):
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
            linhas.append({
                "Medicamento": f"{m['medicamento']} {m['dose']}".strip(),
                "Início": m["_ini"].strftime(FORMATO_DATA_BR), "Parâmetro": p,
                "Antes (data)": antes.index[-1].strftime(FORMATO_DATA_BR), "Antes": va,
                "Depois (data)": depois.index[-1].strftime(FORMATO_DATA_BR), "Depois": vd,
                "Δ": vd - va, "Δ %": (vd - va) / abs(va) * 100 if va else None, "Em relação à faixa": rel,
            })
    return pd.DataFrame(linhas, columns=colunas)


def _marca_do_resumo(resumo):
    m = re.match(r"\s*Ração:\s*(.+?)\s*\(", str(resumo))
    return m.group(1) if m else ""


def montar_df_dietas(df_dietas):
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
