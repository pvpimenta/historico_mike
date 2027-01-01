import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import streamlit as st

from core.ai_client import _cache_ia, _carregar_json, _chamar_gemini, _chamar_groq, _chave_cache, executar_ia_com_fallback
from core.config import _chave_param, _s
from core.exams import normalizar_nome_parametro, ref_valida

_TERMOS_EN_PARAMETRO = {
    "Hemácias": "erythrocytes OR red blood cell",
    "Hemoglobina": "hemoglobin",
    "Hematócrito": "hematocrit OR PCV",
    "Leucócitos": "leukocytes OR WBC",
    "Plaquetas": "platelets OR thrombocytopenia OR thrombocytosis",
    "Ureia": "urea OR BUN OR azotemia",
    "Creatinina": "creatinine OR renal OR azotemia",
    "SDMA": "SDMA OR chronic kidney disease",
    "ALT (TGP)": "ALT OR alanine aminotransferase OR hepatopathy",
    "Fosfatase Alcalina": "alkaline phosphatase OR ALP",
    "Glicose": "glucose OR hyperglycemia OR hypoglycemia",
    "Proteínas Totais": "total protein OR hyperproteinemia OR hypoproteinemia",
    "Albumina": "albumin OR hypoalbuminemia",
    "Fósforo": "phosphorus OR hyperphosphatemia",
    "Cálcio": "calcium OR hypercalcemia OR hypocalcemia",
    "Colesterol": "cholesterol OR hypercholesterolemia",
    "Sódio": "sodium OR hyponatremia OR hypernatremia",
    "Potássio": "potassium OR hypokalemia OR hyperkalemia",
    "Bilirrubina Total": "bilirubin OR icterus",
    "Pressão Arterial Sistólica": "systolic blood pressure OR hypertension",
    "Densidade Urinária": "urine specific gravity OR USG",
    "Relação Proteína/Creatinina Urinária": "urine protein creatinine ratio OR proteinuria",
    "Frequência Respiratória": "resting respiratory rate OR tachypnea OR dyspnea",
}

_TERMOS_EN_DIRECAO = {
    "acima": "elevated OR increased OR high",
    "abaixo": "decreased OR low OR deficiency",
    "normal": "reference OR monitoring",
    "sem_ref": "clinical significance",
}


def termos_busca_veterinaria(parametro, situacao, especie):
    nome_pad = normalizar_nome_parametro(parametro)
    termo_p = _TERMOS_EN_PARAMETRO.get(nome_pad) or re.sub(r"\([^)]*\)", "", nome_pad).strip()
    esp_en = "feline OR cat" if especie == "gato" else "canine OR dog"
    dir_en = _TERMOS_EN_DIRECAO.get(situacao, "clinical")
    return f"({esp_en}) AND ({termo_p}) AND ({dir_en}) AND veterinary"


def _http_get_json(url, timeout=12):
    req = Request(url, headers={"User-Agent": "RelatorioVet/3.0 (veterinary-owner-tracker)"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _buscar_artigos_pubmed(consulta, limite=6):
    try:
        q = urlencode({"db": "pubmed", "term": consulta, "retmax": limite, "retmode": "json", "sort": "relevance"})
        ids = _http_get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{q}").get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        q2 = urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "json"})
        resumo = _http_get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{q2}").get("result", {})
        saida = []
        for pmid in ids:
            item = resumo.get(pmid) or {}
            titulo = _s(item.get("title"))
            if not titulo:
                continue
            autores = [a.get("name", "") for a in (item.get("authors") or [])[:2]]
            saida.append({
                "id": f"PMID:{pmid}", "titulo": titulo,
                "revista": _s(item.get("fulljournalname") or item.get("source")),
                "ano": _s(item.get("pubdate"))[:4], "autores": ", ".join(a for a in autores if a),
                "resumo": "", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })
        return saida
    except Exception:
        return []


@st.cache_data(ttl=1800, show_spinner=False)
def buscar_artigos_europepmc(consulta, limite=6):
    try:
        q = urlencode({"query": consulta, "format": "json", "resultType": "core", "pageSize": limite, "sort": "RELEVANCE"})
        data = _http_get_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{q}")
        artigos = []
        for r in data.get("resultList", {}).get("result", []) or []:
            titulo = _s(r.get("title"))
            if not titulo:
                continue
            pmid, pmcid, doi = _s(r.get("pmid")), _s(r.get("pmcid")), _s(r.get("doi"))
            url = (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid
                else (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else (f"https://doi.org/{doi}" if doi else ""))
            )
            artigos.append({
                "id": f"PMID:{pmid}" if pmid else (pmcid or doi or f"EPMC:{r.get('id', '')}"),
                "titulo": titulo, "revista": _s(r.get("journalTitle")), "ano": _s(r.get("pubYear")),
                "autores": _s(r.get("authorString"))[:90],
                "resumo": re.sub(r"<[^>]+>", " ", _s(r.get("abstractText")))[:1100], "url": url,
            })
        if artigos:
            return artigos
    except Exception:
        pass
    return _buscar_artigos_pubmed(consulta, limite=limite)


def buscar_literatura_cruzada(especie, perfis_sel, meds=None, limite_total=8):
    esp_en = "feline OR cat" if especie == "gato" else "canine OR dog"
    consultas = []
    nomes = [p["parametro"] for p in perfis_sel[:4]]
    if len(nomes) >= 2:
        termos = [f"({_TERMOS_EN_PARAMETRO.get(normalizar_nome_parametro(n), n)})" for n in nomes[:3]]
        consultas.append(f"({esp_en}) AND " + " AND ".join(termos[:2]) + " AND veterinary")
    for p in perfis_sel[:3]:
        consultas.append(termos_busca_veterinaria(p["parametro"], p["situacao"], especie))
    for m in (meds or [])[:2]:
        if _s(m.get("medicamento")):
            consultas.append(f"({esp_en}) AND \"{m['medicamento']}\" AND (adverse OR laboratory OR side effects)")
    vistos, artigos = set(), []
    for c in consultas:
        for a in buscar_artigos_europepmc(c, limite=4):
            chave = _chave_param(a["titulo"])
            if chave not in vistos:
                vistos.add(chave)
                artigos.append(a)
            if len(artigos) >= limite_total:
                return artigos
    return artigos


def buscar_literatura_integrada(especie, queries_custom, limite_total=10):
    esp_en = "feline OR cat" if especie == "gato" else "canine OR dog"
    vistos, artigos = set(), []
    for q in queries_custom:
        q_limpa = str(q or "").strip()
        if not q_limpa:
            continue
        if not any(w in q_limpa.lower() for w in ("canine", "dog", "feline", "cat")):
            q_limpa = f"({esp_en}) AND ({q_limpa})"
        for a in buscar_artigos_europepmc(q_limpa, limite=4):
            chave = _chave_param(a["titulo"])
            if chave not in vistos:
                vistos.add(chave)
                artigos.append(a)
            if len(artigos) >= limite_total:
                return artigos
    return artigos


def gerar_sintese_causas_literatura(parametro, especie, ultimo, rmin, rmax, situacao, artigos):
    chave = _chave_cache("causas1", f"{parametro}|{especie}|{ultimo}|{situacao}|{len(artigos)}")
    if chave in _cache_ia():
        return _cache_ia()[chave]
    esp_pt = "gato (felino)" if especie == "gato" else "cão (canino)"
    faixa = f"{rmin:g} a {rmax:g}" if ref_valida(rmin, rmax) else "não informada"
    bloco_artigos = "\n".join(
        f"[{i + 1}] {a['titulo']} ({a['revista']}, {a['ano']}) {a['id']}\nResumo: {a['resumo'][:550]}"
        for i, a in enumerate(artigos)
    )
    prompt = f"""Você é um assistente de apoio veterinário baseado em evidências (não substitui o médico-veterinário).
Paciente: {esp_pt}. Parâmetro: {parametro}. Último valor: {ultimo}. Referência: {faixa}. Situação: {situacao}.
Artigos:\n{bloco_artigos or "(nenhum artigo recuperado)"}
Devolva APENAS JSON:
{{
  "resumo_geral": "explicação clara em português",
  "causas_possiveis": [{{"causa": "", "como_explica": "", "o_que_observar": "", "exames_complementares": "", "fontes": [1]}}],
  "perguntas_para_veterinario": ["..."],
  "limites": "nota curta lembrando que não substitui consulta veterinária"
}}"""
    res, prov = executar_ia_com_fallback(
        lambda: _carregar_json(_chamar_gemini(prompt, json_mode=True)),
        lambda: _carregar_json(_chamar_groq(prompt, json_mode=True)),
        "síntese de causas",
    )
    if res:
        _cache_ia()[chave] = (res, prov)
    return res, prov


def gerar_sintese_cruzada_literatura(especie, perfis_sel, meds, df_cruz, artigos):
    chave = _chave_cache("cruzada", f"{especie}|{[(p['parametro'], p['ultimo_valor']) for p in perfis_sel]}|{len(meds)}|{len(artigos)}")
    if chave in _cache_ia():
        return _cache_ia()[chave]
    esp_pt = "gato (felino)" if especie == "gato" else "cão (canino)"
    bloco_params = json.dumps(
        [{"parametro": p["parametro"], "ultimo_valor": p["ultimo_valor"], "unidade": p["unidade"],
          "ref_min": p["ref_min"], "ref_max": p["ref_max"], "situacao": p["situacao"],
          "evolucao": p["evolucao"], "historico": p["historico"]} for p in perfis_sel],
        ensure_ascii=False,
    )
    bloco_meds = json.dumps(
        [{"medicamento": m["medicamento"], "dose": m["dose"], "esquema": m["esquema"], "em_uso": m["em_uso_na_ultima_coleta"]} for m in meds],
        ensure_ascii=False,
    )
    bloco_cruz = df_cruz.to_dict(orient="records") if df_cruz is not None and not df_cruz.empty else []
    bloco_artigos = "\n".join(
        f"[{i + 1}] {a['titulo']} ({a['revista']}, {a['ano']}) {a['id']}\nResumo: {a['resumo'][:500]}"
        for i, a in enumerate(artigos)
    )
    prompt = f"""Você é um assistente de apoio clínico veterinário. Analise os parâmetros alterados e medicamentos usados.
Espécie: {esp_pt}
Parâmetros: {bloco_params}
Medicamentos: {bloco_meds}
Antes vs Depois: {json.dumps(bloco_cruz, ensure_ascii=False)}
Artigos:\n{bloco_artigos or "(nenhum artigo recuperado)"}
Devolva APENAS JSON:
{{
  "visao_conjunta": "...",
  "hipoteses_comuns": [{{"hipotese": "", "parametros_relacionados": [], "explicacao": "", "o_que_diferenciar": "", "fontes": [1]}}],
  "possivel_relacao_medicamentos": [{{"medicamento": "", "parametro": "", "relacao": "", "fontes": [1]}}],
  "exames_sugeridos": [{{"nome_exame": "", "prioridade": "Alta|Média|Rotina", "justificativa": "", "preparo": ""}}],
  "perguntas_para_veterinario": ["..."],
  "limites": "isto não substitui consulta veterinária"
}}"""
    res, prov = executar_ia_com_fallback(
        lambda: _carregar_json(_chamar_gemini(prompt, json_mode=True)),
        lambda: _carregar_json(_chamar_groq(prompt, json_mode=True)),
        "síntese cruzada",
    )
    if res:
        _cache_ia()[chave] = (res, prov)
    return res, prov
