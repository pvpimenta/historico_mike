import datetime
import json
import pandas as pd

from core.ai_client import _cache_ia, _carregar_json, _chamar_gemini, _chamar_groq, _chave_cache, chamar_ia_economica, executar_ia_com_fallback
from core.config import FORMATO_DATA_BR, _chave, _hoje_br, _s, formatar_data_br, formatar_data_hora_br, parse_data
from core.exams import _como_dict, extrair_valor_param, medicamentos_para_cruzamento, montar_tratamentos, perfil_parametros

CATEGORIAS_COMPORTAMENTO = [
    "Sonolência excessiva / prostração",
    "Respiração apressada / ofegante",
    "Esforço respiratório / boca aberta",
    "Tosse / espirro / engasgo",
    "Vômito / regurgitação",
    "Diarreia / fezes amolecidas",
    "Falta de apetite / recusa alimentar",
    "Muita sede (polidipsia)",
    "Urinando muito / pouco / dor ao urinar",
    "Coceira / vermelhidão / lesão de pele",
    "Mancando / dor / dificuldade de locomoção",
    "Agitação / vocalização / ansiedade",
    "Gengiva pálida / arroxeada",
    "Convulsão / tremor / desorientação",
    "Check-in diário normal",
    "Outro",
]

SINAIS_VERMELHOS = {
    "Esforço respiratório / boca aberta",
    "Gengiva pálida / arroxeada",
    "Convulsão / tremor / desorientação",
}


def detectar_sinais_alerta_local(categorias, gravidade="Leve", freq_respiratoria=None, energia=""):
    alertas = []
    cats = set(categorias or [])
    criticos = cats & SINAIS_VERMELHOS
    if criticos:
        alertas.append(f"Sinal de urgência registrado: {', '.join(sorted(criticos))}.")
    if gravidade == "Alerta / Urgente":
        alertas.append("Evento marcado como gravidade Alerta / Urgente.")
    if freq_respiratoria is not None:
        try:
            frr = float(freq_respiratoria)
            if frr >= 40:
                alertas.append(f"Frequência respiratória em repouso muito elevada ({frr:g} mpm — acima de 40 mpm exige avaliação rápida).")
            elif frr > 35:
                alertas.append(f"Frequência respiratória em repouso acima do ideal ({frr:g} mpm — monitorar e avisar o veterinário).")
        except (TypeError, ValueError):
            pass
    if "prostrac" in _chave(energia) or "prostrado" in _chave(energia):
        alertas.append("Prostração intensa relatada no check-in.")
    return alertas


def resumir_comportamento_local(df_eventos, dias=60):
    vazio = {
        "janela_dias": dias, "total_eventos": 0, "contagem_categorias": {},
        "frr_stats": None, "eventos_urgentes": [], "ultimos_relatos": [],
    }
    if df_eventos is None or df_eventos.empty:
        return vazio
    limite = _hoje_br() - datetime.timedelta(days=dias)
    contagem, urgentes, relatos, frrs, total = {}, [], [], [], 0
    for _, ev in df_eventos.iterrows():
        d = parse_data(ev.get("data_hora"))
        if d and d < limite:
            continue
        total += 1
        cats = ev.get("categorias") or []
        if isinstance(cats, str):
            cats = [cats]
        for c in cats:
            if c != "Check-in diário normal":
                contagem[c] = contagem.get(c, 0) + 1
        frr = ev.get("freq_respiratoria")
        if frr is not None and not pd.isna(frr):
            try:
                frrs.append((formatar_data_hora_br(ev.get("data_hora")), float(frr)))
            except (TypeError, ValueError):
                pass
        grav = _s(ev.get("gravidade"))
        item = {
            "data_hora": formatar_data_hora_br(ev.get("data_hora")),
            "categorias": cats, "gravidade": grav,
            "frr": float(frr) if (frr is not None and not pd.isna(frr)) else None,
            "apetite": _s(ev.get("apetite")), "agua": _s(ev.get("agua")), "energia": _s(ev.get("energia")),
            "fezes_escore": int(ev["fezes_escore"]) if (ev.get("fezes_escore") is not None and not pd.isna(ev.get("fezes_escore"))) else None,
            "descricao": _s(ev.get("descricao"))[:260],
        }
        if grav == "Alerta / Urgente" or (set(cats) & SINAIS_VERMELHOS):
            urgentes.append(item)
        if len(relatos) < 12:
            relatos.append(item)

    frr_stats = None
    if frrs:
        vals = [v for _, v in frrs]
        frr_stats = {"n": len(vals), "ultimo": vals[0], "ultimo_em": frrs[0][0], "media": round(sum(vals) / len(vals), 1), "maximo": max(vals)}
    return {
        "janela_dias": dias, "total_eventos": total,
        "contagem_categorias": dict(sorted(contagem.items(), key=lambda kv: -kv[1])),
        "frr_stats": frr_stats, "eventos_urgentes": urgentes[:6], "ultimos_relatos": relatos,
    }


def _extrair_dieta_atual_e_historico(df_hist_pac):
    if df_hist_pac is None or df_hist_pac.empty:
        return []
    df_nut = df_hist_pac[df_hist_pac["tipo_documento"].astype(str).str.contains("Nutri", case=False, na=False)].copy()
    if df_nut.empty:
        return []
    df_nut["_d"] = df_nut["data"].map(parse_data)
    df_nut = df_nut.sort_values("_d", ascending=False, na_position="last")
    dietas = []
    for _, r in df_nut.head(4).iterrows():
        params = {}
        for k, v in _como_dict(r.get("parametros")).items():
            num, unid, _, _ = extrair_valor_param(v, k)
            if num is not None:
                params[k] = f"{num:g}{' ' + unid if unid else ''}"
        dietas.append({"data": formatar_data_br(r.get("data")), "resumo": _s(r.get("resumo"))[:260], "composicao": params})
    return dietas


def _heuristicas_locais(perfis, dietas, resumo_comp):
    achados = []
    por_nome = {p["parametro"]: p for p in perfis}
    renais_alt = [n for n in ("Creatinina", "Ureia", "SDMA", "Fósforo") if n in por_nome and por_nome[n]["situacao"] == "acima"]
    if renais_alt:
        achados.append(f"Marcadores renais elevados: {', '.join(renais_alt)}.")
        if dietas and (dietas[0].get("composicao") or {}).get("Fósforo"):
            achados.append(f"Dieta atual informa Fósforo = {dietas[0]['composicao']['Fósforo']} (revisar adequação renal com o vet).")
    pas = por_nome.get("Pressão Arterial Sistólica")
    if pas and pas["ultimo_valor"] >= 150:
        achados.append(f"Última Pressão Arterial Sistólica em {pas['ultimo_valor']:g} mmHg (avaliar alvo pressórico e sódio da dieta).")
    frr = resumo_comp.get("frr_stats")
    if frr and frr["maximo"] > 35:
        achados.append(f"Pico de FRR em repouso de {frr['maximo']:g} mpm nos últimos {resumo_comp['janela_dias']} dias.")
    for cat, qtd in (resumo_comp.get("contagem_categorias") or {}).items():
        if qtd >= 2:
            achados.append(f"Sintoma recorrente nos últimos {resumo_comp['janela_dias']} dias: {cat} ({qtd}x).")
    return achados


def construir_dossie_clinico_completo(
    paciente, especie, raca, idade_texto, df_hist_pac, df_ex, tend,
    df_eventos=None, df_exames_sol=None, janela_eventos_dias=60,
):
    perfis = perfil_parametros(df_ex, tend) if (df_ex is not None and not df_ex.empty) else []
    alterados = [p for p in perfis if p["alterado"]]
    normais_resumo = [
        {"parametro": p["parametro"], "valor": p["ultimo_valor"], "unidade": p["unidade"], "data": p["data_ultimo"].strftime(FORMATO_DATA_BR)}
        for p in perfis if not p["alterado"]
    ][:15]
    peso_info = next((p for p in perfis if p["parametro"] == "Peso"), None)
    trat = montar_tratamentos(df_hist_pac)
    dia_ref = df_ex["data"].max() if (df_ex is not None and not df_ex.empty) else pd.Timestamp(_hoje_br())
    meds = medicamentos_para_cruzamento(trat, dia_ref)
    meds_limpos = [
        {
            "medicamento": m["medicamento"], "dose": m["dose"], "via": m["via"],
            "esquema": m["esquema"], "inicio": m["_ini"].strftime(FORMATO_DATA_BR),
            "em_uso": m["em_uso_na_ultima_coleta"], "condicional": m["condicional"],
        }
        for m in meds
    ]
    dietas = _extrair_dieta_atual_e_historico(df_hist_pac)
    resumo_comp = resumir_comportamento_local(df_eventos, dias=janela_eventos_dias)
    consultas = []
    if df_hist_pac is not None and not df_hist_pac.empty:
        for _, r in df_hist_pac[df_hist_pac["tipo_documento"].astype(str).str.contains("Consulta", case=False, na=False)].head(4).iterrows():
            consultas.append({"data": formatar_data_br(r.get("data")), "medico": _s(r.get("medico")), "resumo": _s(r.get("resumo"))[:300]})
    exames_ja_planejados = []
    if df_exames_sol is not None and not df_exames_sol.empty:
        abertos = df_exames_sol[~df_exames_sol["status"].isin(["Realizado", "Descartado"])]
        exames_ja_planejados = abertos["nome_exame"].dropna().astype(str).tolist()[:20]

    return {
        "paciente": {
            "nome": paciente,
            "especie": "gato (felino)" if especie == "gato" else "cão (canino)",
            "especie_cod": especie,
            "raca": raca or "Não informada",
            "idade": idade_texto or "Não informada",
            "peso_ultimo": f"{peso_info['ultimo_valor']:g} {peso_info['unidade']} ({peso_info['data_ultimo'].strftime(FORMATO_DATA_BR)})" if peso_info else "Não registrado",
        },
        "exames_alterados_ou_piorando": [
            {
                "parametro": p["parametro"], "grupo": p["grupo"], "ultimo_valor": p["ultimo_valor"],
                "unidade": p["unidade"], "ref_min": p["ref_min"], "ref_max": p["ref_max"],
                "situacao": p["situacao"], "evolucao": p["evolucao"], "variacao_pct": p["variacao_pct"],
                "historico": p["historico"],
            }
            for p in alterados
        ],
        "outros_exames_recentes_na_faixa": normais_resumo,
        "medicamentos": meds_limpos,
        "dietas": dietas,
        "comportamento_e_eventos": resumo_comp,
        "ultimas_consultas": consultas,
        "exames_ja_na_lista_solicitar": exames_ja_planejados,
        "alertas_locais_detectados": _heuristicas_locais(perfis, dietas, resumo_comp),
    }


def pre_triar_dossie_com_llm_free(dossie):
    chave = _chave_cache("pretriagem", json.dumps(dossie, ensure_ascii=False, sort_keys=True))
    if chave in _cache_ia():
        return _cache_ia()[chave]
    prompt = f"""Você é um pré-triador veterinário. Receba o dossiê consolidado abaixo e devolva APENAS JSON:
{{
  "sintese_curta": "resumo clínico objetivo em 3-4 frases em português ligando exames, sintomas, dieta e remédios",
  "sinais_chave": ["lista curta de achados principais"],
  "queries_pubmed_en": ["3 a 5 consultas curtas em inglês para Europe PMC/PubMed focadas na espécie e achados combinados"]
}}
Dossiê:\n{json.dumps(dossie, ensure_ascii=False)[:12000]}"""
    try:
        txt, prov = chamar_ia_economica(prompt, json_mode=True)
        res = _carregar_json(txt)
        _cache_ia()[chave] = (res, prov)
        return res, prov
    except Exception:
        esp = "feline" if dossie["paciente"]["especie_cod"] == "gato" else "canine"
        queries = [f"{esp} {ex['parametro']} {ex['situacao']}" for ex in dossie["exames_alterados_ou_piorando"][:3]]
        queries += [f"{esp} clinical signs {cat}" for cat in list(dossie["comportamento_e_eventos"]["contagem_categorias"].keys())[:2]]
        return {
            "sintese_curta": "Pré-triagem executada localmente com base nos parâmetros alterados e eventos recentes.",
            "sinais_chave": dossie.get("alertas_locais_detectados", []),
            "queries_pubmed_en": queries[:4],
        }, "Motor local (sem IA)"


def gerar_investigacao_integrada(dossie, triagem, artigos, foco_tutor=""):
    chave = _chave_cache("investigacao_4p", json.dumps(dossie, ensure_ascii=False, sort_keys=True) + f"|{foco_tutor}|{len(artigos)}")
    if chave in _cache_ia():
        return _cache_ia()[chave]
    bloco_artigos = "\n".join(
        f"[{i + 1}] {a['titulo']} ({a['revista']}, {a['ano']}) {a['id']}\nResumo: {a['resumo'][:500]}"
        for i, a in enumerate(artigos)
    )
    prompt = f"""Você é um assistente de apoio ao raciocínio clínico veterinário baseado em evidências.
IMPORTANTE: Você apoia o tutor a organizar hipóteses e perguntas para o médico-veterinário — você NÃO fecha diagnóstico definitivo nem prescreve tratamentos.

Foco do tutor: {foco_tutor or "Avaliação geral integrada"}
Pré-triagem: {json.dumps(triagem, ensure_ascii=False)}
Dossiê Clínico Completo (4 Pilares — Exames + Comportamento/Eventos + Dieta + Medicamentos):
{json.dumps(dossie, ensure_ascii=False)[:14000]}
Literatura científica recuperada:\n{bloco_artigos or "(nenhum artigo recuperado)"}

Devolva APENAS JSON válido:
{{
  "sintese_clinica_integrada": "visão geral em português conectando exames, comportamento, dieta e medicamentos",
  "hipoteses_possiveis": [
    {{
      "hipotese": "nome da condição / diagnóstico diferencial",
      "probabilidade_relativa": "Mais compatível | Possível | Menos provável / A descartar",
      "evidencias_a_favor": ["..."],
      "o_que_nao_explica": "...",
      "relacao_dieta_medicamentos": "...",
      "o_que_diferenciar": "...",
      "fontes": [1]
    }}
  ],
  "impacto_dieta_e_medicamentos": [
    {{"item": "...", "tipo": "Dieta | Medicamento", "observacao": "..."}}
  ],
  "exames_sugeridos": [
    {{"nome_exame": "...", "prioridade": "Alta | Média | Rotina", "justificativa": "...", "preparo": ""}}
  ],
  "sinais_de_alerta_para_urgencia": ["..."],
  "perguntas_para_o_veterinario": ["..."],
  "limites_da_analise": "..."
}}"""
    res, prov = executar_ia_com_fallback(
        lambda: _carregar_json(_chamar_gemini(prompt, json_mode=True)),
        lambda: _carregar_json(_chamar_groq(prompt, json_mode=True)),
        "investigação clínica integrada",
    )
    if res:
        _cache_ia()[chave] = (res, prov)
    return res, prov
