import datetime
import json
import re
from urllib.parse import quote
import pandas as pd
import streamlit as st
from supabase import Client, create_client

from core.config import (
    SQL_COLUNA_ITENS,
    SQL_COLUNA_PARAMETROS_PERSONALIZADOS,
    TAMANHO_PAGINA,
    _chave,
    _chave_param,
    _hoje_br,
    _s,
    formatar_data_br,
    parse_data,
)
from core.exams import (
    _assinatura_valores,
    _como_dict,
    configurar_catalogo_parametros,
    detectar_especie,
    normalizar_itens,
)


@st.cache_resource
def get_supabase() -> Client:
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


def _mensagem_coluna_inexistente(erro, coluna):
    txt = str(erro).lower()
    return coluna.lower() in txt and any(
        t in txt for t in ("column", "schema cache", "does not exist", "could not find", "pgrst204")
    )


def _tabela_inexistente(erro, tabela):
    txt = str(erro).lower()
    return tabela.lower() in txt and any(
        t in txt for t in ("does not exist", "could not find the table", "relation", "pgrst205", "42p01")
    )


@st.cache_data(ttl=120, show_spinner=False)
def carregar_historico():
    sb = get_supabase()
    linhas, inicio = [], 0
    while True:
        res = sb.table("historico").select("*").range(inicio, inicio + TAMANHO_PAGINA - 1).execute()
        lote = res.data or []
        linhas.extend(lote)
        if len(lote) < TAMANHO_PAGINA:
            break
        inicio += TAMANHO_PAGINA
    return pd.DataFrame(linhas)


def _registro_identico_no_banco(paciente, data_str, tipo, medico, parametros, resumo, itens):
    try:
        res = (
            get_supabase()
            .table("historico")
            .select("*")
            .eq("paciente", paciente)
            .eq("data", data_str)
            .eq("tipo_documento", tipo)
            .execute()
        )
    except Exception:
        return None
    novo_p, novo_i = _assinatura_valores(parametros), normalizar_itens(itens)
    novo_m, novo_r = _chave(medico), _chave(resumo)
    for r in res.data or []:
        if (
            _chave(_s(r.get("medico"))) == novo_m
            and _chave(_s(r.get("resumo"))) == novo_r
            and _assinatura_valores(r.get("parametros")) == novo_p
            and normalizar_itens(r.get("itens")) == novo_i
        ):
            return r.get("id")
    return None


def salvar_registro(paciente, data_str, tipo, medico, resumo, parametros, itens=None):
    data_obj = parse_data(data_str)
    data_iso = data_obj.isoformat() if data_obj else str(data_str)
    itens_norm = normalizar_itens(itens)
    if _registro_identico_no_banco(paciente, data_iso, tipo, medico, parametros, resumo, itens_norm):
        return False
    dados = {
        "paciente": paciente, "data": data_iso, "tipo_documento": tipo,
        "medico": medico, "resumo": resumo, "parametros": parametros,
    }
    if itens_norm:
        dados["itens"] = itens_norm
    try:
        get_supabase().table("historico").insert(dados).execute()
    except Exception as e:
        if "itens" in dados and _mensagem_coluna_inexistente(e, "itens"):
            st.warning(f"Falta a coluna `itens` no Supabase. Rode no SQL Editor: `{SQL_COLUNA_ITENS}`")
            dados.pop("itens")
            get_supabase().table("historico").insert(dados).execute()
        else:
            raise
    carregar_historico.clear()
    return True


def excluir_registro(registro_id):
    get_supabase().table("historico").delete().eq("id", registro_id).execute()
    carregar_historico.clear()


def atualizar_registro(registro_id, data_str, tipo, medico, resumo, parametros, itens=None):
    data_obj = parse_data(data_str)
    dados = {
        "data": data_obj.isoformat() if data_obj else str(data_str),
        "tipo_documento": tipo, "medico": medico, "resumo": resumo, "parametros": parametros,
    }
    if itens is not None:
        dados["itens"] = normalizar_itens(itens)
    try:
        get_supabase().table("historico").update(dados).eq("id", registro_id).execute()
    except Exception as e:
        if "itens" in dados and _mensagem_coluna_inexistente(e, "itens"):
            dados.pop("itens")
            get_supabase().table("historico").update(dados).eq("id", registro_id).execute()
        else:
            raise
    carregar_historico.clear()


def _normalizar_catalogo_parametros(bruto):
    if isinstance(bruto, str):
        try:
            bruto = json.loads(bruto)
        except Exception:
            return []
    if not isinstance(bruto, list):
        return []
    vistos, saida = set(), []
    for item in bruto:
        if not isinstance(item, dict):
            continue
        nome = str(item.get("nome_padrao") or "").strip()
        if not nome:
            continue
        chave = _chave_param(nome)
        if chave in vistos:
            continue
        vistos.add(chave)
        aliases, vistos_alias = [], set()
        for a in item.get("aliases") or []:
            txt = str(a).strip()
            ch = _chave_param(txt)
            if txt and ch and ch != chave and ch not in vistos_alias:
                vistos_alias.add(ch)
                aliases.append(txt)
        saida.append({
            "nome_padrao": nome,
            "unidade_padrao": str(item.get("unidade_padrao") or "").strip(),
            "grupo": str(item.get("grupo") or "Outros").strip() or "Outros",
            "aliases": aliases,
        })
    return sorted(saida, key=lambda x: _chave_param(x["nome_padrao"]))


@st.cache_data(ttl=300, show_spinner=False)
def carregar_perfil(paciente):
    try:
        res = get_supabase().table("perfil").select("*").eq("paciente", paciente).execute()
        if res.data:
            row = res.data[0]
            return (
                row.get("foto_base64"),
                parse_data(row.get("data_nascimento")),
                row.get("raca") or "",
                _normalizar_catalogo_parametros(row.get("parametros_personalizados")),
            )
    except Exception:
        pass
    return None, None, "", []


def salvar_perfil(paciente, foto_b64=None, data_nascimento=None, raca=None, parametros_personalizados=None):
    sb = get_supabase()
    res = sb.table("perfil").select("*").eq("paciente", paciente).execute()
    dados = {}
    if foto_b64 is not None:
        dados["foto_base64"] = foto_b64
    if data_nascimento is not None:
        dados["data_nascimento"] = data_nascimento.isoformat() if isinstance(data_nascimento, datetime.date) else data_nascimento
    if raca is not None:
        dados["raca"] = raca
    if parametros_personalizados is not None:
        dados["parametros_personalizados"] = _normalizar_catalogo_parametros(parametros_personalizados)

    def _gravar(payload):
        if res.data:
            sb.table("perfil").update(payload).eq("paciente", paciente).execute()
        else:
            sb.table("perfil").insert({"paciente": paciente, **payload}).execute()

    try:
        _gravar(dados)
    except Exception as e:
        if "parametros_personalizados" in dados and _mensagem_coluna_inexistente(e, "parametros_personalizados"):
            st.warning(f"Falta a coluna `parametros_personalizados`. Rode: `{SQL_COLUNA_PARAMETROS_PERSONALIZADOS}`")
            dados.pop("parametros_personalizados")
            if dados:
                _gravar(dados)
        else:
            raise
    carregar_perfil.clear()


def carregar_catalogo_parametros(paciente):
    _, _, _, catalogo = carregar_perfil(paciente)
    return catalogo


def salvar_catalogo_parametros(paciente, catalogo):
    limpo = _normalizar_catalogo_parametros(catalogo)
    salvar_perfil(paciente, parametros_personalizados=limpo)
    configurar_catalogo_parametros(limpo)
    return limpo


def registrar_parametro_personalizado(paciente, nome_padrao, unidade_padrao="", grupo="Outros", aliases=None):
    nome_limpo = str(nome_padrao or "").strip()
    if not nome_limpo:
        return carregar_catalogo_parametros(paciente)
    catalogo = list(carregar_catalogo_parametros(paciente))
    chave_alvo = _chave_param(nome_limpo)
    aliases_novos = [str(a).strip() for a in (aliases or []) if str(a).strip()]
    atualizado = False
    for item in catalogo:
        if _chave_param(item["nome_padrao"]) == chave_alvo:
            item["nome_padrao"] = nome_limpo
            if str(unidade_padrao or "").strip():
                item["unidade_padrao"] = str(unidade_padrao).strip()
            if str(grupo or "").strip():
                item["grupo"] = str(grupo).strip()
            item["aliases"] = list(item.get("aliases") or []) + aliases_novos
            atualizado = True
            break
    if not atualizado:
        catalogo.append({
            "nome_padrao": nome_limpo,
            "unidade_padrao": str(unidade_padrao or "").strip(),
            "grupo": str(grupo or "Outros").strip() or "Outros",
            "aliases": aliases_novos,
        })
    return salvar_catalogo_parametros(paciente, catalogo)


def remover_parametro_personalizado(paciente, nome_padrao):
    chave_alvo = _chave_param(nome_padrao)
    catalogo = [i for i in carregar_catalogo_parametros(paciente) if _chave_param(i["nome_padrao"]) != chave_alvo]
    return salvar_catalogo_parametros(paciente, catalogo)


def especie_do_paciente(paciente, df_hist_pac=None):
    _, _, raca, _ = carregar_perfil(paciente)
    textos = [raca or ""]
    if df_hist_pac is not None and not df_hist_pac.empty and "resumo" in df_hist_pac.columns:
        textos.extend(df_hist_pac["resumo"].dropna().astype(str).head(15).tolist())
    return detectar_especie(" ".join(textos))


@st.cache_data(ttl=60, show_spinner=False)
def carregar_eventos_comportamento(paciente):
    try:
        res = (
            get_supabase()
            .table("eventos_comportamento")
            .select("*")
            .eq("paciente", paciente)
            .order("data_hora", desc=True)
            .limit(500)
            .execute()
        )
        return pd.DataFrame(res.data or []), True
    except Exception as e:
        if _tabela_inexistente(e, "eventos_comportamento"):
            return pd.DataFrame(), False
        raise


def salvar_evento_comportamento(
    paciente, data_hora_iso, categorias, gravidade, descricao,
    freq_respiratoria=None, apetite="", agua="", energia="", fezes_escore=None, midias=None,
):
    payload = {
        "paciente": paciente, "data_hora": data_hora_iso,
        "categorias": list(categorias or []), "gravidade": gravidade or "Leve",
        "freq_respiratoria": float(freq_respiratoria) if freq_respiratoria is not None else None,
        "apetite": apetite or None, "agua": agua or None, "energia": energia or None,
        "fezes_escore": int(fezes_escore) if fezes_escore is not None else None,
        "descricao": str(descricao or "").strip(), "midias": list(midias or []),
    }
    res = get_supabase().table("eventos_comportamento").insert(payload).execute()
    carregar_eventos_comportamento.clear()
    return res.data[0] if res.data else payload


def excluir_evento_comportamento(evento_id):
    get_supabase().table("eventos_comportamento").delete().eq("id", evento_id).execute()
    carregar_eventos_comportamento.clear()


@st.cache_data(ttl=60, show_spinner=False)
def carregar_exames_solicitados(paciente):
    try:
        res = (
            get_supabase()
            .table("exames_solicitados")
            .select("*")
            .eq("paciente", paciente)
            .order("created_at", desc=True)
            .limit(300)
            .execute()
        )
        return pd.DataFrame(res.data or []), True
    except Exception as e:
        if _tabela_inexistente(e, "exames_solicitados"):
            return pd.DataFrame(), False
        raise


def salvar_exame_solicitado(
    paciente, nome_exame, justificativa="", prioridade="Rotina",
    preparo="", origem="Tutor/Vet", status="A discutir com vet",
):
    nome_limpo = str(nome_exame or "").strip()
    if not nome_limpo:
        return False
    df_atual, ok = carregar_exames_solicitados(paciente)
    if ok and not df_atual.empty:
        abertos = df_atual[~df_atual["status"].isin(["Realizado", "Descartado"])]
        if any(_chave(n) == _chave(nome_limpo) for n in abertos["nome_exame"].tolist()):
            return False
    payload = {
        "paciente": paciente, "nome_exame": nome_limpo,
        "justificativa": str(justificativa or "").strip(),
        "prioridade": prioridade or "Rotina",
        "preparo": str(preparo or "").strip(),
        "origem": origem or "Tutor/Vet",
        "status": status or "A discutir com vet",
        "data_criacao": _hoje_br().isoformat(),
    }
    get_supabase().table("exames_solicitados").insert(payload).execute()
    carregar_exames_solicitados.clear()
    return True


def atualizar_status_exame(exame_id, novo_status, preparo=None, justificativa=None, prioridade=None):
    dados = {"status": novo_status}
    if novo_status == "Realizado":
        dados["data_realizacao"] = _hoje_br().isoformat()
    if preparo is not None:
        dados["preparo"] = preparo
    if justificativa is not None:
        dados["justificativa"] = justificativa
    if prioridade is not None:
        dados["prioridade"] = prioridade
    get_supabase().table("exames_solicitados").update(dados).eq("id", exame_id).execute()
    carregar_exames_solicitados.clear()


def excluir_exame_solicitado(exame_id):
    get_supabase().table("exames_solicitados").delete().eq("id", exame_id).execute()
    carregar_exames_solicitados.clear()


def gerar_backup_json(df_hist, paciente):
    sub = df_hist[df_hist["paciente"] == paciente] if (df_hist is not None and not df_hist.empty and "paciente" in df_hist.columns) else pd.DataFrame()
    foto, nasc, raca, catalogo = carregar_perfil(paciente)
    df_ev, ok_ev = carregar_eventos_comportamento(paciente)
    df_ex_sol, ok_ex = carregar_exames_solicitados(paciente)
    payload = {
        "versao": 2,
        "exportado_em": _hoje_br().isoformat(),
        "paciente": paciente,
        "perfil": {
            "data_nascimento": nasc.isoformat() if nasc else None,
            "raca": raca, "foto_base64": foto, "parametros_personalizados": catalogo,
        },
        "registros": [
            {
                "data": (parse_data(r.get("data")).isoformat() if parse_data(r.get("data")) else _s(r.get("data"))),
                "tipo_documento": _s(r.get("tipo_documento")), "medico": _s(r.get("medico")),
                "resumo": _s(r.get("resumo")), "parametros": _como_dict(r.get("parametros")),
                "itens": normalizar_itens(r.get("itens")),
            }
            for _, r in sub.iterrows()
        ],
        "eventos_comportamento": df_ev.to_dict(orient="records") if ok_ev and not df_ev.empty else [],
        "exames_solicitados": df_ex_sol.to_dict(orient="records") if ok_ex and not df_ex_sol.empty else [],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _chave_backup(r):
    d = parse_data(r.get("data"))
    return (
        d.isoformat() if d else _s(r.get("data")),
        _chave(_s(r.get("tipo_documento"))), _chave(_s(r.get("medico"))), _chave(_s(r.get("resumo")))[:200],
    )


def registros_a_restaurar(payload, df_hist_pac):
    existentes = set()
    if df_hist_pac is not None and not df_hist_pac.empty:
        existentes = {_chave_backup(r) for _, r in df_hist_pac.iterrows()}
    novos, pulados = [], 0
    for r in payload.get("registros") or []:
        if not isinstance(r, dict):
            continue
        if _chave_backup(r) in existentes:
            pulados += 1
        else:
            novos.append(r)
    return novos, pulados


def restaurar_registros(paciente, registros):
    inseridos = 0
    for r in registros:
        if salvar_registro(
            paciente, r.get("data") or _hoje_br().isoformat(),
            _s(r.get("tipo_documento")) or "Exame", _s(r.get("medico")),
            _s(r.get("resumo")), _como_dict(r.get("parametros")), normalizar_itens(r.get("itens")),
        ):
            inseridos += 1
    return inseridos


def gerar_ics(eventos):
    linhas = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//RelatorioVet//PT"]
    for i, ev in enumerate(eventos):
        d = parse_data(ev.get("data"))
        if not d:
            continue
        fim = d + datetime.timedelta(days=1)
        limpar = lambda s: re.sub(r"[\r\n]+", " ", str(s or "")).replace(",", r"\,").replace(";", r"\;")
        linhas += [
            "BEGIN:VEVENT", f"UID:relatoriovet-{d.strftime('%Y%m%d')}-{i}@local",
            f"DTSTART;VALUE=DATE:{d.strftime('%Y%m%d')}", f"DTEND;VALUE=DATE:{fim.strftime('%Y%m%d')}",
            f"SUMMARY:{limpar(ev.get('titulo'))}", f"DESCRIPTION:{limpar(ev.get('descricao'))}", "END:VEVENT",
        ]
    linhas.append("END:VCALENDAR")
    return "\r\n".join(linhas) + "\r\n"


def link_google_agenda(titulo, data, descricao=""):
    d = parse_data(data)
    if not d:
        return ""
    fim = d + datetime.timedelta(days=1)
    return (
        "https://calendar.google.com/calendar/render?action=TEMPLATE"
        f"&text={quote(str(titulo))}&dates={d.strftime('%Y%m%d')}/{fim.strftime('%Y%m%d')}"
        f"&details={quote(str(descricao))}"
    )


def lembretes_do_paciente(df_hist_pac):
    saida = []
    if df_hist_pac is None or df_hist_pac.empty:
        return saida
    for _, r in df_hist_pac.iterrows():
        tipo = _s(r.get("tipo_documento"))
        d = parse_data(r.get("data"))
        if tipo == "Lembrete" and d:
            saida.append({"id": r.get("id"), "data": d, "titulo": _s(r.get("resumo")), "origem": "Lembrete"})
        for ret in normalizar_itens(r.get("itens")).get("retornos", []):
            alvo = parse_data(ret.get("data"))
            if not alvo and d and (ret.get("prazo_min_dias") or ret.get("prazo_max_dias")):
                alvo = d + datetime.timedelta(days=int(ret.get("prazo_min_dias") or ret.get("prazo_max_dias")))
            if alvo:
                saida.append({"id": None, "data": alvo, "titulo": ret["descricao"], "origem": f"Receita de {formatar_data_br(d)}"})
    return sorted(saida, key=lambda x: x["data"])
