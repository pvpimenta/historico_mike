import hmac
import json
import pandas as pd
import streamlit as st

from core.config import VERSAO_APP, _hoje_br, _s, formatar_data_br, parse_data
from core.crypto_media import criptografia_configurada, obter_bucket_midia
from core.exams import (
    _como_dict,
    extrair_valor_param,
    grupos_duplicados,
    montar_df_exames,
    montar_tratamentos,
    motivo_parametro_ignorado,
    normalizar_itens,
    normalizar_nome_parametro,
)


def _admin_configurado():
    return bool(str(st.secrets.get("ADMIN_PASSWORD", "")).strip())


def _senha_admin_correta(digitada):
    esperada = str(st.secrets.get("ADMIN_PASSWORD", "")).strip()
    return bool(esperada) and hmac.compare_digest(str(digitada or "").strip(), esperada)


def _analisar_registros_paciente(df_pac, especie):
    problemas, por_registro = [], []
    for _, r in df_pac.iterrows():
        rid, tipo = r.get("id"), _s(r.get("tipo_documento"))
        data_bruta, data_ok = _s(r.get("data")), parse_data(r.get("data"))
        params, itens = _como_dict(r.get("parametros")), normalizar_itens(r.get("itens"))
        flags = []
        if not data_ok:
            flags.append("data_invalida")
            problemas.append(f"Registro #{rid} ({tipo}): data ilegível ({data_bruta!r}).")
        for nome, bruto in params.items():
            val, unid, _, _ = extrair_valor_param(bruto, nome)
            if val is None:
                flags.append(f"param_sem_numero:{nome}")
                continue
            nome_pad = normalizar_nome_parametro(nome)
            if motivo_parametro_ignorado(nome_pad, tipo):
                flags.append(f"ignorado:{nome_pad}")
            if not unid and nome_pad != "Peso":
                flags.append(f"sem_unidade:{nome_pad}")
        por_registro.append({
            "id": rid, "data": formatar_data_br(data_bruta), "tipo": tipo,
            "n_params": len(params), "n_meds": len(itens.get("medicamentos", [])), "flags": ", ".join(flags[:5]),
        })
    df_ex = montar_df_exames(df_pac, especie=especie)
    trat = montar_tratamentos(df_pac)
    return {
        "n_registros": len(df_pac),
        "n_exames_linhas": len(df_ex),
        "n_parametros_unicos": int(df_ex["parametro"].nunique()) if not df_ex.empty else 0,
        "n_tratamentos": len(trat),
        "n_grupos_duplicados": len(grupos_duplicados(df_pac, _s(df_pac["paciente"].iloc[0]))) if not df_pac.empty else 0,
        "problemas": problemas,
        "por_registro": por_registro,
    }


def gerar_relatorio_debug(df_hist, paciente, especie, df_eventos=None, ok_ev=False, df_ex_sol=None, ok_ex=False):
    df_pac = df_hist[df_hist["paciente"] == paciente] if (df_hist is not None and not df_hist.empty and "paciente" in df_hist.columns) else pd.DataFrame()
    return {
        "versao_app": VERSAO_APP, "data_relatorio": _hoje_br().isoformat(),
        "paciente": paciente, "especie": especie,
        "config": {
            "gemini_ativo": bool(str(st.secrets.get("GEMINI_API_KEY", "")).strip()),
            "modelo_gemini_em_uso": st.session_state.get("_modelo_gemini_ativo", "não chamado ainda"),
            "groq_ativo": bool(str(st.secrets.get("GROQ_API_KEY", "")).strip()),
            "criptografia_fernet_ativa": criptografia_configurada(),
            "bucket_midia": obter_bucket_midia(),
            "tabela_eventos_ok": ok_ev,
            "n_eventos_comportamento": len(df_eventos) if (ok_ev and df_eventos is not None) else 0,
            "tabela_exames_sol_ok": ok_ex,
            "n_exames_solicitados": len(df_ex_sol) if (ok_ex and df_ex_sol is not None) else 0,
        },
        "historico": _analisar_registros_paciente(df_pac, especie),
    }


def mostrar_painel_debug(df_hist, paciente, especie, df_eventos=None, ok_ev=False, df_ex_sol=None, ok_ex=False):
    st.subheader("🛠️ Painel de Diagnóstico (Admin)")
    if not _admin_configurado():
        st.info("Defina `ADMIN_PASSWORD` nos secrets para habilitar o painel administrativo.")
        return
    if not st.session_state.get("admin_ok"):
        senha = st.text_input("Senha de administrador", type="password", key="admin_pwd_input")
        if st.button("Desbloquear painel admin"):
            if _senha_admin_correta(senha):
                st.session_state["admin_ok"] = True
                st.rerun()
            else:
                st.error("Senha incorreta.")
        return
    rel = gerar_relatorio_debug(df_hist, paciente, especie, df_eventos, ok_ev, df_ex_sol, ok_ex)
    st.json(rel["config"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", rel["historico"]["n_registros"])
    c2.metric("Parâmetros únicos", rel["historico"]["n_parametros_unicos"])
    c3.metric("Tratamentos", rel["historico"]["n_tratamentos"])
    c4.metric("Grupos duplicados", rel["historico"]["n_grupos_duplicados"])
    if rel["historico"]["problemas"]:
        st.warning("\n".join(rel["historico"]["problemas"]))
    st.download_button(
        "⬇️ Baixar JSON de diagnóstico",
        data=json.dumps(rel, ensure_ascii=False, indent=2),
        file_name=f"debug_{paciente}_{_hoje_br().isoformat()}.json",
        mime="application/json",
    )
