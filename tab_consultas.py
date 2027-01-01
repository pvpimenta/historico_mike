import streamlit as st

from core.config import _hoje_br, _s, formatar_data_br, parse_data
from core.db import salvar_registro


def render_tab_consultas(paciente, df_pac):
    st.subheader("🩺 Diário de Consultas Veterinárias")

    with st.expander("➕ Registrar nova consulta", expanded=False):
        c1, c2 = st.columns([1, 2])
        d_cons = c1.date_input("Data da consulta", value=_hoje_br(), format="DD/MM/YYYY", key="cons_data")
        med_cons = c2.text_input("Veterinário / Especialidade / Clínica", placeholder="Ex: Dra. Ana — Nefrologia", key="cons_med")
        c3, c4 = st.columns(2)
        peso_cons = c3.number_input("Peso na consulta (kg, 0 = não informar)", min_value=0.0, max_value=120.0, value=0.0, step=0.1, key="cons_peso")
        temp_cons = c4.number_input("Temperatura (°C, 0 = não informar)", min_value=0.0, max_value=45.0, value=0.0, step=0.1, key="cons_temp")
        resumo_cons = st.text_area("Anotações, condutas e orientações da consulta", height=120, key="cons_resumo")
        if st.button("💾 Salvar consulta", type="primary", key="btn_salvar_cons"):
            if not resumo_cons.strip():
                st.warning("Escreva as anotações da consulta.")
            else:
                params = {}
                if peso_cons > 0:
                    params["Peso"] = {"valor": peso_cons, "unidade": "kg", "ref_min": None, "ref_max": None}
                if temp_cons > 0:
                    params["Temperatura"] = {"valor": temp_cons, "unidade": "°C", "ref_min": None, "ref_max": None}
                salvar_registro(paciente, d_cons.isoformat(), "Consulta Veterinária", med_cons.strip(), resumo_cons.strip(), params, {})
                st.success("Consulta salva!")
                st.rerun()

    if df_pac is None or df_pac.empty:
        st.info("Nenhuma consulta registrada.")
        return

    df_c = df_pac[df_pac["tipo_documento"].astype(str).str.contains("Consulta", case=False, na=False)].copy()
    if df_c.empty:
        st.info("Nenhuma consulta registrada ainda.")
        return

    df_c["_dt"] = df_c["data"].map(parse_data)
    df_c = df_c.sort_values("_dt", ascending=False, na_position="last")
    for _, r in df_c.iterrows():
        with st.expander(f"🩺 {formatar_data_br(r.get('data'))} — {_s(r.get('medico')) or 'Veterinário não informado'}"):
            st.write(_s(r.get("resumo")))
