import streamlit as st

from core.charts import construir_fig_tratamentos
from core.config import CONFIG_PLOTLY, FORMATO_DATA_BR, _hoje_br
from core.db import salvar_registro
from core.exams import calendario_doses, doses_do_dia, montar_tratamentos, parse_intervalo_horas


def render_tab_medicamentos(paciente, df_pac):
    st.subheader("💊 Medicamentos & Cronograma de Doses")

    with st.expander("➕ Registrar medicamento manualmente", expanded=False):
        c1, c2, c3 = st.columns([2, 1.2, 1])
        nome_m = c1.text_input("Nome do medicamento", placeholder="Ex: Benazepril, Pimobendan, Omeprazol", key="med_nome")
        dose_m = c2.text_input("Dose", placeholder="Ex: 1/2 comprimido (5 mg)", key="med_dose")
        via_m = c3.selectbox("Via", ["Oral", "Tópico", "Subcutâneo", "Oftálmico", "Otológico", "Outro"], key="med_via")
        c4, c5, c6 = st.columns(3)
        ini_m = c4.date_input("Início", value=_hoje_br(), format="DD/MM/YYYY", key="med_ini")
        freq_m = c5.text_input("Frequência", value="12 em 12 horas", placeholder="Ex: 1x ao dia, 12 em 12h", key="med_freq")
        dur_m = c6.number_input("Duração (dias, 0 = uso contínuo)", min_value=0, max_value=365, value=0, key="med_dur")
        obs_m = st.text_input("Observações / prescrição", placeholder="Ex: Dar em jejum ou com alimento", key="med_obs")
        if st.button("💾 Salvar medicamento", type="primary", key="btn_save_med"):
            if not nome_m.strip():
                st.warning("Informe o nome do medicamento.")
            else:
                fase = {
                    "frequencia": freq_m.strip(),
                    "intervalo_horas": parse_intervalo_horas(freq_m),
                    "duracao_dias": int(dur_m) if dur_m > 0 else None,
                }
                itens = {
                    "medicamentos": [{
                        "nome": nome_m.strip(), "dose": dose_m.strip(), "via": via_m,
                        "uso": "Contínuo" if dur_m == 0 else "Temporário",
                        "inicio": ini_m.isoformat(), "condicional": "", "observacao": obs_m.strip(),
                        "fases": [fase],
                    }]
                }
                resumo = f"Medicamento: {nome_m.strip()} {dose_m.strip()} ({freq_m.strip()})".strip()
                salvar_registro(paciente, ini_m.isoformat(), "Medicamento", "", resumo, {}, itens)
                st.success("Medicamento salvo!")
                st.rerun()

    trat = montar_tratamentos(df_pac)
    if trat.empty:
        st.info("Nenhum medicamento estruturado encontrado. Registre uma receita na aba **Registrar** ou adicione manualmente acima.")
        return

    hoje = _hoje_br()
    doses_h = doses_do_dia(trat, hoje)
    if doses_h:
        st.success("**Doses previstas para hoje:** " + " · ".join(f"{m} ({n}×)" for m, n in doses_h))

    st.plotly_chart(construir_fig_tratamentos(trat), use_container_width=True, config=CONFIG_PLOTLY)

    tab_cal, tab_lista = st.tabs(["📅 Calendário Diário de Doses", "📋 Lista de Tratamentos"])
    with tab_cal:
        df_cal, sem_freq = calendario_doses(trat)
        if not df_cal.empty:
            df_cal_show = df_cal.copy()
            df_cal_show.index = [d.strftime(FORMATO_DATA_BR) for d in df_cal_show.index]
            st.dataframe(df_cal_show, use_container_width=True)
        if sem_freq:
            st.caption(f"Sem frequência calculável automaticamente: {', '.join(sem_freq)}")
    with tab_lista:
        show = trat[["medicamento", "dose", "via", "esquema", "inicio", "fim", "observacao"]].copy()
        show["inicio"] = show["inicio"].map(lambda d: d.strftime(FORMATO_DATA_BR) if d else "—")
        show["fim"] = show["fim"].map(lambda d: d.strftime(FORMATO_DATA_BR) if d else "—")
        show.columns = ["Medicamento", "Dose", "Via", "Esquema", "Início", "Fim/Prev.", "Observações"]
        st.dataframe(show, use_container_width=True, hide_index=True)
