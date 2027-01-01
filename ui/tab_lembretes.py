import datetime
import streamlit as st

from core.config import FORMATO_DATA_BR, _hoje_br
from core.db import excluir_registro, gerar_ics, lembretes_do_paciente, link_google_agenda, salvar_registro


def render_tab_lembretes(paciente, df_pac):
    st.subheader("🔔 Lembretes, Vacinas e Retornos")

    with st.expander("➕ Novo lembrete manual", expanded=False):
        c1, c2 = st.columns([1, 2])
        data_l = c1.date_input("Data", value=_hoje_br() + datetime.timedelta(days=7), format="DD/MM/YYYY", key="lemb_data")
        titulo_l = c2.text_input("Descrição do lembrete", placeholder="Ex: Retorno cardiologista / Reforço vacina V10 / Repetir creatinina", key="lemb_titulo")
        if st.button("Salvar lembrete", type="primary", key="btn_salvar_lemb"):
            if not titulo_l.strip():
                st.warning("Informe a descrição do lembrete.")
            else:
                salvar_registro(paciente, data_l.isoformat(), "Lembrete", "", titulo_l.strip(), {}, {})
                st.success("Lembrete salvo!")
                st.rerun()

    lembs = lembretes_do_paciente(df_pac)
    if not lembs:
        st.info("Nenhum lembrete ou retorno programado.")
        return

    ics = gerar_ics([{"data": l["data"], "titulo": f"{paciente}: {l['titulo']}", "descricao": l["origem"]} for l in lembs])
    st.download_button(
        "📅 Exportar todos para Agenda (.ics)",
        data=ics.encode("utf-8"),
        file_name=f"lembretes_{paciente}.ics",
        mime="text/calendar",
    )

    hoje = _hoje_br()
    for i, l in enumerate(lembs):
        dias = (l["data"] - hoje).days
        icone = "🔴" if dias < 0 else ("🟡" if dias <= 7 else "🟢")
        prazo = f"há {abs(dias)}d" if dias < 0 else ("hoje" if dias == 0 else f"em {dias}d")
        c1, c2, c3 = st.columns([4, 1.5, 1])
        c1.markdown(f"{icone} **{l['data'].strftime(FORMATO_DATA_BR)}** ({prazo}) — **{l['titulo']}**  \n*{l['origem']}*")
        url_g = link_google_agenda(f"{paciente}: {l['titulo']}", l["data"], l["origem"])
        c2.link_button("Google Agenda", url_g, use_container_width=True)
        if l.get("id") and c3.button("🗑️", key=f"del_lemb_{l['id']}_{i}"):
            excluir_registro(l["id"])
            st.rerun()
