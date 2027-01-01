import streamlit as st

from core.config import SQL_TABELA_EXAMES_SOLICITADOS, _hoje_br, _s, formatar_data_br
from core.db import atualizar_status_exame, excluir_exame_solicitado, salvar_exame_solicitado
from core.reports import construir_checklist_exames_texto, gerar_pdf_bytes

STATUS_EXAMES = ["A discutir com vet", "Aprovado/Agendado", "Realizado", "Descartado"]
PRIORIDADES = ["Alta", "Média", "Rotina"]


def render_tab_exames_solicitar(paciente, df_ex_sol, ok_ex):
    st.subheader("📋 Exames a Solicitar / Discutir com o Veterinário")
    st.caption(
        "Centralize exames sugeridos pela Investigação Integrada, pelo veterinário ou por você. "
        "Exporte um checklist em PDF para levar à próxima consulta."
    )

    if not ok_ex:
        st.warning("A tabela `exames_solicitados` ainda não existe no Supabase. Rode o SQL abaixo no SQL Editor do Supabase:")
        st.code(SQL_TABELA_EXAMES_SOLICITADOS, language="sql")
        return

    with st.expander("➕ Adicionar novo exame à lista", expanded=False):
        c1, c2 = st.columns([2, 1])
        nome_ex = c1.text_input("Nome do exame", placeholder="Ex: Ecocardiograma, Urinálise + UPC, SDMA, Cortisol...", key="exsol_nome")
        prio = c2.selectbox("Prioridade", PRIORIDADES, index=1, key="exsol_prio")
        just = st.text_area("Justificativa / por que pedir", height=70, placeholder="Ex: Investigar aumento da FRR e sonolência...", key="exsol_just")
        preparo = st.text_input("Preparo necessário (opcional)", placeholder="Ex: Jejum alimentar de 8h; não suspender remédio de pressão", key="exsol_prep")
        if st.button("Adicionar exame", type="primary", key="btn_add_exsol"):
            if not nome_ex.strip():
                st.warning("Informe o nome do exame.")
            else:
                ok = salvar_exame_solicitado(paciente, nome_ex.strip(), just.strip(), prio, preparo.strip(), origem="Tutor/Vet")
                if ok:
                    st.success(f"Exame '{nome_ex.strip()}' adicionado!")
                    st.rerun()
                else:
                    st.info("Este exame já está na lista em aberto.")

    if df_ex_sol is None or df_ex_sol.empty:
        st.info("Nenhum exame na lista ainda. Você pode adicionar manualmente acima ou enviar diretamente da aba **Investigação**.")
        return

    # Botão exportar checklist PDF
    texto_ck = construir_checklist_exames_texto(paciente, df_ex_sol)
    pdf_ck = gerar_pdf_bytes(f"Exames a Solicitar - {paciente}", texto_ck)
    st.download_button(
        "⬇️ Baixar Checklist de Exames em PDF (para levar ao vet)",
        data=pdf_ck,
        file_name=f"exames_solicitar_{paciente}_{_hoje_br().isoformat()}.pdf",
        mime="application/pdf",
    )

    filtro_st = st.multiselect("Filtrar status", STATUS_EXAMES, default=["A discutir com vet", "Aprovado/Agendado"], key="exsol_filtro_st")
    df_f = df_ex_sol[df_ex_sol["status"].isin(filtro_st)] if filtro_st else df_ex_sol

    icone_prio = {"Alta": "🔴", "Média": "🟠", "Rotina": "🟢"}
    for _, row in df_f.iterrows():
        eid = row.get("id")
        prio = _s(row.get("prioridade")) or "Rotina"
        st_atual = _s(row.get("status")) or "A discutir com vet"
        titulo = f"{icone_prio.get(prio, '⚪')} **{row.get('nome_exame')}** · {prio} · `{st_atual}`"
        with st.expander(titulo):
            st.caption(f"Origem: {_s(row.get('origem')) or 'Tutor/Vet'} · Criado em: {formatar_data_br(row.get('data_criacao'))}")
            if _s(row.get("justificativa")):
                st.markdown(f"**Justificativa:** {_s(row.get('justificativa'))}")
            if _s(row.get("preparo")):
                st.markdown(f"**Preparo:** {_s(row.get('preparo'))}")

            c_a, c_b, c_c = st.columns([2, 1, 1])
            novo_st = c_a.selectbox(
                "Atualizar status",
                STATUS_EXAMES,
                index=STATUS_EXAMES.index(st_atual) if st_atual in STATUS_EXAMES else 0,
                key=f"sel_st_{eid}",
            )
            if c_b.button("Salvar status", key=f"btn_st_{eid}"):
                atualizar_status_exame(eid, novo_st)
                st.rerun()
            if c_c.button("🗑️ Excluir", key=f"btn_del_exsol_{eid}"):
                excluir_exame_solicitado(eid)
                st.rerun()
