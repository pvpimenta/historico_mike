import datetime
import streamlit as st

from core.charts import construir_fig_frr
from core.clinical_engine import CATEGORIAS_COMPORTAMENTO, detectar_sinais_alerta_local
from core.config import (
    CONFIG_PLOTLY,
    SQL_TABELA_EVENTOS,
    _agora_br,
    _s,
    formatar_data_hora_br,
)
from core.crypto_media import (
    baixar_foto_evento,
    criptografia_configurada,
    enviar_foto_evento,
    excluir_fotos_evento,
)
from core.db import excluir_evento_comportamento, salvar_evento_comportamento


def render_tab_comportamento(paciente, df_eventos, ok_ev):
    st.subheader("🐾 Diário de Comportamento, Sinais Vitais & Álbum Criptografado")
    st.caption(
        "Registre sintomas, check-ins diários (apetite, água, energia, fezes, frequência respiratória em repouso) "
        "e fotos de ocorrências. Todas as fotos são **comprimidas (WebP)** e **criptografadas com Fernet** antes de irem ao Storage, "
        "e só são baixadas sob demanda ao clicar em *Ver foto*."
    )

    if not ok_ev:
        st.warning("A tabela `eventos_comportamento` ainda não existe no Supabase. Rode o SQL abaixo no SQL Editor do Supabase:")
        st.code(SQL_TABELA_EVENTOS, language="sql")
        return

    with st.expander("➕ Registrar novo evento / check-in diário", expanded=True):
        agora = _agora_br()
        c1, c2, c3 = st.columns([1.2, 1.2, 1.2])
        data_ev = c1.date_input("Data", value=agora.date(), format="DD/MM/YYYY", key="ev_data")
        hora_ev = c2.time_input("Hora", value=agora.time().replace(second=0, microsecond=0), key="ev_hora")
        gravidade = c3.selectbox("Gravidade", ["Leve", "Moderado", "Alerta / Urgente"], key="ev_grav")

        categorias = st.multiselect(
            "Categorias / sinais observados",
            CATEGORIAS_COMPORTAMENTO,
            default=["Check-in diário normal"],
            key="ev_cats",
        )

        st.markdown("**Check-in estruturado (opcional)**")
        k1, k2, k3, k4, k5 = st.columns(5)
        usar_frr = k1.checkbox("Informar FRR", value=False, key="ev_usar_frr")
        frr = k1.number_input("FRR (mpm)", min_value=5.0, max_value=140.0, value=24.0, step=1.0, disabled=not usar_frr, key="ev_frr")
        apetite = k2.selectbox("Apetite", ["", "Normal", "Reduzido", "Recusa total", "Aumentado"], key="ev_apetite")
        agua = k3.selectbox("Água", ["", "Normal", "Bebendo mais", "Bebendo menos"], key="ev_agua")
        energia = k4.selectbox("Energia", ["", "Normal", "Mais sonolento", "Prostrado", "Agitado"], key="ev_energia")
        usar_fezes = k5.checkbox("Escore fezes", value=False, key="ev_usar_fezes")
        fezes_esc = k5.slider("Fezes (1=duro, 7=líquido)", 1, 7, 3, disabled=not usar_fezes, key="ev_fezes")

        descricao = st.text_area(
            "Descrição do episódio / contexto",
            height=90,
            placeholder="Ex: Ficou muito sonolento após o passeio; respiração mais rápida dormindo...",
            key="ev_desc",
        )

        alertas_pre = detectar_sinais_alerta_local(categorias, gravidade, frr if usar_frr else None, energia)
        if alertas_pre:
            st.error("**🚨 Atenção veterinária recomendada:**\n" + "\n".join(f"- {a}" for a in alertas_pre))

        st.markdown("**📷 Fotos da ocorrência (criptografadas no Storage — máximo 5 por evento)**")
        if not criptografia_configurada():
            st.info("Configure `MEDIA_ENCRYPTION_KEY` nos secrets do Streamlit para habilitar o envio de fotos criptografadas.")
            fotos_up = []
            legenda_foto = ""
        else:
            fotos_up = st.file_uploader(
                "Anexar fotos (lesão, vômito, fezes, postura, etc.)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="ev_fotos_up",
            )
            legenda_foto = st.text_input("Legenda das fotos (opcional)", key="ev_legenda_foto")

        if st.button("💾 Salvar evento", type="primary", use_container_width=True, key="btn_salvar_ev"):
            if not categorias and not descricao.strip():
                st.warning("Selecione ao menos uma categoria ou escreva uma descrição.")
            else:
                dt_comb = datetime.datetime.combine(
                    data_ev, hora_ev, tzinfo=datetime.timezone(datetime.timedelta(hours=-3))
                )
                midias_salvas = []
                erro_upload = False
                if fotos_up:
                    with st.spinner("Comprimindo e criptografando fotos (Fernet)..."):
                        for f_up in fotos_up[:5]:
                            try:
                                meta = enviar_foto_evento(paciente, f_up, legenda=legenda_foto)
                                midias_salvas.append(meta)
                            except Exception as e:
                                erro_upload = True
                                st.error(f"Erro ao enviar '{f_up.name}': {e}")
                if not erro_upload:
                    salvar_evento_comportamento(
                        paciente=paciente,
                        data_hora_iso=dt_comb.isoformat(),
                        categorias=categorias,
                        gravidade=gravidade,
                        descricao=descricao,
                        freq_respiratoria=frr if usar_frr else None,
                        apetite=apetite,
                        agua=agua,
                        energia=energia,
                        fezes_escore=fezes_esc if usar_fezes else None,
                        midias=midias_salvas,
                    )
                    st.success("Evento registrado com sucesso!")
                    st.rerun()

    st.divider()

    # Gráfico de FRR se houver medições
    fig_frr = construir_fig_frr(df_eventos)
    if fig_frr.data:
        st.plotly_chart(fig_frr, use_container_width=True, config=CONFIG_PLOTLY)

    if df_eventos is None or df_eventos.empty:
        st.info("Nenhum evento comportamental registrado ainda.")
        return

    # Filtros da linha do tempo
    f1, f2 = st.columns([2, 1])
    filtro_cat = f1.multiselect("Filtrar por categoria", CATEGORIAS_COMPORTAMENTO, key="ev_filtro_cat")
    filtro_grav = f2.selectbox("Gravidade", ["Todas", "Leve", "Moderado", "Alerta / Urgente"], key="ev_filtro_grav")

    df_show = df_eventos.copy()
    if filtro_grav != "Todas":
        df_show = df_show[df_show["gravidade"] == filtro_grav]
    if filtro_cat:
        df_show = df_show[df_show["categorias"].apply(lambda cs: bool(set(cs or []) & set(filtro_cat)))]

    st.markdown(f"### 🗂️ Linha do Tempo ({len(df_show)} evento(s))")
    badge = {"Leve": "🟢", "Moderado": "🟠", "Alerta / Urgente": "🔴"}

    for _, ev in df_show.iterrows():
        ev_id = ev.get("id")
        grav = _s(ev.get("gravidade")) or "Leve"
        cats = ev.get("categorias") or []
        midias = ev.get("midias") or []
        titulo = (
            f"{badge.get(grav, '⚪')} **{formatar_data_hora_br(ev.get('data_hora'))}** · "
            f"{', '.join(cats) if cats else 'Registro'}"
            + (f" · 📷 {len(midias)} foto(s)" if midias else "")
        )
        with st.expander(titulo):
            chips = []
            if ev.get("freq_respiratoria") is not None and str(ev.get("freq_respiratoria")) != "nan":
                chips.append(f"🫁 FRR: **{float(ev['freq_respiratoria']):g} mpm**")
            if _s(ev.get("apetite")):
                chips.append(f"🍽️ Apetite: **{_s(ev.get('apetite'))}**")
            if _s(ev.get("agua")):
                chips.append(f"💧 Água: **{_s(ev.get('agua'))}**")
            if _s(ev.get("energia")):
                chips.append(f"⚡ Energia: **{_s(ev.get('energia'))}**")
            if ev.get("fezes_escore") is not None and str(ev.get("fezes_escore")) != "nan":
                chips.append(f"💩 Fezes: **escore {int(ev['fezes_escore'])}/7**")
            if chips:
                st.markdown(" · ".join(chips))
            if _s(ev.get("descricao")):
                st.write(_s(ev.get("descricao")))

            # Lazy loading das fotos criptografadas
            if midias:
                st.markdown("**🔐 Fotos anexadas (carregamento sob demanda):**")
                cols_m = st.columns(min(3, len(midias)))
                for idx_m, m in enumerate(midias):
                    col_m = cols_m[idx_m % len(cols_m)]
                    cache_key = f"foto_dec_{ev_id}_{idx_m}"
                    with col_m:
                        leg = _s(m.get("legenda")) or _s(m.get("nome_original")) or f"Foto {idx_m + 1}"
                        kb = round((m.get("bytes_comprimido") or 0) / 1024, 1)
                        if cache_key in st.session_state:
                            st.image(st.session_state[cache_key], caption=f"{leg} ({kb} KB)", use_container_width=True)
                            if st.button("Ocultar foto", key=f"hide_{cache_key}"):
                                st.session_state.pop(cache_key, None)
                                st.rerun()
                        else:
                            st.caption(f"🔒 {leg} ({kb} KB criptografado)")
                            if st.button("👁️ Ver foto", key=f"show_{cache_key}"):
                                try:
                                    with st.spinner("Baixando e descriptografando..."):
                                        st.session_state[cache_key] = baixar_foto_evento(m)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Não foi possível descriptografar: {e}")

            if st.button("🗑️ Excluir evento e fotos", key=f"del_ev_{ev_id}"):
                excluir_fotos_evento(midias)
                excluir_evento_comportamento(ev_id)
                st.rerun()
