from PIL import Image
import pandas as pd
import streamlit as st

from core.ai_client import DIETA_VAZIA, analisar_rotulo_com_ia, pesquisar_rotulo_na_internet
from core.charts import construir_fig_dietas
from core.config import CONFIG_PLOTLY, _hoje_br, _s, formatar_data_br, parse_data
from core.db import salvar_registro
from core.exams import NUTRIENTES_DIETA, montar_df_dietas
from core.ocr import extrair_texto_pdf


def render_tab_nutricao(paciente, df_pac):
    st.subheader("🥣 Nutrição, Rótulos e Evolução da Dieta")

    with st.expander("➕ Registrar nova ração / dieta (com leitura por IA ou busca web)", expanded=False):
        fotos_rot = st.file_uploader(
            "Foto(s) ou PDF da tabela de níveis de garantia",
            type=["jpg", "jpeg", "png", "webp", "pdf"],
            accept_multiple_files=True,
            key="nut_uploader",
        )
        c_ai1, c_ai2 = st.columns(2)
        if c_ai1.button("✨ Ler rótulo com IA", use_container_width=True, key="btn_ler_rotulo"):
            imgs, txts = [], []
            for f in fotos_rot or []:
                if f.name.lower().endswith(".pdf"):
                    txts.append(extrair_texto_pdf(f))
                else:
                    imgs.append(Image.open(f))
            if not imgs and not txts:
                st.warning("Envie uma foto ou PDF do rótulo.")
            else:
                with st.spinner("Lendo níveis de garantia..."):
                    dados, prov = analisar_rotulo_com_ia("\n".join(txts), imagens=imgs)
                if dados:
                    st.session_state["nut_rasc"] = dados
                    st.success(f"Rótulo lido ({prov})!")

        marca_busca = c_ai2.text_input("Ou pesquisar marca/linha na internet", placeholder="Ex: Royal Canin Renal Cães", key="nut_busca_web")
        if c_ai2.button("🌐 Pesquisar tabela oficial", use_container_width=True, key="btn_web_rotulo"):
            if not marca_busca.strip():
                st.warning("Informe o nome da ração para pesquisar.")
            else:
                with st.spinner("Pesquisando tabela nutricional..."):
                    dados, prov = pesquisar_rotulo_na_internet(marca_busca.strip())
                if dados:
                    st.session_state["nut_rasc"] = dados
                    st.success(f"Dados encontrados ({prov})!")

        rasc = st.session_state.get("nut_rasc") or dict(DIETA_VAZIA)
        d1, d2, d3 = st.columns([1.2, 2, 1.5])
        data_d = d1.date_input("Início da dieta", value=_hoje_br(), format="DD/MM/YYYY", key="nut_data")
        marca = d2.text_input("Marca / Produto", value=rasc.get("marca_produto", ""), key="nut_marca")
        indic = d3.text_input("Indicação", value=rasc.get("indicacao", ""), placeholder="Ex: Renal, Hipoalergênica", key="nut_indic")

        n1, n2, n3, n4, n5, n6 = st.columns(6)
        prot = n1.number_input("Proteína %", min_value=0.0, max_value=100.0, value=float(rasc.get("proteina", 0.0)), step=0.1, key="nut_prot")
        gord = n2.number_input("Gordura %", min_value=0.0, max_value=100.0, value=float(rasc.get("gordura", 0.0)), step=0.1, key="nut_gord")
        fosf = n3.number_input("Fósforo %", min_value=0.0, max_value=20.0, value=float(rasc.get("fosforo", 0.0)), step=0.05, format="%.2f", key="nut_fosf")
        sodio = n4.number_input("Sódio %", min_value=0.0, max_value=20.0, value=float(rasc.get("sodio", 0.0)), step=0.05, format="%.2f", key="nut_sodio")
        calc = n5.number_input("Cálcio %", min_value=0.0, max_value=20.0, value=float(rasc.get("calcio", 0.0)), step=0.05, format="%.2f", key="nut_calc")
        kcal = n6.number_input("kcal/kg", min_value=0.0, max_value=8000.0, value=float(rasc.get("kcal_kg", 0.0)), step=10.0, key="nut_kcal")
        obs = st.text_area("Observações / porção diária", value=rasc.get("observacoes", ""), height=70, key="nut_obs")

        if st.button("💾 Salvar dieta", type="primary", use_container_width=True, key="btn_save_dieta"):
            if not marca.strip():
                st.warning("Informe a marca/nome do alimento.")
            else:
                params = {
                    "Proteína Bruta": {"valor": prot, "unidade": "%"},
                    "Gordura (Extrato Etéreo)": {"valor": gord, "unidade": "%"},
                    "Fósforo": {"valor": fosf, "unidade": "%"},
                    "Sódio": {"valor": sodio, "unidade": "%"},
                    "Cálcio": {"valor": calc, "unidade": "%"},
                    "Energia Metabolizável": {"valor": kcal, "unidade": "kcal/kg"},
                }
                resumo = f"Ração: {marca.strip()} ({indic.strip() or 'Manutenção'}). {obs.strip()}".strip()
                salvar_registro(paciente, data_d.isoformat(), "Nutrição / Dieta", "", resumo, params, {})
                st.session_state.pop("nut_rasc", None)
                st.success("Dieta registrada!")
                st.rerun()

    if df_pac is None or df_pac.empty:
        st.info("Nenhuma dieta registrada ainda.")
        return

    df_nut = df_pac[df_pac["tipo_documento"].astype(str).str.contains("Nutri", case=False, na=False)].copy()
    if df_nut.empty:
        st.info("Nenhuma dieta registrada ainda.")
        return

    df_nut["_data_dt"] = pd.to_datetime(df_nut["data"].map(parse_data), errors="coerce")
    df_long = montar_df_dietas(df_nut)
    if not df_long.empty:
        selecionados = st.multiselect("Nutrientes no gráfico", NUTRIENTES_DIETA, default=NUTRIENTES_DIETA[:3], key="nut_sel_graf")
        if selecionados:
            st.plotly_chart(construir_fig_dietas(df_long, selecionados), use_container_width=True, config=CONFIG_PLOTLY)

    df_nut = df_nut.sort_values("_data_dt", ascending=False, na_position="last")
    for _, r in df_nut.iterrows():
        with st.expander(f"🥣 {formatar_data_br(r.get('data'))} — {_s(r.get('resumo'))[:90]}"):
            st.write(_s(r.get("resumo")))
