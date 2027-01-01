from fpdf import FPDF
from core.config import _hoje_br, _s, formatar_data_br


def limpar_texto_pdf(texto):
    replaces = {
        "•": "-", "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...",
        "µ": "u", "²": "2", "³": "3", "°": " graus", "×": "x", "→": "->", "≥": ">=", "≤": "<=",
    }
    for k, v in replaces.items():
        texto = texto.replace(k, v)
    return texto.encode("latin-1", "ignore").decode("latin-1")


def construir_texto_relatorio(paciente, idade_texto, raca_salva, relatorio_ia, historico_sub):
    linhas = [
        f"RELATORIO CLINICO VETERINARIO - {paciente.upper()}",
        f"Data de geracao: {formatar_data_br(_hoje_br())}",
    ]
    if idade_texto or raca_salva:
        linhas.append(f"Perfil: {raca_salva or 'Raça não informada'} | Idade: {idade_texto or 'Não informada'}")
    linhas += ["=" * 60, ""]
    if relatorio_ia:
        linhas += ["RESUMO CLINICO (IA):", relatorio_ia, "", "=" * 60, ""]
    linhas += ["HISTORICO CRONOLOGICO DE REGISTROS:", ""]
    for _, row in historico_sub.iterrows():
        linhas.append(f"[{formatar_data_br(row.get('data'))}] {row.get('tipo_documento', '')} | Vet/Lab: {row.get('medico', '-')}")
        linhas.append(f"Resumo: {row.get('resumo', '')}")
        linhas.append("-" * 40)
    return "\n".join(linhas)


def gerar_pdf_bytes(titulo, texto_relatorio):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, limpar_texto_pdf(titulo), new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, limpar_texto_pdf(texto_relatorio))
    return bytes(pdf.output())


def construir_checklist_exames_texto(paciente, df_exames_sol):
    linhas = [
        f"LISTA DE EXAMES A SOLICITAR / DISCUTIR - {paciente.upper()}",
        f"Gerado em: {formatar_data_br(_hoje_br())}",
        "=" * 60, "",
    ]
    if df_exames_sol is None or df_exames_sol.empty:
        linhas.append("Nenhum exame cadastrado.")
        return "\n".join(linhas)
    for _, r in df_exames_sol.iterrows():
        status = _s(r.get("status"))
        if status == "Descartado":
            continue
        box = "[X]" if status == "Realizado" else "[ ]"
        linhas.append(f"{box} {r.get('nome_exame', '')} | Prioridade: {r.get('prioridade', 'Rotina')} | Status: {status}")
        if _s(r.get("justificativa")):
            linhas.append(f"    Justificativa: {_s(r.get('justificativa'))}")
        if _s(r.get("preparo")):
            linhas.append(f"    Preparo: {_s(r.get('preparo'))}")
        linhas.append("")
    return "\n".join(linhas)
