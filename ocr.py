import base64
from io import BytesIO
from PIL import Image, ImageOps
import pdfplumber
import pytesseract
import streamlit as st
from google.genai import types


def _preparar_imagem_ocr(imagem):
    img = ImageOps.exif_transpose(imagem).convert("L")
    maior = max(img.size)
    if maior < 2000:
        fator = 2000 / maior
        img = img.resize((int(img.width * fator), int(img.height * fator)), Image.LANCZOS)
    return ImageOps.autocontrast(img)


def extrair_texto_imagem(imagem):
    try:
        return pytesseract.image_to_string(
            _preparar_imagem_ocr(imagem),
            lang="por",
            config="--psm 6 -c preserve_interword_spaces=1",
        )
    except Exception as e:
        st.error(f"Erro no OCR da imagem: {e}")
        return ""


def extrair_texto_pdf(arquivo_pdf):
    texto_completo = ""
    try:
        arquivo_pdf.seek(0)
        with pdfplumber.open(arquivo_pdf) as pdf:
            for pagina in pdf.pages:
                texto_pagina = pagina.extract_text()
                if texto_pagina and len(texto_pagina.strip()) > 20:
                    texto_completo += texto_pagina + "\n"
                else:
                    try:
                        texto_completo += extrair_texto_imagem(pagina.to_image(resolution=200).original) + "\n"
                    except Exception:
                        pass
    except Exception as e:
        st.error(f"Erro ao ler PDF: {e}")
    return texto_completo


def _foto_para_part(img, lado_max=2400, qualidade=92):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((lado_max, lado_max))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=qualidade)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def image_to_base64(image):
    buffered = BytesIO()
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode()
