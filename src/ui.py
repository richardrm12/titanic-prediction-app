from pathlib import Path

import streamlit as st


def inject_css(css_path: str = "styles/app.css") -> None:
    css_file = Path(css_path)
    if not css_file.exists():
        st.warning(f"No se encontró el archivo de estilos: {css_path}")
        return

    css = css_file.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
