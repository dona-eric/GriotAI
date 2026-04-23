from __future__ import annotations

import os
from datetime import datetime

from fpdf import FPDF

from .state import AgentState


def _sanitize_for_pdf(text: str) -> str:
    """
    Convertit le texte en latin-1 pour compatibilité avec FPDF classique.
    Les caractères non supportés sont remplacés.
    """
    return text.encode("latin-1", "replace").decode("latin-1")


def exporter_node(state: AgentState) -> dict:
    """
    Exporte le résumé final en PDF de manière robuste et renvoie le chemin d'export.
    """
    report_text = (state.get("final_report") or "").strip()
    if not report_text:
        report_text = "Aucun résumé disponible."

    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join("outputs", f"rapport_final_{timestamp}.pdf")

    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=12)
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 8, _sanitize_for_pdf(report_text))
        pdf.output(output_path)

        return {
            "export_path": output_path,
            "current_step": "completed",
        }

    except Exception as exc:
        return {
            "export_path": "",
            "errors": [f"exporter_node: {exc}"],
            "current_step": "export_failed",
        }
