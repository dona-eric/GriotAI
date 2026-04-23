from langgraph.graph import END, StateGraph
from src.tools.summarizer.generic_extractor_node import generic_extractor_node

from src.tools.summarizer.analysis_node import tabular_analyst_node
from src.tools.summarizer.exporter_pdf_node import exporter_node
from src.tools.summarizer.ocr_processor_node import ocr_processor_node
from src.tools.summarizer.resume_node import summarizer_node
from src.tools.summarizer.router import router_node
from src.tools.summarizer.state import AgentState

# Graphe déterministe:
# router -> generic_extractor -> ocr_processor -> tabular_analyst -> summarizer -> exporter -> END
# Chaque nœud filtre ses items et devient no-op s'il n'a rien à traiter.
workflow = StateGraph(AgentState)

workflow.add_node("router", router_node)
workflow.add_node("generic_extractor", generic_extractor_node)
workflow.add_node("ocr_processor", ocr_processor_node)
workflow.add_node("tabular_analyst", tabular_analyst_node)
workflow.add_node("summarizer", summarizer_node)
workflow.add_node("exporter", exporter_node)

workflow.set_entry_point("router")
workflow.add_edge("router", "generic_extractor")
workflow.add_edge("generic_extractor", "ocr_processor")
workflow.add_edge("ocr_processor", "tabular_analyst")
workflow.add_edge("tabular_analyst", "summarizer")
workflow.add_edge("summarizer", "exporter")
workflow.add_edge("exporter", END)

graph = workflow.compile()
