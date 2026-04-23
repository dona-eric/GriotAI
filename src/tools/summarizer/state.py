import operator
from typing import Annotated, Any, TypedDict


def keep_last(_current: Any, new: Any) -> Any:
    """Reducer: conserve la valeur la plus récente."""
    return new


class AgentState(TypedDict, total=False):
    # Entrées génériques (fichiers, URLs, textes)
    input_sources: list[str]

    # Compatibilité rétro (ancien flux basé fichiers)
    input_files: list[str]

    # Données extraites/produites par les nœuds (accumulation)
    extracted_data: Annotated[list[dict[str, Any]], operator.add]

    # Sorties globales
    final_report: str
    export_path: str

    # Journal d'erreurs accumulé entre nœuds
    errors: Annotated[list[str], operator.add]

    # Étape courante du workflow (last-write-wins)
    current_step: Annotated[str, keep_last]
