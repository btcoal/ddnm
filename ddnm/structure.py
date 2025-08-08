"""Structure definition for Dynamic Dependence Network Models (DDNMs).

Defines and validates a triangular multiregression dynamic model (MDM) structure.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class NetworkStructure:
    """Triangular contemporaneous dependence structure.

    Attributes:
        order: Ordered list of series names (parents must precede children).
        parents_by_series: Mapping from series name to list of parent series names.
    """

    order: Sequence[str]
    parents_by_series: Dict[str, List[str]]

    def parents(self, series: str) -> List[str]:
        return self.parents_by_series.get(series, [])


def define_structure(order: Sequence[str], parents: Dict[str, List[str]]) -> NetworkStructure:
    """Validate and return a triangular network structure.

    Rules:
    - `order` defines the topological order; no parent may have index >= child.
    - All series in `parents` must be present in `order`.
    - No cycles by construction due to triangularity constraint above.
    """
    index_of = {name: idx for idx, name in enumerate(order)}

    # Validate series names
    for series, parent_list in parents.items():
        if series not in index_of:
            raise ValueError(f"Series '{series}' not in provided order")
        for parent in parent_list:
            if parent not in index_of:
                raise ValueError(f"Parent '{parent}' not in provided order")
            if index_of[parent] >= index_of[series]:
                raise ValueError(
                    f"Invalid parent '{parent}' for child '{series}': parent must precede child in order"
                )

    # Ensure every series has an entry
    parents_complete = {name: list(parents.get(name, [])) for name in order}

    return NetworkStructure(order=list(order), parents_by_series=parents_complete)
