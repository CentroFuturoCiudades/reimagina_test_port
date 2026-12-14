"""Database ids of the elements a package loads.

A package's own ids (``location_id`` in Lyra) are stable text. The database's are
``uuid5(project, type, id)``: **two projects never share an element**, not even a
block. (The baseline of a city read from the lake keys blocks by CVEGEO and shares
them between projects; that flow does not go through here.)
"""

import uuid

from reimagina_test_port.ingestion.cadastral import ELEMENTS_UUID_NAMESPACE


def element_uuid(project_id: str, element_type: str, location_id: str) -> str:
    """The id the database gives the package's ``location_id`` in ``project_id``."""
    return str(
        uuid.uuid5(
            ELEMENTS_UUID_NAMESPACE, f"{project_id}:{element_type}:{location_id}"
        )
    )
