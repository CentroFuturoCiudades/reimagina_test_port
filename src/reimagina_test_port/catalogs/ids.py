"""Database ids of the elements a package loads.

A package's own ids (``location_id`` in Lyra) are stable text. The database's are
``uuid5(project, type, id)``: **two projects never share an element**, not even a
block. (The baseline of a city read from the lake keys blocks by CVEGEO and shares
them between projects; that flow does not go through here.)

A changes package (a child's) names elements by their database ids. An element it
adds keeps its id: inside a load it is ``@<uuid>`` (``database_id``), which
``element_uuid`` returns as it is.
"""

import uuid

from reimagina_test_port.ingestion.cadastral import ELEMENTS_UUID_NAMESPACE

# Marks an id that already is the database's (an element a changes package adds).
DATABASE_ID = "@"


def database_id(element_id: str) -> str:
    """The load's id of an element whose database id is ``element_id``."""
    return DATABASE_ID + element_id


def element_uuid(project_id: str, element_type: str, location_id: str) -> str:
    """The id the database gives the package's ``location_id`` in ``project_id``;
    an id marked with ``DATABASE_ID`` is the database's already."""
    if location_id.startswith(DATABASE_ID):
        return location_id.removeprefix(DATABASE_ID)
    return str(
        uuid.uuid5(
            ELEMENTS_UUID_NAMESPACE, f"{project_id}:{element_type}:{location_id}"
        )
    )
