"""Revisions and origins that Lyra uses to decide when a result can be reused.

Lyra reuses a metric's result when its parameters, its ``code_revision`` and its
origins' revisions are the same. A metric that reads live data (the database, the
lake, local files) or writes the database declares an origin with no revision, so
Lyra never reuses it: a run "completed from cache" would not have written anything.
"""

from importlib import metadata

from lyra.sdk import Origin

try:
    # Bump the package version when a metric's calculation changes: results stored
    # under the old version are not reused.
    CODE_REVISION = metadata.version("reimagina-test-port")
except metadata.PackageNotFoundError:  # not installed (a source checkout)
    CODE_REVISION = "0+unknown"

# Revision None: the content can change between runs, so nothing is reused.
DATABASE = Origin(id="reimagina_database", description="Reimagina's PostgreSQL.")
LAKE = Origin(id="cfc_data_lake", description="The CFC data lake and its caches.")
# One origin for what reads or writes both. Lyra keeps a node's origins in a set, so
# two of them would come out of the manifest in a different order on every run.
DATABASE_AND_LAKE = Origin(
    id="reimagina_database+cfc_data_lake",
    description="Reimagina's PostgreSQL and the CFC data lake.",
)
SNAPSHOTS = Origin(id="prepared_snapshots", description="Local prepared snapshots.")
