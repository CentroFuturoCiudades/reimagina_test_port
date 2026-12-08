"""Run the bundled example without a Lyra server."""

from lyra.runtime.local import LocalRunner

from reimagina_test_port.plugin import create_snapshot_plugin

runner = LocalRunner.from_definitions({"reimagina-test-port": create_snapshot_plugin()})
tables = runner.run("reimagina_built_form", parameters={"snapshot": "synthetic"}).tables
for name, table in tables.items():
    print(name)
    print(table.drop(columns="geometry").to_string(index=False))
