"""Generate and stage the same manifest for discovery and distribution."""

import json
import shutil
from pathlib import Path

from lyra.contracts.plugins import PluginInfo

from reimagina_test_port.plugin import create_plugin

root = Path(__file__).resolve().parents[1]
# lyra-plugin no longer has build-manifest; the definition still writes it.
manifest = create_plugin().manifest(
    plugin=PluginInfo(name="reimagina-test-port", version="0.1.0"),
    factory="reimagina_test_port.plugin:create_plugin",
)
text = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True)
(root / "lyra.plugin.json").write_text(text + "\n")
destination = root / "data/share/lyra/plugins/reimagina-test-port/lyra.plugin.json"
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / "lyra.plugin.json", destination)
