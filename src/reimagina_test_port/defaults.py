"""The default projects of each deployment, brought up to date when its worker
starts (``docker/entrypoint.sh``): ``python -m reimagina_test_port.defaults``.

A deployment is named by ``CONTAINER_APP_NAME``, which Azure Container Apps sets in
every container; one not in ``DEFAULTS`` (or a run outside Azure) does nothing.
``REIMAGINA_DEFAULT_PROJECTS`` names one instead, to try it elsewhere. Each merge to
``dev`` deploys a new revision, so its worker restarts and runs this: only what is
missing or out of date is done (``ingestion.default_projects``).

It never stops the worker: problems are logged as warnings and it exits with 0.
"""

import logging
import multiprocessing
import os
import sys
from dataclasses import dataclass, field

logger = logging.getLogger("reimagina_test_port.defaults")

APP_ENV_VAR = "CONTAINER_APP_NAME"
OVERRIDE_ENV_VAR = "REIMAGINA_DEFAULT_PROJECTS"


@dataclass(frozen=True)
class Defaults:
    template: str  # az://... folder of a published template version
    organization_id: str  # of the projects it creates
    users: dict[str, str] = field(default_factory=dict)  # email -> role


MEXICALI_ORG_DEV = "c35c2da2-52df-4e51-95f4-adcaf15fb7a4"  # Mexicali Org, in dev

DEFAULTS = {
    "ca-lyra-dev": Defaults(
        template="az://projects/EXE/templates/condesa/2026-12-17c",
        organization_id=MEXICALI_ORG_DEV,
        users={"ana@example.com": "admin"},
    ),
}


def deployment() -> str | None:
    return os.environ.get(OVERRIDE_ENV_VAR) or os.environ.get(APP_ENV_VAR)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s defaults %(levelname)s %(message)s"
    )
    for noisy in ("azure", "urllib3", "fsspec", "adlfs"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    name = deployment()
    defaults = DEFAULTS.get(name or "")
    if defaults is None:
        logger.info("no default projects for %r", name)
        return 0
    # Tree coverage and pandana use worker processes: forked, as in the worker.
    if sys.platform != "win32":
        multiprocessing.set_start_method("fork", force=True)
    try:
        from reimagina_test_port.catalogs import templates
        from reimagina_test_port.ingestion import default_projects

        template = templates.read_template(defaults.template)
        logger.info("%s: template %s %s", name, template.name, template.version)
        steps = default_projects.ensure(
            template,
            organization_id=defaults.organization_id,
            users=defaults.users,
            apply=True,
        )
    except Exception:
        logger.warning("default projects not brought up to date", exc_info=True)
        return 0
    report = default_projects.summary(steps)
    problems = [
        s
        for s in steps
        if s.status in (default_projects.FAILED, default_projects.BLOCKED)
    ]
    if problems:
        logger.warning("default projects need attention:\n%s", report)
    else:
        logger.info("default projects up to date:\n%s", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
