"""All tests are isolated from service and network connections.

Tests marked ``postgis`` may connect, and only to ``REIMAGINA_TEST_DSN``; those marked
``azurite``, only to ``REIMAGINA_TEST_AZURITE`` (the Azure Storage emulator).
"""

import socket

import pytest


@pytest.fixture(autouse=True)
def no_services(request, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "External service access is forbidden; mock the acquisition boundary"
        )

    allowed = request.node.get_closest_marker(
        "postgis"
    ) or request.node.get_closest_marker("azurite")
    if allowed is None:
        for name in ("connect", "connect_ex", "sendto"):
            monkeypatch.setattr(socket.socket, name, forbidden)
        for name in ("create_connection", "getaddrinfo"):
            monkeypatch.setattr(socket, name, forbidden)
    # Lyra's LocalRunner keeps its results in ./.lyra: one store per test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REIMAGINA_SNAPSHOT_ROOT", raising=False)
    monkeypatch.delenv("REIMAGINA_POSTGRES_DSN", raising=False)
