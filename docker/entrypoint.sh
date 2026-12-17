#!/bin/sh
# In Container Apps lyra.toml arrives as a secret env var; Lyra reads it from
# /lyra_data/config. Compose mounts the file instead and leaves LYRA_TOML unset.
set -e
if [ -n "$LYRA_TOML" ]; then
  printf '%s' "$LYRA_TOML" > /lyra_data/config/lyra.toml
fi
unset LYRA_TOML
# A worker brings its deployment's default projects up to date in the background
# (reimagina_test_port/defaults.py: only where CONTAINER_APP_NAME has some). It
# never stops the worker; its log lines start with "defaults".
case "$*" in
  *worker_launcher*) python -m reimagina_test_port.defaults & ;;
esac
exec "$@"
