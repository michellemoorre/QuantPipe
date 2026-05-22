#!/usr/bin/env bash
set -euo pipefail

uv lock
git diff -- uv.lock
