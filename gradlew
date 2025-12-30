#!/usr/bin/env sh
# Minimal gradlew placeholder for IDE import; Android Studio will manage wrapper download.
DIR="$(cd "$(dirname "$0")" && pwd)"
exec gradle -p "$DIR" "$@"
