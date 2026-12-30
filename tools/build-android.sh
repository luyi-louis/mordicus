#!/usr/bin/env bash
# formulaire-prepa — content from the LaTeX sheets, page check, Android package, copy to Downloads, and installation when a serial is given.
# Usage: tools/build-android.sh [<serial of the phone>]; first time on a computer: GRADLE_FLAGS= tools/build-android.sh, for Gradle to fetch what it needs.     SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SHEETS="${FORMULAIRE_SHEETS:-sheets}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}" ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
# the author's own copy to the downloads folder; without it the package stays where Gradle writes it
helper="${LABTOOLS_DELIVERY_HELPER:-../../loc_98_tools/chaine-empaquetage/packaging/livrer-telechargements.sh}"
if [ -f "$helper" ]; then source "$helper"; else livrer_telechargements() { LIVRE="$1"; }; fi
python3 -B tools/build_content.py "$SHEETS" ${FORMULAIRE_DRAFT:+--draft}
# two browsers at a time, never more
(node tests/check-page.cjs --only use && node tests/check-learning.cjs --part versions && node tests/check-learning.cjs --part contest && node tests/check-learning.cjs --part graphs && node tests/check-learning.cjs --part memory && node tests/check-page.cjs --only screens --part 1/2) & use=$!; (node tests/check-opening.cjs && node tests/check-pictures.cjs && node tests/check-page.cjs --only reader && node tests/check-learning.cjs --part series && node tests/check-page.cjs --only screens --part 2/2) & page=$!
(cd android && ./gradlew ${GRADLE_FLAGS---offline} -q -Dorg.gradle.daemon.idletimeout=600000 :app:assembleDebug :app:lintDebug)
wait "$page"; wait "$use"
version="$(sed -n 's/.*versionName = "\(.*\)".*/\1/p' android/app/build.gradle.kts)"; apk="android/app/build/outputs/apk/debug/mordicus-$version-debug.apk"
if "$ANDROID_HOME"/build-tools/36.0.0/aapt2 dump badging "$apk" | grep -q uses-permission; then echo "The package asks for a permission: refused." >&2; exit 1; fi
livrer_telechargements "$apk"; echo "Delivered: $LIVRE"
if [ $# -gt 0 ]; then adb -s "$1" install -r "$apk"; fi
