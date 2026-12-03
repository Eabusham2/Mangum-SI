#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-unsigned}"
case "$MODE" in
  simulator|unsigned|signed) ;;
  *) echo "Usage: $0 [simulator|unsigned|signed]" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT="$REPO_ROOT/mobile/ios/OmniCompanion.xcodeproj"
SCHEME="OmniCompanion"
RELEASE_DIR="$REPO_ROOT/release/mobile"
VERSION="$(node -p "require('$REPO_ROOT/package.json').version")"
TASK_TEMP="$(mktemp -d "${TMPDIR:-/tmp}/omni-ios-package.XXXXXX")"
trap 'rm -rf "$TASK_TEMP"' EXIT
mkdir -p "$RELEASE_DIR"

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"

if [[ "$MODE" == "simulator" ]]; then
  xcodebuild \
    -project "$PROJECT" \
    -scheme "$SCHEME" \
    -configuration Release \
    -destination "generic/platform=iOS Simulator" \
    -derivedDataPath "$TASK_TEMP/DerivedData" \
    CODE_SIGNING_ALLOWED=NO \
    build
  APP="$TASK_TEMP/DerivedData/Build/Products/Release-iphonesimulator/Omni AGI Companion.app"
  ARTIFACT="$RELEASE_DIR/Omni-AGI-Companion-${VERSION}-iOS-Simulator.zip"
  test -d "$APP"
  ditto -c -k --sequesterRsrc --keepParent "$APP" "$ARTIFACT"
else
  ARCHIVE="$TASK_TEMP/OmniCompanion.xcarchive"
  BUILD_ARGUMENTS=(
    -project "$PROJECT"
    -scheme "$SCHEME"
    -configuration Release
    -destination "generic/platform=iOS"
    -archivePath "$ARCHIVE"
  )
  if [[ "$MODE" == "signed" ]]; then
    : "${OMNI_IOS_TEAM_ID:?Set OMNI_IOS_TEAM_ID to your Apple Developer team identifier.}"
    BUILD_ARGUMENTS+=(DEVELOPMENT_TEAM="$OMNI_IOS_TEAM_ID")
    if [[ -n "${OMNI_IOS_PROVISIONING_PROFILE:-}" || -n "${OMNI_IOS_BROADCAST_PROVISIONING_PROFILE:-}" ]]; then
      : "${OMNI_IOS_PROVISIONING_PROFILE:?Set the companion provisioning profile for manual signing.}"
      : "${OMNI_IOS_BROADCAST_PROVISIONING_PROFILE:?Set the broadcast extension provisioning profile for manual signing.}"
      BUILD_ARGUMENTS+=(CODE_SIGN_STYLE=Manual OMNI_IOS_PROVISIONING_PROFILE="$OMNI_IOS_PROVISIONING_PROFILE"
        OMNI_IOS_BROADCAST_PROVISIONING_PROFILE="$OMNI_IOS_BROADCAST_PROVISIONING_PROFILE")
    else
      BUILD_ARGUMENTS+=(CODE_SIGN_STYLE=Automatic)
    fi
    if [[ -n "${OMNI_IOS_SIGNING_IDENTITY:-}" ]]; then
      BUILD_ARGUMENTS+=(CODE_SIGN_IDENTITY="$OMNI_IOS_SIGNING_IDENTITY")
    fi
    if [[ -n "${OMNI_IOS_BUNDLE_ID:-}" ]]; then
      BUILD_ARGUMENTS+=(OMNI_IOS_BUNDLE_ID="$OMNI_IOS_BUNDLE_ID")
    fi
    if [[ "${OMNI_IOS_ALLOW_PROVISIONING_UPDATES:-0}" == "1" ]]; then
      BUILD_ARGUMENTS+=(-allowProvisioningUpdates)
    fi
  else
    BUILD_ARGUMENTS+=(CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO)
  fi
  xcodebuild "${BUILD_ARGUMENTS[@]}" archive
  APP="$ARCHIVE/Products/Applications/Omni AGI Companion.app"
  test -d "$APP"
  STAGED_APP="$TASK_TEMP/Payload/Omni AGI Companion.app"
  mkdir -p "$TASK_TEMP/Payload"
  ditto "$APP" "$STAGED_APP"
  if [[ "$MODE" == "signed" ]]; then
    codesign --verify --deep --strict "$STAGED_APP"
    codesign --display --xml --entitlements - "$STAGED_APP" > "$TASK_TEMP/host-entitlements.plist"
    codesign --display --xml --entitlements - "$STAGED_APP/PlugIns/OmniScreenBroadcast.appex" > "$TASK_TEMP/broadcast-entitlements.plist"
  fi
  SUFFIX=$([[ "$MODE" == "signed" ]] && echo signed || echo unsigned)
  ARTIFACT="$RELEASE_DIR/Omni-AGI-Companion-${VERSION}-iOS-${SUFFIX}.ipa"
  STAGED_IPA="$TASK_TEMP/$(basename "$ARTIFACT")"
  (cd "$TASK_TEMP" && /usr/bin/zip -qry "$STAGED_IPA" Payload)
  if [[ "$MODE" == "signed" ]]; then
    python3 -I "$REPO_ROOT/scripts/checks/inspect-ios-broadcast.py" "$STAGED_IPA" \
      --signed-team "$OMNI_IOS_TEAM_ID" --host-entitlements "$TASK_TEMP/host-entitlements.plist" \
      --extension-entitlements "$TASK_TEMP/broadcast-entitlements.plist"
  else
    python3 -I "$REPO_ROOT/scripts/checks/inspect-ios-broadcast.py" "$STAGED_IPA"
  fi
fi

node "$REPO_ROOT/scripts/checks/verify-packaged-compliance.mjs" \
  --repo-root "$REPO_ROOT" \
  --platform ios \
  --artifact "${STAGED_IPA:-$ARTIFACT}"
if [[ -n "${STAGED_IPA:-}" ]]; then
  mv -- "$STAGED_IPA" "$ARTIFACT"
fi
shasum -a 256 "$ARTIFACT"
echo "Created $ARTIFACT"
