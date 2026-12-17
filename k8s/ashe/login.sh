#!/usr/bin/env bash
# Refresh the ASHE session, only when it has actually expired.
#
# ASHE logins go through CILogon and UNC SSO, so the browser step can't be
# automated away: no script can hold your SSO session. What it can do is skip
# the console navigation and the copy-paste. `oc login --web` opens the
# browser straight at the OAuth flow and writes the token to ~/.kube/config
# itself, so the token never passes through the clipboard or a shell argument.
#
# Already logged in: does nothing. Expired: one browser round trip.
#
#   k8s/ashe/login.sh && oc get pods
#
# For anything that needs the raw token (curl against the API), read it from
# the config with `oc whoami -t` rather than keeping a second copy. Treat
# ~/.kube/config as a secret either way; the token is in it regardless.
set -euo pipefail

SERVER=${ASHE_API_SERVER:-https://api.ashe-k8s.renci.unc.edu:6443}
PROJECT=${ASHE_PROJECT:-bizon}

if oc whoami >/dev/null 2>&1 && [ "$(oc whoami --show-server 2>/dev/null)" = "$SERVER" ]; then
  echo "Already logged in to $SERVER as $(oc whoami)"
else
  # A dropped VPN looks like a DNS failure, which is a confusing way to find out.
  if ! host "${SERVER#https://}" >/dev/null 2>&1; then
    host_only=${SERVER#https://}
    echo "Can't resolve ${host_only%%:*}. Connect the UNC VPN with the RENCI group first." >&2
    exit 1
  fi
  echo "Session expired. Opening a browser for CILogon / UNC SSO..."
  oc login --web --server="$SERVER"
fi

oc project "$PROJECT" >/dev/null
echo "Project: $(oc project -q)"
