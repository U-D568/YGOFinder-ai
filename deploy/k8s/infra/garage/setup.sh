#!/usr/bin/env bash
# Run once after `helm install garage`: creates the bucket and the key, makes the bucket
# public on the web endpoint, and saves the key as the Secret the apps read.
# Safe to run again.
#
#   bash setup.sh [bucket] [key] [app namespace]
set -euo pipefail

BUCKET=${1:-card-images}
KEY=${2:-ygofinder}
APP_NAMESPACE=${3:-ygofinder}

garage() { kubectl -n garage exec garage-0 -c garage -- /garage "$@" 2>/dev/null; }

garage bucket info "$BUCKET" >/dev/null || garage bucket create "$BUCKET"
garage key info "$KEY" >/dev/null || garage key create "$KEY"
garage bucket allow --read --write --owner "$BUCKET" --key "$KEY" >/dev/null
garage bucket website --allow "$BUCKET" >/dev/null

info=$(garage key info --show-secret "$KEY")
key_id=$(awk '/^Key ID:/ {print $3}' <<<"$info")
secret=$(awk '/^Secret key:/ {print $3}' <<<"$info")
if [[ -z $key_id || -z $secret ]]; then
  echo "could not read the key $KEY" >&2
  exit 1
fi

# Secrets are namespaced: the apps can only read one in their own namespace
kubectl create namespace "$APP_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl -n "$APP_NAMESPACE" create secret generic garage-credentials \
  --from-literal=AWS_ACCESS_KEY_ID="$key_id" \
  --from-literal=AWS_SECRET_ACCESS_KEY="$secret" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

echo "bucket $BUCKET: public on the web endpoint, key $KEY saved in $APP_NAMESPACE/garage-credentials"
