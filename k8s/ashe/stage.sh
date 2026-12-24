#!/usr/bin/env bash
# Copy the code and the GAT input arrays onto the ASHE PVC through the staging pod.
# Pods can't reach GitHub or PyPI, so everything the job runs has to arrive this way.
#
#   oc apply -f k8s/ashe/pvc.yml
#   oc apply -f k8s/ashe/staging-pod.yml
#   oc wait --for=condition=Ready pod/cleangat-staging --timeout=300s
#   k8s/ashe/stage.sh data/gat_inputs_mf1_subclass_reduced
#   oc delete pod cleangat-staging --wait=true     # ReadWriteOnce, and the 8Gi cap
#
# A second argument names the folder the arrays land in under /workspace/data,
# for a graph other than the first: stage.sh data/gat_inputs_merged_duplicates inputs_merged
set -euo pipefail

INPUTS_DIR=${1:?usage: stage.sh <gat inputs dir> [folder on the PVC, default inputs]}
DEST=/workspace/data/${2:-inputs}
POD=${POD:-cleangat-staging}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

oc exec "$POD" -- mkdir -p /workspace/data/cleangat "$DEST"

# COPYFILE_DISABLE stops macOS tar from adding ._* AppleDouble files.
COPYFILE_DISABLE=1 tar --no-xattrs --exclude=__pycache__ -cf - -C "$ROOT" src |
  oc exec -i "$POD" -- tar -xf - -C /workspace/data/cleangat

# Pods have no git, so record what was staged. It lands in every run's
# config.json and every activation manifest, and it is the only way to catch
# a PVC copy that has fallen behind the repository.
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
git -C "$ROOT" diff --quiet || COMMIT="$COMMIT-dirty"
echo "$COMMIT" | oc exec -i "$POD" -- sh -c 'cat > /workspace/data/cleangat/COMMIT'
echo "staged code at $COMMIT"

# Only what the jobs read. nodes.tsv is hashed into the activation manifest, so
# the labeling work can tell which graph it came from; it, categories.json and
# edge_types.json also hold the names that label rules refer to, for scoring.
for file in text_embeddings.npy node_categories.npy edges.npz nodes.tsv categories.json edge_types.json; do
  oc cp "$INPUTS_DIR/$file" "$POD:$DEST/$file"
done

oc exec "$POD" -- ls -lh "$DEST" /workspace/data/cleangat/src/cleangat
