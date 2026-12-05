#!/usr/bin/env bash
# Build the private Kaggle dataset containing the AutoWSP source tarball.
#
#   ./kaggle/build_dataset.sh
#
# Produces:
#   dist/autowsp-src.tar.gz      git-archive of HEAD (tracked files only)
#   kaggle/dataset/              upload dir: tarball + dataset-metadata.json
#
# Then (after editing YOUR_KAGGLE_USERNAME in the metadata):
#   kaggle datasets create -p kaggle/dataset
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p dist kaggle/dataset
git archive --format=tar.gz --prefix=autowsp-src/ -o dist/autowsp-src.tar.gz HEAD
cp dist/autowsp-src.tar.gz kaggle/dataset/
cp kaggle/dataset-metadata.json kaggle/dataset/

echo "wrote dist/autowsp-src.tar.gz"
echo "upload dir: kaggle/dataset/"
echo
echo "Next: edit YOUR_KAGGLE_USERNAME in kaggle/dataset/dataset-metadata.json"
echo "and kaggle/kernel-metadata.json, then:"
echo "  kaggle datasets create -p kaggle/dataset"
echo "  kaggle kernels push -p kaggle"
