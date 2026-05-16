#!/usr/bin/env bash
set -euo pipefail

cd /home/zq/cad_1

echo "[1/8] Cleaning stale Git lock if present..."
if [ -f .git/index.lock ] && ! pgrep -x git >/dev/null 2>&1; then
  rm -f .git/index.lock
fi

echo "[2/8] Configuring Git identity..."
git config user.name "verliee"
git config user.email "138956710+verliee@users.noreply.github.com"

echo "[3/8] Ensuring Git LFS is installed..."
if ! command -v git-lfs >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y git-lfs
fi
git lfs install

echo "[4/8] Writing ignore and LFS rules..."
cat > .gitignore <<'EOF'
__pycache__/
*.py[cod]
*$py.class
.ipynb_checkpoints/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.DS_Store
Thumbs.db
EOF

cat > .gitattributes <<'EOF'
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
*.ckpt filter=lfs diff=lfs merge=lfs -text
*.step filter=lfs diff=lfs merge=lfs -text
*.stp filter=lfs diff=lfs merge=lfs -text
*.FCStd filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
*.jpg filter=lfs diff=lfs merge=lfs -text
*.jpeg filter=lfs diff=lfs merge=lfs -text
*.zip filter=lfs diff=lfs merge=lfs -text
EOF

echo "[5/8] Staging all project files..."
git add .

echo "[6/8] Creating initial commit if needed..."
if git diff --cached --quiet; then
  echo "Nothing staged; repository may already be committed."
else
  git commit -m "Initial commit"
fi

echo "[7/8] Preparing GitHub remote..."
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "https://github.com/verliee/cad_1.git"
else
  git remote set-url origin "https://github.com/verliee/cad_1.git"
fi

echo "[8/8] Pushing to GitHub..."
echo
echo "If this fails with 'Repository not found', create an empty repo named cad_1 at:"
echo "  https://github.com/new"
echo "Owner: verliee"
echo "Repository name: cad_1"
echo "Do NOT initialize it with README/.gitignore/license."
echo
git push -u origin main

echo
echo "Done: https://github.com/verliee/cad_1"
