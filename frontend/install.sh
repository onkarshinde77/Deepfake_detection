#!/bin/bash
export HOME=/home/meow
export PATH=/tmp/node-v20.15.0-linux-x64/bin:/usr/bin:/bin:$PATH

cd /mnt/f/Projects/Deepfake_detection/frontend

echo "=== npm install --ignore-scripts ==="
npm install --ignore-scripts

echo "=== Installing esbuild binary ==="
node node_modules/@esbuild/linux-x64/bin/esbuild --version 2>/dev/null || \
  node node_modules/esbuild/install.js 2>/dev/null || \
  echo "esbuild install attempted"

echo "=== Running vite postinstall if needed ==="
node -e "try{require('./node_modules/vite')}catch(e){}" 2>/dev/null

echo "=== DONE ==="
node --version
npm --version
