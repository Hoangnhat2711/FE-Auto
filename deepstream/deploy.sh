#!/bin/bash
set -e  # stop immediately on error
# Lấy tham số path
PROJECT_PATH="$1"

if [ -z "$PROJECT_PATH" ]; then
  echo "❌ Usage: ./deploy.sh <path-to-eme-ai-repo>"
  exit 1
fi

if [ ! -d "$PROJECT_PATH" ]; then
  echo "❌ Path not found: $PROJECT_PATH"
  exit 1
fi

echo "✅ Deploy project at: $PROJECT_PATH"

BASE_DIR=$(cd "$(dirname "$0")"; pwd)

# 1) Folder ENV (mặc định: BASE_DIR/env)
ENV_DIR=${ENV_DIR:-"$BASE_DIR/env"}

# 2) Folder ứng dụng (mặc định: BASE_DIR/eme-ai)
# APP_DIR=${APP_DIR:-"$BASE_DIR/eme-ai"}
APP_DIR=$PROJECT_PATH

echo "=== Using ENV_DIR: $ENV_DIR ==="
echo "=== Using APP_DIR: $APP_DIR ==="

echo "============================== Deploy Triton =============================================="
cd "$APP_DIR/triton" || exit 1
source "$ENV_DIR/.env.triton"
: "${TRITON_IMAGE:?Missing TRITON_IMAGE}"
docker build -t "$TRITON_IMAGE" -f 5090.Dockerfile .
docker compose --env-file "$ENV_DIR/.env.triton" up -d --build


echo "============================== Deploy Kafka ==============================================="
cd "$APP_DIR/build" || exit 1
docker compose -f docker-compose.kafka.yml --env-file "$ENV_DIR/.env.kafka" up -d --build


echo "============================== Deploy DeepStream Pipeline ================================="
cd "$APP_DIR" || exit 1
pwd
source "$ENV_DIR/.env.ds"
: "${DS_IMAGE:?Missing DS_IMAGE}"
docker build -t "$DS_IMAGE" -f build/ds5090.Dockerfile .
cd "$APP_DIR/build" || exit 1
docker compose -f docker-compose.ds.new-pipeline.yml --env-file "$ENV_DIR/.env.ds" up -d --build

# echo "============================== Deploy Auto Monitor ======================================="
# cd $BASE_DIR
# docker compose -f auto_docker_compose.yaml up -d --build 

echo "=== DONE ==="
