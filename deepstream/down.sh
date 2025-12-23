#!/bin/bash
set -e  # dừng ngay nếu có lỗi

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

# Folder ENV (default: BASE_DIR/env)
ENV_DIR=${ENV_DIR:-"$BASE_DIR/env"}

# Folder ứng dụng (default: BASE_DIR/eme-ai)
# APP_DIR=${APP_DIR:-"$BASE_DIR/eme-ai"}
APP_DIR=$PROJECT_PATH

echo "=== Using ENV_DIR: $ENV_DIR ==="
echo "=== Using APP_DIR: $APP_DIR ==="

echo "=== Down Triton ==="
cd "$APP_DIR/triton" || exit 1
docker compose --env-file "$ENV_DIR/.env.triton" down

echo "=== Down Kafka ==="
cd "$APP_DIR/build" || exit 1
docker compose -f docker-compose.kafka.yml --env-file "$ENV_DIR/.env.kafka" down

echo "=== Down DeepStream Pipeline ==="
cd "$APP_DIR/build" || exit 1
docker compose -f docker-compose.ds.new-pipeline.yml --env-file "$ENV_DIR/.env.ds" down

echo "=== DONE ==="
