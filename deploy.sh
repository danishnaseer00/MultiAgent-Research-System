#!/usr/bin/env bash
set -euo pipefail

echo "=== Multi-Agent Research System — Deployment ==="

if [ ! -f .env.prod ]; then
  echo "ERROR: .env.prod not found."
  echo "Copy .env.prod.template to .env.prod and fill in your secrets:"
  echo "  cp .env.prod.template .env.prod"
  exit 1
fi

echo "1. Building and starting containers..."
docker compose -f docker-compose.prod.yml up --build -d

echo "2. Waiting for health check..."
for i in $(seq 1 12); do
  if curl -sf http://localhost:8000/health > /dev/null 2>&1; then
    echo "   Backend is healthy!"
    break
  fi
  echo "   Waiting... ($i/12)"
  sleep 5
done

echo ""
echo "=== Deployment complete ==="
echo "Backend:   http://$(curl -s ifconfig.me):8000"
echo "Health:    http://$(curl -s ifconfig.me):8000/health"
echo ""
echo "Set CORS_ORIGINS in .env.prod to your Vercel frontend URL."
