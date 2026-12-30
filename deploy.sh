#!/usr/bin/env bash
# ==============================================================================
# Deployment script for daliBenJDotCom on VPS
# ==============================================================================

set -euo pipefail

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 1. Resolve project directory (where this script resides)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
log_info "Working directory: $SCRIPT_DIR"

# 2. Determine Docker Compose command (support both 'docker compose' and 'docker-compose')
if docker compose version >/dev/null 2>&1; then
    COMPOSE_CMD="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE_CMD="docker-compose"
else
    log_error "Neither 'docker compose' nor 'docker-compose' found. Please install Docker Compose."
    exit 1
fi
log_info "Using compose tool: $COMPOSE_CMD"

# 3. Pull latest changes from GitHub
log_info "Pulling latest changes from git repository..."
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "main")"
log_info "Current branch: $CURRENT_BRANCH"
git fetch origin "$CURRENT_BRANCH"
git pull origin "$CURRENT_BRANCH"
log_success "Git repository updated successfully."

# 4. Check secret.env file
if [ ! -f "secret.env" ]; then
    log_warn "secret.env file not found in $SCRIPT_DIR! Make sure to create/upload it."
else
    log_info "Found secret.env."
    if ! grep -q "TAVILY_API_KEY" secret.env; then
        log_warn "TAVILY_API_KEY is not defined in secret.env! Please add it so Tavily search works."
    fi
fi

# 5. Build Docker images with latest dependencies and code
log_info "Building updated Docker images..."
$COMPOSE_CMD build web nginx
log_success "Docker images built."

# 6. Apply database migrations
log_info "Applying database migrations..."
$COMPOSE_CMD run --rm web python manage.py migrate --noinput
log_success "Database migrations applied."

# 6b. One-ITU Intelligence Gateway (ask-itu/): a separate compose project.
#     It starts before step 7 because the nginx container joins its network `one_itu_net`
#     (declared in docker-compose.override.yml on the server).
#     Its settings and its LLM key are in a file outside the repository, so that the Django
#     container, which mounts the repository, cannot read them.
#     A failure here does not stop the deployment of the main site.
if [ -f "ask-itu/docker-compose.yml" ]; then
    if [ ! -f "ask-itu/data/corpus.db" ]; then
        log_warn "ask-itu/data/corpus.db is missing (it is not in git). Skipping the One-ITU gateway."
    else
        ONE_ITU_ENV_FILE="${ONE_ITU_ENV_FILE:-$HOME/one-itu.env}"
        ONE_ITU_ARGS=()
        if [ -f "$ONE_ITU_ENV_FILE" ]; then
            ONE_ITU_ARGS=(--env-file "$ONE_ITU_ENV_FILE")
        else
            log_warn "$ONE_ITU_ENV_FILE not found: the One-ITU page will only play recorded answers."
        fi
        log_info "Building and starting the One-ITU gateway..."
        if (cd ask-itu && $COMPOSE_CMD "${ONE_ITU_ARGS[@]}" up -d --build); then
            log_success "One-ITU gateway started."
        else
            log_error "The One-ITU gateway did not start. The main site deployment continues."
        fi
    fi
fi

# 7. Start/Restart services in detached mode
log_info "Recreating and restarting containers..."
$COMPOSE_CMD up -d --remove-orphans
log_success "Containers started."

# 8. Clean up unused/dangling Docker images to free up VPS disk space
log_info "Pruning dangling Docker images to preserve disk space..."
docker image prune -f >/dev/null 2>&1 || true

# 9. Verify running containers
echo ""
log_info "Current running containers:"
$COMPOSE_CMD ps
if [ -f "ask-itu/docker-compose.yml" ]; then
    (cd ask-itu && $COMPOSE_CMD ps) || true
fi

echo ""
log_success "Deployment completed successfully!"
