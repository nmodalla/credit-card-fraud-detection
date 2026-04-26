#!/bin/bash

# Deployment script for Credit Card Fraud Detection

set -e

# Configuration
PROJECT_NAME="credit-card-fraud-detection"
DOCKER_REGISTRY="nmodalla"
VERSION=${1:-latest}
ENVIRONMENT=${2:-staging}

echo "🚀 Deploying $PROJECT_NAME version $VERSION to $ENVIRONMENT..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Helper functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check if Docker is installed
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed"
        exit 1
    fi
    
    # Check if Docker Compose is installed
    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose is not installed"
        exit 1
    fi
    
    # Check if kubectl is installed (for Kubernetes deployment)
    if command -v kubectl &> /dev/null; then
        log_info "kubectl is available"
        KUBERNETES_AVAILABLE=true
    else
        log_warn "kubectl is not available, skipping Kubernetes deployment"
        KUBERNETES_AVAILABLE=false
    fi
    
    log_info "Prerequisites check completed"
}

# Build Docker images
build_images() {
    log_info "Building Docker images..."
    
    # Build main application image
    docker build -t $DOCKER_REGISTRY/$PROJECT_NAME:$VERSION .
    docker tag $DOCKER_REGISTRY/$PROJECT_NAME:$VERSION $DOCKER_REGISTRY/$PROJECT_NAME:latest
    
    log_info "Docker images built successfully"
}

# Push images to registry
push_images() {
    log_info "Pushing Docker images to registry..."
    
    docker push $DOCKER_REGISTRY/$PROJECT_NAME:$VERSION
    docker push $DOCKER_REGISTRY/$PROJECT_NAME:latest
    
    log_info "Docker images pushed successfully"
}

# Deploy to Docker Compose
deploy_docker_compose() {
    log_info "Deploying to Docker Compose..."
    
    # Set environment variables
    export VERSION=$VERSION
    export ENVIRONMENT=$ENVIRONMENT
    
    # Create environment-specific compose file
    if [ "$ENVIRONMENT" = "production" ]; then
        COMPOSE_FILE="docker-compose.prod.yml"
    else
        COMPOSE_FILE="docker-compose.yml"
    fi
    
    # Run database migrations
    log_info "Running database migrations..."
    docker-compose -f $COMPOSE_FILE run --rm fraud-detection-api python -c "
import sys
sys.path.append('/app/src')
from deployment.database import run_migrations
run_migrations()
"
    
    # Deploy services
    log_info "Starting services..."
    docker-compose -f $COMPOSE_FILE up -d
    
    # Wait for services to be healthy
    log_info "Waiting for services to be healthy..."
    sleep 30
    
    # Check service health
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        log_info "Services are healthy"
    else
        log_error "Services are not healthy"
        docker-compose -f $COMPOSE_FILE logs
        exit 1
    fi
    
    log_info "Docker Compose deployment completed"
}

# Deploy to Kubernetes
deploy_kubernetes() {
    if [ "$KUBERNETES_AVAILABLE" = false ]; then
        log_warn "Skipping Kubernetes deployment"
        return
    fi
    
    log_info "Deploying to Kubernetes..."
    
    # Create namespace if it doesn't exist
    kubectl create namespace $PROJECT_NAME --dry-run=client -o yaml | kubectl apply -f -
    
    # Apply secrets
    log_info "Applying secrets..."
    kubectl apply -f deployment/kubernetes/secrets.yaml -n $PROJECT_NAME
    
    # Apply configmaps
    log_info "Applying configmaps..."
    kubectl apply -f deployment/kubernetes/configmap.yaml -n $PROJECT_NAME
    
    # Apply deployments
    log_info "Applying deployments..."
    envsubst < deployment/kubernetes/deployment.yaml | kubectl apply -f - -n $PROJECT_NAME
    
    # Apply services
    log_info "Applying services..."
    kubectl apply -f deployment/kubernetes/service.yaml -n $PROJECT_NAME
    
    # Apply ingress
    log_info "Applying ingress..."
    kubectl apply -f deployment/kubernetes/ingress.yaml -n $PROJECT_NAME
    
    # Wait for deployment to be ready
    log_info "Waiting for deployment to be ready..."
    kubectl rollout status deployment/$PROJECT_NAME -n $PROJECT_NAME --timeout=300s
    
    log_info "Kubernetes deployment completed"
}

# Run smoke tests
run_smoke_tests() {
    log_info "Running smoke tests..."
    
    # Test API health endpoint
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        log_info "✅ Health check passed"
    else
        log_error "❌ Health check failed"
        exit 1
    fi
    
    # Test prediction endpoint
    test_payload='{
        "V1": -1.3598071336738,
        "V2": -0.0727811333096993,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387787327273,
        "V7": 0.239598554061257,
        "V8": 0.0986978912627092,
        "V9": 0.363786969708972,
        "V10": 0.0907941729780636,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": 0.991212923278322,
        "V14": 0.212233670274492,
        "V15": 0.069308316207807,
        "V16": -0.377512087234805,
        "V17": -0.523880122441455,
        "V18": 0.0387803032936441,
        "V19": 0.610894938208071,
        "V20": 0.0402922269280166,
        "V21": -0.0254156344258146,
        "V22": 0.0449648216774088,
        "V23": 0.118750149401646,
        "V24": -0.0165397084005966,
        "V25": 0.428315607157386,
        "V26": 0.173426355968384,
        "V27": -0.119203441718261,
        "V28": 0.0510447891889089,
        "Amount": 149.62
    }'
    
    if curl -f -X POST \
           -H "Content-Type: application/json" \
           -d "$test_payload" \
           http://localhost:8000/predict > /dev/null 2>&1; then
        log_info "✅ Prediction endpoint test passed"
    else
        log_error "❌ Prediction endpoint test failed"
        exit 1
    fi
    
    log_info "Smoke tests completed successfully"
}

# Rollback function
rollback() {
    log_warn "Rolling back deployment..."
    
    if [ "$ENVIRONMENT" = "production" ]; then
        COMPOSE_FILE="docker-compose.prod.yml"
    else
        COMPOSE_FILE="docker-compose.yml"
    fi
    
    # Get previous version (you might want to store this somewhere)
    PREVIOUS_VERSION=$(docker images --format "table {{.Repository}}:{{.Tag}}" | grep $PROJECT_NAME | tail -2 | head -1 | cut -d: -f2)
    
    if [ -n "$PREVIOUS_VERSION" ]; then
        log_info "Rolling back to version $PREVIOUS_VERSION"
        export VERSION=$PREVIOUS_VERSION
        docker-compose -f $COMPOSE_FILE up -d
        run_smoke_tests
        log_info "Rollback completed successfully"
    else
        log_error "No previous version found for rollback"
        exit 1
    fi
}

# Cleanup function
cleanup() {
    log_info "Cleaning up..."
    
    # Remove unused Docker images
    docker image prune -f
    
    # Remove unused volumes (be careful with this in production)
    if [ "$ENVIRONMENT" != "production" ]; then
        docker volume prune -f
    fi
    
    log_info "Cleanup completed"
}

# Main deployment flow
main() {
    log_info "Starting deployment process..."
    
    # Parse command line arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --rollback)
                rollback
                exit 0
                ;;
            --cleanup)
                cleanup
                exit 0
                ;;
            --skip-build)
                SKIP_BUILD=true
                shift
                ;;
            --skip-push)
                SKIP_PUSH=true
                shift
                ;;
            --skip-tests)
                SKIP_TESTS=true
                shift
                ;;
            *)
                shift
                ;;
        esac
    done
    
    # Run deployment steps
    check_prerequisites
    
    if [ "$SKIP_BUILD" != true ]; then
        build_images
    fi
    
    if [ "$SKIP_PUSH" != true ]; then
        push_images
    fi
    
    # Choose deployment method
    if [ "$KUBERNETES_AVAILABLE" = true ] && [ "$ENVIRONMENT" = "production" ]; then
        deploy_kubernetes
    else
        deploy_docker_compose
    fi
    
    if [ "$SKIP_TESTS" != true ]; then
        run_smoke_tests
    fi
    
    # Display deployment information
    log_info "Deployment completed successfully!"
    log_info "Environment: $ENVIRONMENT"
    log_info "Version: $VERSION"
    log_info "API URL: http://localhost:8000"
    log_info "Health Check: http://localhost:8000/health"
    log_info "Documentation: http://localhost:8000/docs"
    
    if [ "$ENVIRONMENT" = "production" ]; then
        log_warn "🔥 PRODUCTION DEPLOYMENT - Monitor closely!"
    fi
}

# Handle script interruption
trap 'log_error "Deployment interrupted"; exit 1' INT TERM

# Run main function
main "$@"
