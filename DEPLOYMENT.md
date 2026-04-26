# Credit Card Fraud Detection - CI/CD Deployment Guide

This comprehensive guide covers the complete CI/CD pipeline and deployment process for the Credit Card Fraud Detection system.

## 🚀 Overview

The deployment pipeline includes:
- **Automated Testing**: Unit tests, integration tests, and security scanning
- **Docker Containerization**: Multi-stage builds for production
- **CI/CD Pipeline**: GitHub Actions for automated deployment
- **Monitoring**: Prometheus + Grafana for observability
- **Infrastructure**: Docker Compose and Kubernetes support

## 📋 Prerequisites

### Development Environment
```bash
# Install required tools
brew install docker docker-compose kubectl helm
pip install pytest pytest-cov black flake8 mypy bandit safety

# Clone the repository
git clone https://github.com/nmodalla/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### Production Environment
- Docker Hub account with push permissions
- Kubernetes cluster (EKS, GKE, or AKS)
- Ingress controller (nginx-ingress or similar)
- SSL certificates (Let's Encrypt recommended)

## 🐳 Docker Deployment

### Local Development
```bash
# Build and run locally
docker-compose up -d

# View logs
docker-compose logs -f fraud-detection-api

# Stop services
docker-compose down
```

### Production Deployment
```bash
# Deploy to production
./deployment/deploy.sh production

# Deploy to staging
./deployment/deploy.sh staging

# Rollback deployment
./deployment/deploy.sh --rollback
```

## ☸️ Kubernetes Deployment

### Quick Start
```bash
# Create namespace
kubectl create namespace credit-card-fraud-detection

# Deploy all services
kubectl apply -f deployment/kubernetes/ -n credit-card-fraud-detection

# Check deployment status
kubectl get pods -n credit-card-fraud-detection

# Port forward for testing
kubectl port-forward svc/fraud-detection-api 8000:80 -n credit-card-fraud-detection
```

### Advanced Configuration
```bash
# Configure secrets
kubectl create secret generic fraud-detection-secrets \
  --from-literal=database-url="postgresql://user:pass@postgres:5432/db" \
  --from-literal=redis-url="redis://redis:6379/0" \
  -n credit-card-fraud-detection

# Configure SSL certificates
kubectl create secret tls ssl-certs \
  --cert=path/to/tls.crt \
  --key=path/to/tls.key \
  -n credit-card-fraud-detection
```

## 🔄 CI/CD Pipeline

### GitHub Actions Workflow

The pipeline includes these stages:

1. **Code Quality**: Linting, formatting, type checking
2. **Testing**: Unit tests with coverage, integration tests
3. **Security**: Vulnerability scanning, dependency checks
4. **Build**: Docker image creation and optimization
5. **Deploy**: Automatic deployment to environments
6. **Monitor**: Health checks and smoke tests

### Pipeline Triggers
- **Push to `main`**: Staging deployment
- **Pull Request**: Testing and validation only
- **Release**: Production deployment
- **Manual**: Custom deployment with parameters

### Environment Variables
```yaml
# GitHub Secrets
DOCKER_USERNAME: your-docker-username
DOCKER_PASSWORD: your-docker-password
DATABASE_URL: postgresql connection string
REDIS_URL: redis connection string
SLACK_WEBHOOK: notifications webhook
```

## 📊 Monitoring and Observability

### Prometheus Metrics
The application exposes these metrics:
- `http_requests_total`: API request count
- `http_request_duration_seconds`: Response time
- `fraud_predictions_total`: Prediction count
- `fraud_predictions_total{prediction="fraud"}`: Fraud count
- `process_cpu_seconds_total`: CPU usage
- `process_memory_bytes`: Memory usage

### Grafana Dashboards
Pre-configured dashboards include:
- **API Performance**: Request rate, response times, error rates
- **Fraud Detection**: Prediction distribution, fraud rates
- **System Health**: CPU, memory, disk usage
- **Business Metrics**: Transaction volume, detection accuracy

### Alerting Rules
```yaml
# Example alerting rules
groups:
- name: fraud-detection
  rules:
  - alert: HighErrorRate
    expr: rate(http_requests_total{status=~"5.."}[5m]) > 0.1
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "High error rate detected"
      
  - alert: HighResponseTime
    expr: histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m])) > 1
    for: 5m
    labels:
      severity: warning
    annotations:
      summary: "High response time detected"
```

## 🔧 Configuration Management

### Environment Configuration
```yaml
# configs/config.yaml
app:
  name: "Credit Card Fraud Detection API"
  version: "1.0.0"
  debug: false

database:
  url: "postgresql://user:pass@localhost:5432/fraud_detection"
  pool_size: 10

model:
  path: "/app/models/best_fraud_model.pkl"
  retrain_interval: 86400  # 24 hours
```

### Environment-Specific Overrides
```yaml
environments:
  production:
    debug: false
    log_level: "WARNING"
    workers: 8
    
  staging:
    debug: false
    log_level: "INFO"
    workers: 4
    
  development:
    debug: true
    log_level: "DEBUG"
    workers: 2
```

## 🔒 Security

### Container Security
```bash
# Scan images for vulnerabilities
trivy image nmodalla/credit-card-fraud-detection:latest

# Sign images (optional)
cosign sign nmodalla/credit-card-fraud-detection:latest
```

### Network Security
- **Firewall Rules**: Restrict access to database and Redis
- **Rate Limiting**: API rate limiting per client
- **Authentication**: JWT-based API authentication
- **HTTPS**: SSL/TLS encryption for all endpoints

### Data Protection
- **Encryption**: Data at rest and in transit
- **Access Control**: Role-based access control
- **Audit Logging**: Complete audit trail
- **PII Protection**: Personal data anonymization

## 🧪 Testing

### Local Testing
```bash
# Run unit tests
pytest tests/ -v --cov=src

# Run integration tests
pytest tests/integration/ -v

# Run security tests
bandit -r src/
safety check

# Run performance tests
k6 run tests/performance.js
```

### End-to-End Testing
```bash
# Test API endpoints
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @tests/sample_transaction.json

# Run smoke tests
./deployment/smoke-tests.sh
```

## 📈 Performance Optimization

### Application Performance
- **Caching**: Redis for frequently accessed data
- **Connection Pooling**: Database connection reuse
- **Async Processing**: Background tasks for model training
- **Load Balancing**: Multiple API instances

### Infrastructure Performance
- **Resource Limits**: CPU and memory limits per container
- **Auto-scaling**: Horizontal pod autoscaling
- **CDN**: Content delivery for static assets
- **Compression**: Gzip compression for responses

## 🔄 Model Management

### Model Training
```bash
# Trigger model retraining
curl -X POST http://localhost:8000/model/retrain

# Monitor training progress
kubectl logs -f deployment/model-trainer -n credit-card-fraud-detection
```

### Model Versioning
- **Semantic Versioning**: Version numbers for model releases
- **A/B Testing**: Compare model performance
- **Rollback**: Quick rollback to previous model
- **Canary Deployments**: Gradual model rollout

### Model Monitoring
- **Drift Detection**: Monitor data distribution changes
- **Performance Metrics**: Track accuracy, precision, recall
- **Prediction Logging**: Log all predictions for analysis
- **Retraining Triggers**: Automatic retraining on performance degradation

## 🚨 Troubleshooting

### Common Issues

#### High Memory Usage
```bash
# Check memory usage
kubectl top pods -n credit-card-fraud-detection

# Scale down if needed
kubectl scale deployment fraud-detection-api --replicas=2 -n credit-card-fraud-detection
```

#### Database Connection Issues
```bash
# Check database connectivity
kubectl exec -it deployment/postgres -n credit-card-fraud-detection -- psql -U postgres -d fraud_detection

# Reset database if needed
kubectl delete pod -l app=postgres -n credit-card-fraud-detection
```

#### Model Loading Errors
```bash
# Check model file
kubectl exec -it deployment/fraud-detection-api -n credit-card-fraud-detection -- ls -la /app/models/

# Re-train model if corrupted
curl -X POST http://localhost:8000/model/retrain
```

### Debugging Tools
```bash
# Port forward for debugging
kubectl port-forward svc/fraud-detection-api 8000:80 -n credit-card-fraud-detection

# View detailed logs
kubectl logs -f deployment/fraud-detection-api -n credit-card-fraud-detection --tail=100

# Debug with shell access
kubectl exec -it deployment/fraud-detection-api -n credit-card-fraud-detection -- /bin/bash
```

## 📋 Maintenance

### Regular Tasks
- **Daily**: Check system health and performance metrics
- **Weekly**: Review logs for errors and anomalies
- **Monthly**: Update dependencies and security patches
- **Quarterly**: Model performance review and retraining

### Backup Procedures
```bash
# Database backup
kubectl exec -it deployment/postgres -n credit-card-fraud-detection -- pg_dump fraud_detection > backup.sql

# Model backup
kubectl cp deployment/fraud-detection-api:/app/models/ ./model-backup/
```

### Disaster Recovery
- **Multi-region deployment**: Geographic redundancy
- **Data replication**: Database backup and replication
- **Failover testing**: Regular disaster recovery drills
- **Documentation**: Updated runbooks and procedures

## 📚 API Documentation

### Endpoints
- `GET /health`: Health check
- `POST /predict`: Single transaction prediction
- `POST /predict/batch`: Batch transaction prediction
- `GET /model/info`: Model information
- `POST /model/retrain`: Trigger model retraining
- `GET /stats`: API statistics

### Authentication
```bash
# Get API token
curl -X POST http://localhost:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "password"}'

# Use token in requests
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"V1": -1.35, "Amount": 100.0, ...}'
```

## 🌐 Scaling

### Horizontal Scaling
```bash
# Scale API deployment
kubectl scale deployment fraud-detection-api --replicas=5 -n credit-card-fraud-detection

# Configure auto-scaling
kubectl autoscale deployment fraud-detection-api \
  --cpu-percent=70 \
  --min=2 \
  --max=10 \
  -n credit-card-fraud-detection
```

### Vertical Scaling
```yaml
# Increase resource limits
resources:
  requests:
    memory: "1Gi"
    cpu: "500m"
  limits:
    memory: "2Gi"
    cpu: "1000m"
```

## 📞 Support

### Contact Information
- **Development Team**: dev-team@company.com
- **Operations Team**: ops-team@company.com
- **Emergency Contact**: oncall@company.com

### Documentation
- **API Docs**: http://localhost:8000/docs
- **Monitoring**: Grafana dashboard
- **Runbooks**: Internal wiki
- **Architecture**: System design documents

---

This deployment guide provides comprehensive instructions for deploying, monitoring, and maintaining the Credit Card Fraud Detection system in production environments.
