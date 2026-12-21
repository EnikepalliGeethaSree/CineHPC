#!/usr/bin/env bash
# Deploy the web app to AWS ECS Fargate behind a load balancer.
#
#   ./cloud/aws/deploy_ecs.sh deploy    build + push the app image, create/update both stacks
#   ./cloud/aws/deploy_ecs.sh delete    delete the stacks (the ECR repository is kept)
#
# Train the models first (they are baked into the image):
#   mpiexec -n 4 python hpc_training/train.py
#
# Needs: aws CLI v2 with credentials, docker. Creates billable resources
# (Fargate tasks, an Application Load Balancer).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_NAME="${PROJECT_NAME:-netflix-hpc}"
AWS_REGION="${AWS_REGION:-us-east-1}"
REPO="${PROJECT_NAME}-app"
TAG="${TAG:-$(date +%Y%m%d%H%M%S)}"

deploy() {
    [ -f "$PROJECT_ROOT/models/metadata.json" ] || { echo "models/ is empty - train first." >&2; exit 1; }
    ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
    REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
    IMAGE="${REGISTRY}/${REPO}:${TAG}"

    aws ecr describe-repositories --repository-names "$REPO" --region "$AWS_REGION" >/dev/null 2>&1 \
        || aws ecr create-repository --repository-name "$REPO" --region "$AWS_REGION" \
               --image-scanning-configuration scanOnPush=true >/dev/null
    aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"

    docker build --platform linux/amd64 -f "$PROJECT_ROOT/docker/Dockerfile.app" -t "$IMAGE" "$PROJECT_ROOT"
    docker push "$IMAGE"

    aws cloudformation deploy --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-vpc" \
        --template-file "$SCRIPT_DIR/cloudformation/vpc-stack.yml" \
        --parameter-overrides "ProjectName=${PROJECT_NAME}"
    aws cloudformation deploy --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-ecs" \
        --template-file "$SCRIPT_DIR/cloudformation/ecs-stack.yml" --capabilities CAPABILITY_IAM \
        --parameter-overrides "ProjectName=${PROJECT_NAME}" "ImageUri=${IMAGE}"

    URL="$(aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-ecs" \
        --query "Stacks[0].Outputs[?OutputKey=='AppUrl'].OutputValue" --output text)"
    echo "Deployed ${IMAGE}"
    echo "App URL (ready once the targets are healthy, ~1-2 min): ${URL}"
}

delete() {
    aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-ecs"
    aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-ecs"
    aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-vpc"
    aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "${PROJECT_NAME}-vpc"
    echo "Stacks deleted. Remove the image repository with:"
    echo "  aws ecr delete-repository --repository-name ${REPO} --force --region ${AWS_REGION}"
}

case "${1:-}" in
    deploy) deploy ;;
    delete) delete ;;
    *) echo "Usage: $0 {deploy|delete}" >&2; exit 1 ;;
esac
