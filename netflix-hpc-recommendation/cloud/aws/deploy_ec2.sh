#!/usr/bin/env bash
# Deploy the whole system to one AWS EC2 instance.
#
#   ./cloud/aws/deploy_ec2.sh up        create infrastructure (Terraform), upload the project,
#                                       train with MPI inside Docker and start the web app
#   ./cloud/aws/deploy_ec2.sh redeploy  upload the current project and restart (no Terraform changes)
#   ./cloud/aws/deploy_ec2.sh destroy   delete everything Terraform created
#
# Needs: terraform >= 1.5, AWS credentials (aws configure), ssh/scp, tar.
# Environment:
#   SSH_CIDR   who may SSH in (default: your current public IP /32)
#   SSH_KEY    private key matching the public key given to Terraform (default ~/.ssh/id_rsa)
#   AWS_REGION region (default us-east-1)
#
# This creates billable AWS resources (an EC2 instance, an EBS volume, a VPC).
# Run "destroy" when you are done.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TF_DIR="$SCRIPT_DIR/terraform"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_rsa}"
AWS_REGION="${AWS_REGION:-us-east-1}"
SSH_OPTS=(-i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10)
REMOTE_DIR=/opt/netflix-hpc

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing required tool: $1" >&2; exit 1; }; }

terraform_up() {
    need terraform
    if [ -z "${SSH_CIDR:-}" ]; then
        need curl
        SSH_CIDR="$(curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')/32"
        echo "SSH will be allowed from $SSH_CIDR"
    fi
    terraform -chdir="$TF_DIR" init -input=false
    # No -auto-approve: Terraform shows the plan and asks before creating anything.
    terraform -chdir="$TF_DIR" apply -var "ssh_cidr=$SSH_CIDR" -var "aws_region=$AWS_REGION" \
        -var "public_key_path=${SSH_KEY}.pub"
}

instance_ip() { terraform -chdir="$TF_DIR" output -raw public_ip; }

wait_for_instance() {
    local ip="$1"
    echo "Waiting for SSH and Docker on $ip ..."
    for _ in $(seq 1 60); do
        if ssh "${SSH_OPTS[@]}" "ubuntu@$ip" "test -f /var/lib/cloud/instance/docker-ready" 2>/dev/null; then
            echo "Instance ready."
            return 0
        fi
        sleep 10
    done
    echo "Instance did not become ready in 10 minutes" >&2
    exit 1
}

upload_and_start() {
    local ip="$1"
    local bundle
    bundle="$(mktemp -d)/deploy-bundle.tar.gz"
    echo "Packaging project ..."
    tar -C "$PROJECT_ROOT" -czf "$bundle" \
        --exclude=venv --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache \
        --exclude=.terraform --exclude='*.tfstate*' --exclude=notebooks --exclude=reports \
        app hpc_training preprocessing scripts docker data/raw models \
        requirements.txt requirements-hpc.txt .dockerignore
    echo "Uploading $(du -h "$bundle" | cut -f1) ..."
    scp "${SSH_OPTS[@]}" "$bundle" "ubuntu@$ip:/tmp/deploy-bundle.tar.gz"
    ssh "${SSH_OPTS[@]}" "ubuntu@$ip" bash -s <<EOF
set -euo pipefail
cd $REMOTE_DIR
tar -xzf /tmp/deploy-bundle.tar.gz
mkdir -p data/processed models
# trainer (MPI, 4 ranks x 2 threads) runs first, then the app starts on port 5000
sudo docker compose -f docker/docker-compose.yml up -d --build
sudo docker compose -f docker/docker-compose.yml ps
EOF
    echo
    echo "Training runs first (about 1-2 minutes), then the app starts."
    echo "  Follow training:  ssh ${SSH_OPTS[*]} ubuntu@$ip 'cd $REMOTE_DIR && sudo docker compose -f docker/docker-compose.yml logs -f trainer'"
    echo "  Web app:          http://$ip:5000"
}

case "${1:-}" in
    up)
        terraform_up
        IP="$(instance_ip)"
        wait_for_instance "$IP"
        upload_and_start "$IP"
        ;;
    redeploy)
        IP="$(instance_ip)"
        upload_and_start "$IP"
        ;;
    destroy)
        need terraform
        terraform -chdir="$TF_DIR" destroy -var "ssh_cidr=${SSH_CIDR:-0.0.0.0/32}" -var "aws_region=$AWS_REGION" \
            -var "public_key_path=${SSH_KEY}.pub"
        ;;
    *)
        echo "Usage: $0 {up|redeploy|destroy}" >&2
        exit 1
        ;;
esac
