#!/usr/bin/env bash
# Multi-node MPI training on an AWS ParallelCluster (Slurm) HPC cluster.
#
#   ./cloud/aws/setup_parallelcluster.sh create   create the cluster (head node + auto-scaling compute)
#   ./cloud/aws/setup_parallelcluster.sh upload   copy the project to /shared and install Python packages
#   ./cloud/aws/setup_parallelcluster.sh train    submit scripts/slurm_train.sbatch (NODES=2 by default)
#   ./cloud/aws/setup_parallelcluster.sh fetch    download the trained models/ back to this machine
#   ./cloud/aws/setup_parallelcluster.sh delete   delete the cluster
#
# Needs: pip install aws-parallelcluster (v3), AWS credentials, an EC2 key pair,
# a subnet with internet access (e.g. the public subnet from vpc-stack.yml).
#   export SUBNET_ID=subnet-0123... KEY_NAME=my-key SSH_KEY=~/.ssh/my-key.pem
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CLUSTER="${CLUSTER_NAME:-netflix-hpc-cluster}"
REGION="${AWS_REGION:-us-east-1}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_rsa}"
NODES="${NODES:-2}"
REMOTE=/shared/netflix-hpc

head_ip() {
    pcluster describe-cluster --cluster-name "$CLUSTER" --region "$REGION" \
        --query headNode.publicIpAddress | tr -d '"'
}
ssh_head() { ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "ubuntu@$(head_ip)" "$@"; }

case "${1:-}" in
    create)
        : "${SUBNET_ID:?set SUBNET_ID}" "${KEY_NAME:?set KEY_NAME}"
        CONFIG="$(mktemp --suffix=.yml)"
        sed -e "s|\${REGION}|$REGION|" -e "s|\${SUBNET_ID}|$SUBNET_ID|" -e "s|\${KEY_NAME}|$KEY_NAME|" \
            "$SCRIPT_DIR/cloudformation/parallelcluster-config.yml" > "$CONFIG"
        pcluster create-cluster --cluster-name "$CLUSTER" --cluster-configuration "$CONFIG" --region "$REGION"
        echo "Creating (10-15 minutes). Check with:"
        echo "  pcluster describe-cluster --cluster-name $CLUSTER --region $REGION --query clusterStatus"
        ;;
    upload)
        tar -C "$PROJECT_ROOT" -czf /tmp/hpc-bundle.tar.gz --exclude=venv --exclude=__pycache__ \
            app hpc_training preprocessing scripts data/raw requirements-hpc.txt
        scp -i "$SSH_KEY" /tmp/hpc-bundle.tar.gz "ubuntu@$(head_ip):/tmp/"
        ssh_head bash -s <<EOF
set -euo pipefail
sudo mkdir -p $REMOTE && sudo chown ubuntu:ubuntu $REMOTE
tar -xzf /tmp/hpc-bundle.tar.gz -C $REMOTE
export PATH=/opt/amazon/openmpi/bin:\$PATH
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-dev
[ -d /shared/venv ] || python3 -m venv /shared/venv
source /shared/venv/bin/activate
pip install -q --upgrade pip
MPICC=/opt/amazon/openmpi/bin/mpicc pip install -q -r $REMOTE/requirements-hpc.txt
cd $REMOTE && python preprocessing/data_preprocessor.py
EOF
        ;;
    train)
        ssh_head "cd $REMOTE && sbatch --nodes=$NODES scripts/slurm_train.sbatch && squeue"
        echo "Watch: ssh into the head node and run 'squeue' / 'tail -f $REMOTE/slurm-*.out'"
        ;;
    fetch)
        mkdir -p "$PROJECT_ROOT/models"
        scp -i "$SSH_KEY" -r "ubuntu@$(head_ip):$REMOTE/models/." "$PROJECT_ROOT/models/"
        echo "Models copied to $PROJECT_ROOT/models"
        ;;
    delete)
        pcluster delete-cluster --cluster-name "$CLUSTER" --region "$REGION"
        ;;
    *)
        echo "Usage: $0 {create|upload|train|fetch|delete}" >&2
        exit 1
        ;;
esac
