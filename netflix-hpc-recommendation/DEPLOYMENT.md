# Deployment guide

Five ways to run the system, from simplest to most "cloud". All of them use the
same code: `hpc_training/train.py` for training and `app/app.py` for serving.

| # | Target | Training | Serving | Files |
|---|--------|----------|---------|-------|
| 1 | Your PC | `mpiexec`/`mpirun` | Flask dev server | `scripts/run_training_local.*` |
| 2 | Docker (one host) | container, Open MPI, 4 ranks x 2 threads | gunicorn container | `docker/` |
| 3 | AWS EC2 (Terraform) | same containers on a VM | same | `cloud/aws/terraform`, `cloud/aws/deploy_ec2.sh` |
| 4 | AWS ECS Fargate | train locally / on a cluster first | load-balanced containers | `cloud/aws/cloudformation`, `cloud/aws/deploy_ecs.sh` |
| 5 | HPC cluster (AWS ParallelCluster / Slurm) or Kubernetes | multi-node MPI | ECS / Kubernetes | `cloud/aws/setup_parallelcluster.sh`, `cloud/kubernetes/` |

> Paths 3–5 create **billable AWS resources**. Each script has a `destroy` /
> `delete` command. Run it when you are done.

---

## 1. Local (Windows, Linux, macOS)

```bash
pip install -r requirements-dev.txt          # Python 3.11+
python preprocessing/data_preprocessor.py    # data/raw -> data/processed
mpiexec -n 4 python hpc_training/train.py --threads 2     # Windows (Microsoft MPI)
mpirun -np 4 --bind-to none python hpc_training/train.py --threads 2   # Linux (Open MPI)
python app/app.py                            # http://localhost:5000
python -m pytest tests -q
```

On Windows, install **Microsoft MPI** (`msmpisetup.exe`) so that `mpiexec` is on the PATH.
`scripts/run_training_local.ps1` (PowerShell) and `scripts/run_training_local.sh` (bash /
Git Bash) wrap the training command.

## 2. Docker Compose

```bash
docker compose -f docker/docker-compose.yml up --build
```

1. `trainer` (image `docker/Dockerfile.training`: Python 3.11, Open MPI, mpi4py, numba)
   preprocesses the data and runs `mpirun -np 4 --bind-to none ... --threads 2`. The models
   are written to `./models` on the host.
2. `app` (image `docker/Dockerfile.app`: Flask + gunicorn, no MPI) starts once the trainer
   exits successfully, and serves http://localhost:5000.

Serve the existing `./models` without retraining:

```bash
docker compose -f docker/docker-compose.yml up --build --no-deps app
```

Change the parallel layout with environment variables on the trainer (`MPI_PROCS`, `THREADS`).

### Multi-container MPI (3 "nodes" over SSH)

```bash
docker compose -f docker/docker-compose.yml --profile multinode up -d --build
docker exec mpi-master mpirun --hostfile docker/mpi-cluster/hostfile -np 6 --bind-to none \
    python hpc_training/train.py --threads 1 --output-dir models
docker compose -f docker/docker-compose.yml --profile multinode down
```

The three containers share one image (`docker/mpi-cluster/Dockerfile.mpi-worker`) with
an SSH key generated at build time. That is acceptable for a demo on a private Docker
network only. Rank 0 runs on `mpi-master` and writes to `./models`.

## 3. AWS EC2 with Terraform

Requirements: Terraform ≥ 1.5, AWS credentials (`aws configure`), an SSH key pair
(`~/.ssh/id_rsa` + `.pub`, or set `SSH_KEY`).

```bash
./cloud/aws/deploy_ec2.sh up          # terraform apply (asks for confirmation), upload, docker compose up
./cloud/aws/deploy_ec2.sh redeploy    # push code/model changes to the same instance
./cloud/aws/deploy_ec2.sh destroy     # delete everything
```

What Terraform creates (`cloud/aws/terraform/main.tf`): a VPC, a public subnet, an internet
gateway with routes, a security group (SSH only from your IP, port 5000 open), a key pair, and
one Ubuntu 22.04 instance (`c5.xlarge` by default: 4 vCPU, 8 GiB, encrypted gp3 disk,
IMDSv2). The AMI is looked up from Canonical's public SSM parameter, so it is always current
for the region. The instance installs Docker in `user_data`. The script then uploads the
project and runs the same Docker Compose setup as path 2. Outputs: `app_url`, `public_ip`,
`ssh_command`.

Variables (`variables.tf`): `aws_region`, `instance_type`, `ssh_cidr` (required),
`app_cidr`, `public_key_path`, `root_volume_gb`.

## 4. AWS ECS Fargate (load-balanced web tier)

```bash
mpiexec -n 4 python hpc_training/train.py      # models are baked into the image
./cloud/aws/deploy_ecs.sh deploy               # ECR repo, build + push, 2 CloudFormation stacks
./cloud/aws/deploy_ecs.sh delete
```

- `cloudformation/vpc-stack.yml`: VPC with two public subnets in two availability zones.
- `cloudformation/ecs-stack.yml`: ECS cluster, Fargate task (0.5 vCPU / 1 GiB), 2 tasks
  behind an Application Load Balancer (health check `/health`). The containers only accept
  traffic from the load balancer. Logs go to CloudWatch (`/ecs/netflix-hpc-app`).

## 5a. HPC cluster: AWS ParallelCluster (Slurm)

```bash
pip install aws-parallelcluster
export SUBNET_ID=subnet-... KEY_NAME=my-key SSH_KEY=~/.ssh/my-key.pem
./cloud/aws/setup_parallelcluster.sh create    # head node + c5.2xlarge compute nodes (scale 0..4)
./cloud/aws/setup_parallelcluster.sh upload    # project + venv on the shared /shared volume
NODES=2 ./cloud/aws/setup_parallelcluster.sh train   # sbatch scripts/slurm_train.sbatch
./cloud/aws/setup_parallelcluster.sh fetch     # copy models/ back
./cloud/aws/setup_parallelcluster.sh delete
```

`cloudformation/parallelcluster-config.yml` is a ParallelCluster v3 configuration: Ubuntu
22.04, Slurm, a placement group for low latency, hyper-threading disabled, and a 50 GiB shared
EBS volume. The Slurm job (`scripts/slurm_train.sbatch`) defaults to 2 nodes × 2 ranks × 2
threads and uses the Open MPI that ships with the AMI.

On any other cluster with password-less SSH and a shared directory:
`HOSTFILE=hosts.txt NP=8 THREADS=2 ./scripts/run_training_cluster.sh`.

## 5b. Kubernetes

```bash
docker build -f docker/Dockerfile.app -t netflix-hpc-app:latest .
kubectl apply -f cloud/kubernetes/deployment.yml -f cloud/kubernetes/service.yml
```

`deployment.yml` runs 2 replicas with readiness/liveness probes on `/health`, resource
limits, a non-root user, and a CPU-based HorizontalPodAutoscaler (2–6 pods).
`service.yml` is a LoadBalancer on port 80 (on Docker Desktop: http://localhost).

Distributed training as a Kubernetes job needs the Kubeflow **MPI Operator**. The install
command is in the header of `cloud/kubernetes/mpi-job.yml`. Then:

```bash
docker build -f docker/mpi-cluster/Dockerfile.mpi-worker -t netflix-hpc-mpi-node:latest .
kubectl apply -f cloud/kubernetes/mpi-job.yml
```

For a remote cluster, push the images to a registry and change the `image:` fields.

## Verifying a deployment

```bash
python test_system.py http://<host>:5000     # health, personalised recommendations, metrics
curl http://<host>:5000/health
```

## What was and was not tested

See the "Verification status" section of the README. In short: local training, the app,
all tests and the benchmark were run on Windows with Microsoft MPI. The Docker, Terraform,
CloudFormation, ParallelCluster and Kubernetes files were written for this project.
None of them was executed against a live cloud account. Static checks only:
- **Terraform:** `terraform validate` passes.
- **CloudFormation:** the VPC and ECS templates pass `cfn-lint`.
- **Compose and Kubernetes:** the YAML parses.
- **Docker:** the trainer and app images were built and `docker compose up` was run on Docker
  Desktop 28.4 (Windows/WSL 2). Container training reproduced the Windows metrics, and the app
  passed `test_system.py`. The `multinode` profile was not run.
