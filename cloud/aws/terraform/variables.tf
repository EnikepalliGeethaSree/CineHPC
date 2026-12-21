variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Prefix for resource names and tags"
  type        = string
  default     = "netflix-hpc"
}

variable "instance_type" {
  description = "EC2 instance type. Training uses 4 MPI ranks x 2 threads, so 4+ vCPUs is recommended (c5.xlarge = 4 vCPU, 8 GiB)."
  type        = string
  default     = "c5.xlarge"
}

variable "root_volume_gb" {
  description = "Root EBS volume size (Docker images + data)"
  type        = number
  default     = 30
}

variable "public_key_path" {
  description = "Path to the SSH public key that will be installed on the instance"
  type        = string
  default     = "~/.ssh/id_rsa.pub"
}

variable "ssh_cidr" {
  description = "CIDR allowed to SSH to the instance. Set this to your own IP, e.g. 203.0.113.7/32"
  type        = string
}

variable "app_cidr" {
  description = "CIDR allowed to reach the web app on port 80/5000"
  type        = string
  default     = "0.0.0.0/0"
}

variable "vpc_cidr" {
  type    = string
  default = "10.42.0.0/16"
}

variable "subnet_cidr" {
  type    = string
  default = "10.42.1.0/24"
}
