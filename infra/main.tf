# The public internship board on AWS. In one line:
# a daily job (job.tf) writes a file to a private bucket, CloudFront shows it
# (website.tf), and an email arrives when the job fails (alerts.tf).

terraform {
  required_version = "~> 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }

  # Terraform's record of what it made. It lives in its own bucket, made once by
  # hand and named in backend.hcl (not in git). The lock stops two runs at once.
  backend "s3" {
    key          = "internship-board/terraform.tfstate"
    region       = "us-east-2"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = "us-east-2"

  default_tags {
    tags = { Project = local.name }
  }
}

locals {
  name = "internship-board"
}

data "aws_caller_identity" "current" {}

variable "alert_email" {
  description = "Where failure alerts go. Set in terraform.tfvars, which is not in git."
  type        = string
  sensitive   = true
}

variable "schedule_enabled" {
  description = "Whether the job runs by itself every day at 8:00 New York time."
  type        = bool
  default     = true
}
