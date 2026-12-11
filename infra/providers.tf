terraform {
  required_version = ">= 1.9"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  # Remote state (S3 + native locking) is switched on once the AWS account exists:
  # backend "s3" { bucket = "...", key = "churnlens/terraform.tfstate", region = "eu-west-2", use_lockfile = true }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project     = var.project
      environment = var.environment
      owner       = "sathya-ravins"
      managed-by  = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}

locals {
  name = "${var.project}-${var.environment}"
}
