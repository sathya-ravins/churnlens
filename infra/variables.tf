variable "project" {
  description = "Project tag and name prefix."
  type        = string
  default     = "churnlens"
}

variable "environment" {
  description = "Deployment environment (dev or prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "prod"], var.environment)
    error_message = "environment must be dev or prod."
  }
}

variable "region" {
  description = "AWS region."
  type        = string
  default     = "eu-west-2"
}

variable "vpc_id" {
  description = "Existing VPC for the database and the App Runner connector."
  type        = string
}

variable "private_subnet_ids" {
  description = "At least two private subnets in different availability zones."
  type        = list(string)

  validation {
    condition     = length(var.private_subnet_ids) >= 2
    error_message = "RDS needs subnets in at least two availability zones."
  }
}

variable "private_route_table_ids" {
  description = "Route tables of the private subnets; the S3 gateway endpoint is added to them."
  type        = list(string)
}

variable "image_tag" {
  description = "Tag of the churnlens image in ECR to run (tags are immutable)."
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly cost alert threshold in US dollars."
  type        = number
  default     = 40
}

variable "alert_email" {
  description = "Where budget alerts go."
  type        = string
}
