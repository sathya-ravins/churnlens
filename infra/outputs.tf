output "service_url" {
  description = "HTTPS URL of the churnlens service."
  value       = "https://${aws_apprunner_service.app.service_url}"
}

output "ecr_repository_url" {
  description = "Push the image here before applying the service."
  value       = aws_ecr_repository.app.repository_url
}

output "artifact_bucket" {
  description = "Set as the MLflow experiment's artifact location when training against AWS."
  value       = aws_s3_bucket.artifacts.bucket
}

output "mlflow_database_host" {
  description = "RDS endpoint for MLflow's tracking and registry store."
  value       = aws_db_instance.mlflow.address
}

output "mlflow_database_secret_arn" {
  description = "RDS-managed secret holding the mlflow user's password."
  value       = aws_db_instance.mlflow.master_user_secret[0].secret_arn
}
