# 0003. App Runner for the service, RDS PostgreSQL for the MLflow store

Date: 2026-12-11. Status: accepted, not deployed.

## Context

The service is one container that needs the MLflow registry at start-up and the
customer book. The spec allows SageMaker or ECS. A SageMaker endpoint serves a model,
but not the HTMX pages or the planner. SageMaker's managed MLflow bills an always-on
tracking server by the hour, which is hard to fit in a $40 monthly budget next to the
service itself (not priced exactly; check before revisiting).

## Decision

- App Runner runs the image: no load balancer, cluster or task scaling to manage, and
  HTTPS out of the box. It reaches the database through a VPC connector.
- MLflow's tracking and registry store is RDS PostgreSQL on a db.t4g.micro. It holds
  only run metadata and model versions; models and training rows go to S3.
- The database password is managed by RDS in Secrets Manager. App Runner injects just
  the password; the application assembles the URI, so no full connection string is
  stored anywhere.
- The service role can only read the bucket. Training, which writes models, runs from
  a laptop or CI with its own credentials.

## Consequences

- Rough monthly cost in eu-west-2, from list prices, not measured: App Runner with one
  provisioned 1 vCPU / 2 GB instance is the largest part, the micro database next.
  Check the AWS Pricing Calculator before applying.
- Terraform takes an existing VPC's private subnets and route tables rather than
  building a VPC. It adds an S3 gateway endpoint to those route tables, and the
  connector's only egress is Postgres to the database and HTTPS to S3's prefix list.
  App Runner fetches the database secret outside the VPC, so no Secrets Manager
  route is needed. The first version allowed HTTPS to anywhere; trivy flagged it.
- The weekly drift job is not in Terraform yet. The natural next step is an ECS
  Fargate task from the same image on an EventBridge schedule, writing memos to S3.
