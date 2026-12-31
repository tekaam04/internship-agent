# What deploy.sh and the README's commands need to know.

output "site_url" {
  value = "https://${aws_cloudfront_distribution.site.domain_name}"
}

output "bucket" {
  value = aws_s3_bucket.site.id
}

output "visits_bucket" {
  value = aws_s3_bucket.visits.id
}

output "image_repository" {
  value     = aws_ecr_repository.job.repository_url
  sensitive = true # it contains the AWS account number
}

output "network" {
  description = "Where a run started by hand goes (scripts/deploy.sh run)."
  value       = "awsvpcConfiguration={subnets=[${aws_subnet.public.id}],securityGroups=[${aws_security_group.job.id}],assignPublicIp=ENABLED}"
}
