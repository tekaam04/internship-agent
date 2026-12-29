# The daily job: where its image is kept, the network it runs in, what it may do,
# and the schedule that starts it.

# --- the image ------------------------------------------------------------------------
resource "aws_ecr_repository" "job" {
  name                 = local.name
  image_tag_mutability = "MUTABLE" # deploy.sh replaces "latest" each time
  force_delete         = true      # images can be rebuilt, so removing everything needs no extra step

  image_scanning_configuration {
    scan_on_push = true # a free check for known security problems
  }
}

resource "aws_ecr_lifecycle_policy" "job" {
  repository = aws_ecr_repository.job.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 3 newest images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 3 }
      action       = { type = "expire" }
    }]
  })
}

# --- the network ----------------------------------------------------------------------
# One small network with a direct way out to the internet. The job gets its own
# public address while it runs, which avoids a NAT gateway (about $33 a month).
resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/24"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = local.name }
}

resource "aws_subnet" "public" {
  vpc_id     = aws_vpc.main.id
  cidr_block = "10.0.0.0/26"
  tags       = { Name = "${local.name}-public" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = local.name }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
  tags = { Name = "${local.name}-public" }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

# The job's firewall: nothing may connect in, and it may only call out over HTTPS.
resource "aws_security_group" "job" {
  name_prefix = "${local.name}-"
  description = "Daily job: no way in, HTTPS out"
  vpc_id      = aws_vpc.main.id

  egress {
    description = "HTTPS"
    protocol    = "tcp"
    from_port   = 443
    to_port     = 443
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# --- permissions ----------------------------------------------------------------------
# A role is a set of permissions a service can put on. There are three, one for
# each thing that acts, and each can do only its own part.
data "aws_iam_policy_document" "ecs_may_use" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# 1. The job itself: read and write board.json and history/*, nothing else. It
#    can't change the page. Listing is allowed for the name "board.json" only, so
#    the job can tell "no board yet" from "not allowed".
resource "aws_iam_role" "job" {
  name_prefix        = "${local.name}-job-"
  assume_role_policy = data.aws_iam_policy_document.ecs_may_use.json
}

data "aws_iam_policy_document" "job" {
  statement {
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.site.arn}/board.json", "${aws_s3_bucket.site.arn}/history/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.site.arn]
    condition {
      test     = "StringEquals"
      variable = "s3:prefix"
      values   = ["board.json"]
    }
  }
}

resource "aws_iam_role_policy" "job" {
  name   = "publish-the-board"
  role   = aws_iam_role.job.id
  policy = data.aws_iam_policy_document.job.json
}

# 2. Fargate, before the job starts: download our image and write our log.
resource "aws_iam_role" "launch" {
  name_prefix        = "${local.name}-launch-"
  assume_role_policy = data.aws_iam_policy_document.ecs_may_use.json
}

data "aws_iam_policy_document" "launch" {
  statement {
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"] # this one can't be limited to a repository
  }
  statement {
    actions   = ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    resources = [aws_ecr_repository.job.arn]
  }
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.job.arn}:*"]
  }
}

resource "aws_iam_role_policy" "launch" {
  name   = "start-the-job"
  role   = aws_iam_role.launch.id
  policy = data.aws_iam_policy_document.launch.json
}

# 3. The schedule: start this job, and hand it the two roles above.
data "aws_iam_policy_document" "scheduler_may_use" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_iam_role" "schedule" {
  name_prefix        = "${local.name}-schedule-"
  assume_role_policy = data.aws_iam_policy_document.scheduler_may_use.json
}

data "aws_iam_policy_document" "schedule" {
  statement {
    actions   = ["ecs:RunTask"]
    resources = ["${aws_ecs_task_definition.job.arn_without_revision}:*"]
    condition {
      test     = "ArnEquals"
      variable = "ecs:cluster"
      values   = [aws_ecs_cluster.main.arn]
    }
  }
  statement {
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.job.arn, aws_iam_role.launch.arn]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "schedule" {
  name   = "run-the-job"
  role   = aws_iam_role.schedule.id
  policy = data.aws_iam_policy_document.schedule.json
}

# --- the job --------------------------------------------------------------------------
resource "aws_cloudwatch_log_group" "job" {
  name              = "/${local.name}/job"
  retention_in_days = 30
}

resource "aws_ecs_cluster" "main" { # a name to run jobs under; it costs nothing itself
  name = local.name
}

# What to run, and how big a computer to borrow while it runs.
resource "aws_ecs_task_definition" "job" {
  family                   = local.name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512  # half a processor
  memory                   = 1024 # 1 GB
  task_role_arn            = aws_iam_role.job.arn
  execution_role_arn       = aws_iam_role.launch.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  container_definitions = jsonencode([{
    name        = "job"
    image       = "${aws_ecr_repository.job.repository_url}:latest"
    essential   = true
    environment = [{ name = "BOARD_BUCKET", value = aws_s3_bucket.site.id }]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.job.name
        awslogs-region        = "us-east-2"
        awslogs-stream-prefix = "run"
      }
    }
  }])
}

# --- the schedule ---------------------------------------------------------------------
resource "aws_scheduler_schedule" "daily" {
  name                         = "${local.name}-daily"
  state                        = var.schedule_enabled ? "ENABLED" : "DISABLED"
  schedule_expression          = "cron(0 8 * * ? *)"
  schedule_expression_timezone = "America/New_York" # stays 8:00 when the clocks change

  flexible_time_window {
    mode = "OFF"
  }

  target {
    arn      = aws_ecs_cluster.main.arn
    role_arn = aws_iam_role.schedule.arn

    ecs_parameters {
      task_definition_arn = aws_ecs_task_definition.job.arn
      launch_type         = "FARGATE"
      network_configuration {
        subnets          = [aws_subnet.public.id]
        security_groups  = [aws_security_group.job.id]
        assign_public_ip = true
      }
    }

    # If AWS can't accept the request to start, try again for up to an hour. This
    # doesn't rerun a job that started and then failed.
    retry_policy {
      maximum_retry_attempts       = 5
      maximum_event_age_in_seconds = 3600
    }
  }
}
