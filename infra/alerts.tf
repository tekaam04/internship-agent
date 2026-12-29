# Two emails: "the job failed", and "nothing was published for a day". The second
# also catches a job that never started, which the first can't see.

resource "aws_sns_topic" "alerts" {
  name = "${local.name}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email # AWS emails a link that must be clicked first
}

data "aws_iam_policy_document" "alerts" {
  statement {
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com", "cloudwatch.amazonaws.com"]
    }
  }
}

resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.alerts.json
}

# --- 1. the job failed ----------------------------------------------------------------
# ECS announces every job that stops. This picks ours, when it ended with an error
# or could not start (for example, when its image is missing).
resource "aws_cloudwatch_event_rule" "failed" {
  name        = "${local.name}-failed"
  description = "The daily job stopped with an error or never started"
  event_pattern = jsonencode({
    source      = ["aws.ecs"]
    detail-type = ["ECS Task State Change"]
    detail = {
      clusterArn = [aws_ecs_cluster.main.arn]
      lastStatus = ["STOPPED"]
      "$or" = [
        { containers = { exitCode = [{ "anything-but" = 0 }] } },
        { stopCode = ["TaskFailedToStart"] },
      ]
    }
  })
}

resource "aws_cloudwatch_event_target" "failed" {
  rule       = aws_cloudwatch_event_rule.failed.name
  arn        = aws_sns_topic.alerts.arn
  depends_on = [aws_sns_topic_policy.alerts]

  input_transformer {
    input_paths = {
      time   = "$.time"
      reason = "$.detail.stoppedReason"
    }
    input_template = "\"The internship board's daily job failed at <time>. The previous board is still up. Reason from AWS: <reason>. To see the job's own message, run: aws logs tail ${aws_cloudwatch_log_group.job.name} --since 1d\""
  }
}

# --- 2. nothing was published ---------------------------------------------------------
# Count the job's {"result": "published", ...} log lines.
resource "aws_cloudwatch_log_metric_filter" "published" {
  name           = "${local.name}-published"
  log_group_name = aws_cloudwatch_log_group.job.name
  pattern        = "{ $.result = \"published\" }"

  metric_transformation {
    namespace = "InternshipBoard"
    name      = "Published"
    value     = "1"
  }
}

# Email when each of the last 26 hours had none. It is 26 and not 24 because runs
# don't end at the same minute, and one day a year has 25 hours.
resource "aws_cloudwatch_metric_alarm" "nothing_published" {
  alarm_name          = "${local.name}-nothing-published"
  alarm_description   = "No internship board was published in the last 26 hours. Check that the 8:00 schedule is on and look at the job's log."
  namespace           = "InternshipBoard"
  metric_name         = "Published"
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 26
  datapoints_to_alarm = 26
  comparison_operator = "LessThanThreshold"
  threshold           = 1
  treat_missing_data  = "breaching" # an hour with no log line counts as "nothing published"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  depends_on          = [aws_sns_topic_policy.alerts]
}
