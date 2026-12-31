# Anonymous visitor counts. The page asks for count.txt when it opens and when a
# posting is opened (see "anonymous counts" in site/index.html). CloudFront writes
# each request to a private bucket, and scripts/visits.py adds them up.

resource "aws_s3_bucket" "visits" {
  bucket_prefix = "${local.name}-visits-"
}

resource "aws_s3_bucket_public_access_block" "visits" {
  bucket                  = aws_s3_bucket.visits.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Keep about 13 months, so a season can be compared with the one before.
resource "aws_s3_bucket_lifecycle_configuration" "visits" {
  bucket = aws_s3_bucket.visits.id

  rule {
    id     = "drop-old-logs"
    status = "Enabled"
    filter {}
    expiration {
      days = 400
    }
  }
}

# Only AWS's log service may write here, and only for this account.
data "aws_iam_policy_document" "visits" {
  statement {
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.visits.arn}/*"]
    principals {
      type        = "Service"
      identifiers = ["delivery.logs.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
    condition {
      test     = "ArnLike"
      variable = "aws:SourceArn"
      values   = ["arn:aws:logs:us-east-1:${data.aws_caller_identity.current.account_id}:delivery-source:*"]
    }
  }
}

resource "aws_s3_bucket_policy" "visits" {
  bucket     = aws_s3_bucket.visits.id
  policy     = data.aws_iam_policy_document.visits.json
  depends_on = [aws_s3_bucket_public_access_block.visits]
}

# From CloudFront, to the bucket. AWS keeps CloudFront's log settings in us-east-1
# only, wherever the bucket is.
resource "aws_cloudwatch_log_delivery_source" "visits" {
  region       = "us-east-1"
  name         = "${local.name}-visits"
  log_type     = "ACCESS_LOGS"
  resource_arn = aws_cloudfront_distribution.site.arn
}

resource "aws_cloudwatch_log_delivery_destination" "visits" {
  region        = "us-east-1"
  name          = "${local.name}-visits"
  output_format = "json"

  delivery_destination_configuration {
    destination_resource_arn = aws_s3_bucket.visits.arn
  }
}

resource "aws_cloudwatch_log_delivery" "visits" {
  region                   = "us-east-1"
  delivery_source_name     = aws_cloudwatch_log_delivery_source.visits.name
  delivery_destination_arn = aws_cloudwatch_log_delivery_destination.visits.arn
  depends_on               = [aws_s3_bucket_policy.visits]

  # This list is the privacy promise on the page. Left out, AWS would also save the
  # visitor's IP address, browser, and the site they came from. A test checks it.
  record_fields = ["date", "time", "cs-uri-stem", "cs-uri-query", "sc-status"]
}
