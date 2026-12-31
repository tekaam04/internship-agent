# The website: a private bucket holding the page and its data, and CloudFront,
# which is the only thing allowed to read it and gives it an HTTPS address.

resource "aws_s3_bucket" "site" {
  bucket_prefix = "${local.name}-" # AWS adds random digits: bucket names are shared worldwide
}

resource "aws_s3_bucket_public_access_block" "site" {
  bucket                  = aws_s3_bucket.site.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# Keep replaced files, so a bad board or page can be put back...
resource "aws_s3_bucket_versioning" "site" {
  bucket = aws_s3_bucket.site.id
  versioning_configuration {
    status = "Enabled"
  }
}

# ...but only for 30 days, so storage doesn't grow without end.
resource "aws_s3_bucket_lifecycle_configuration" "site" {
  bucket     = aws_s3_bucket.site.id
  depends_on = [aws_s3_bucket_versioning.site]

  rule {
    id     = "drop-replaced-files"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

# Only our own CloudFront address may read, and only the three files visitors need.
data "aws_iam_policy_document" "site" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.site.arn}/index.html", "${aws_s3_bucket.site.arn}/board.json", "${aws_s3_bucket.site.arn}/count.txt"]
    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = [aws_cloudfront_distribution.site.arn]
    }
  }
}

resource "aws_s3_bucket_policy" "site" {
  bucket     = aws_s3_bucket.site.id
  policy     = data.aws_iam_policy_document.site.json
  depends_on = [aws_s3_bucket_public_access_block.site]
}

# How CloudFront proves to S3 who it is: it signs each request.
resource "aws_cloudfront_origin_access_control" "site" {
  name                              = local.name
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

# Keep copies for 5 minutes at most, so a new board or page shows up soon.
resource "aws_cloudfront_cache_policy" "five_minutes" {
  name        = "${local.name}-five-minutes"
  min_ttl     = 0
  default_ttl = 300
  max_ttl     = 300

  parameters_in_cache_key_and_forwarded_to_origin {
    enable_accept_encoding_gzip   = true
    enable_accept_encoding_brotli = true
    cookies_config {
      cookie_behavior = "none"
    }
    headers_config {
      header_behavior = "none"
    }
    query_strings_config {
      query_string_behavior = "none"
    }
  }
}

# Instructions to the visitor's browser that limit what the page can do.
resource "aws_cloudfront_response_headers_policy" "site" {
  name = local.name

  security_headers_config {
    # Always use HTTPS here.
    strict_transport_security {
      access_control_max_age_sec = 31536000
      override                   = true
    }
    # Run only the page's own code and load only our own data (the same rule as
    # in index.html), and don't let another site show this page inside its own.
    content_security_policy {
      content_security_policy = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
      override                = true
    }
    frame_options {
      frame_option = "DENY"
      override     = true
    }
    # Don't guess file types.
    content_type_options {
      override = true
    }
    # Don't tell other sites which page a visitor came from.
    referrer_policy {
      referrer_policy = "no-referrer"
      override        = true
    }
  }

  # Search engines: leave this out. The page says so too; this also covers board.json.
  custom_headers_config {
    items {
      header   = "X-Robots-Tag"
      value    = "noindex"
      override = true
    }
  }
}

resource "aws_cloudfront_distribution" "site" {
  comment             = local.name
  enabled             = true
  is_ipv6_enabled     = true
  http_version        = "http2and3"
  default_root_object = "index.html"
  price_class         = "PriceClass_100" # North America and Europe: the cheapest set of locations

  origin {
    origin_id                = "bucket"
    domain_name              = aws_s3_bucket.site.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.site.id
  }

  default_cache_behavior {
    target_origin_id           = "bucket"
    allowed_methods            = ["GET", "HEAD"]
    cached_methods             = ["GET", "HEAD"]
    viewer_protocol_policy     = "redirect-to-https"
    compress                   = true
    cache_policy_id            = aws_cloudfront_cache_policy.five_minutes.id
    response_headers_policy_id = aws_cloudfront_response_headers_policy.site.id
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true # the free ...cloudfront.net address
  }
}
