#!/bin/bash
# deploy.sh - put the public internship board on AWS, and run or check its daily job.
#
#   scripts/deploy.sh                 update AWS (shows the plan and asks first), the image, and the page
#   scripts/deploy.sh run [options]   start one run now and wait for it; options go to publish.py (--force)
#   scripts/deploy.sh status          how the runs of the last 3 days ended
#   scripts/deploy.sh visits          visitors, visits, and postings opened, by week and day
#
# Sign in first with: aws login. The README has the one-time setup.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
NAME="internship-board"
LOGS="/$NAME/job"
export AWS_REGION="us-east-2" AWS_PAGER=""

tf() { terraform -chdir="$REPO/infra" "$@"; }

deploy() {
  local file image bucket
  for file in backend.hcl terraform.tfvars; do
    [ -f "$REPO/infra/$file" ] || { echo "infra/$file is missing. See \"Put it on AWS\" in the README." >&2; exit 1; }
  done
  docker info >/dev/null 2>&1 || { echo "Docker is not running. Open Docker Desktop first." >&2; exit 1; }

  echo "== 1 of 3: AWS setup"
  tf init -input=false -backend-config=backend.hcl >/dev/null
  tf apply

  echo "== 2 of 3: image"
  image="$(tf output -raw image_repository)"
  docker build --platform linux/arm64 --provenance=false -t "$image:latest" "$REPO"
  aws ecr get-login-password | docker login --username AWS --password-stdin "${image%%/*}"
  docker push "$image:latest"

  echo "== 3 of 3: page"
  bucket="$(tf output -raw bucket)"
  aws s3 cp "$REPO/site/index.html" "s3://$bucket/index.html" \
    --content-type "text/html; charset=utf-8" --cache-control "public, max-age=300"
  aws s3 cp "$REPO/site/count.txt" "s3://$bucket/count.txt" --content-type "text/plain" # the page asks for it to count a visit
  echo "Done: $(tf output -raw site_url) (changes can take 5 minutes to show)"
}

run() {
  local overrides task code
  # The options as JSON, so spaces and quotes in them are safe.
  overrides="$(python3 -c 'import json, sys
print(json.dumps({"containerOverrides": [{"name": "job", "command": sys.argv[1:]}] if sys.argv[1:] else []}))' "$@")"
  task="$(aws ecs run-task --cluster "$NAME" --task-definition "$NAME" --launch-type FARGATE \
    --network-configuration "$(tf output -raw network)" --overrides "$overrides" \
    --query 'tasks[0].taskArn' --output text)"
  [ "$task" != "None" ] || { echo "AWS could not start the job." >&2; exit 1; }
  task="${task##*/}"
  echo "Started run $task. Waiting for it to end (a few minutes)."
  # Up to 20 minutes: the job stops itself after 15.
  aws ecs wait tasks-stopped --cluster "$NAME" --tasks "$task" ||
    aws ecs wait tasks-stopped --cluster "$NAME" --tasks "$task"
  aws logs get-log-events --log-group-name "$LOGS" --log-stream-name "run/job/$task" \
    --limit 5 --query 'events[].message' --output text | tr '\t' '\n' || true
  code="$(aws ecs describe-tasks --cluster "$NAME" --tasks "$task" \
    --query 'tasks[0].containers[0].exitCode' --output text)"
  echo "Exit code: $code"
  [ "$code" = "0" ]
}

status() {
  aws logs filter-log-events --log-group-name "$LOGS" --filter-pattern '{ $.result = * }' \
    --start-time "$(( ($(date +%s) - 3 * 86400) * 1000 ))" --output json |
    python3 -c 'import datetime, json, sys
events = json.load(sys.stdin)["events"]
for event in events:
    ended = datetime.datetime.fromtimestamp(event["timestamp"] / 1000)
    print(f"{ended:%a %b %d %H:%M}  " + event["message"].strip())
print(f"{len(events)} runs reported a result in the last 3 days.")'
}

visits() {
  local logs
  logs="$(mktemp -d)"
  trap "rm -rf '$logs'" EXIT
  aws s3 cp "s3://$(tf output -raw visits_bucket)/" "$logs" --recursive --only-show-errors
  curl -sf --compressed "$(tf output -raw site_url)/board.json" -o "$logs/board.json" || true # for the postings' names
  python3 "$REPO/scripts/visits.py" "$logs"
}

case "${1:-deploy}" in
  deploy) deploy ;;
  run) shift; run "$@" ;;
  status) status ;;
  visits) visits ;;
  *) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
