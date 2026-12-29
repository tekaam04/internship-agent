# The image for the daily job (publish.py). Built for ARM64, like Fargate's cheaper
# processors and Apple's: docker build --platform linux/arm64 -t internship-board .

# Step 1: install the one package the job needs, at the versions in uv.lock.
FROM python:3.14-slim AS packages
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group publish --no-python-downloads

# Step 2: the image that runs. uv and the build files stay behind in step 1.
FROM python:3.14-slim
WORKDIR /app
COPY --from=packages /app/.venv .venv
# .dockerignore decides which files these are.
COPY *.py ./
# The job doesn't run as root, and may write only its downloads and the dry run's board.
RUN useradd --system --no-create-home job && mkdir data site && chown job data site
USER job
# New York's date, so a run late in the evening isn't filed under tomorrow.
ENV PATH=/app/.venv/bin:$PATH TZ=America/New_York PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Fargate has no time limit of its own. After 15 minutes this stops the job with
# exit code 124, which counts as a failure and sends the email.
ENTRYPOINT ["timeout", "--kill-after=10", "900", "python", "publish.py"]
