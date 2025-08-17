ARG PYTHON_VERSION=3.12.4
# Build stage 1: Installing dependencies with uv
FROM python:${PYTHON_VERSION}-slim as builder

# Checkout and install dagster libraries needed to run the gRPC server
# exposing your repository to dagit and dagster-daemon, and to load the DagsterInstance
RUN pip install --upgrade pip
RUN pip install uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev


# Build stage 2: Runtime code for datadriven
FROM python:${PYTHON_VERSION}-slim as datadriven

# Copy venv libraries from builder
ENV VIRTUAL_ENV=/app/.venv

COPY --from=builder ${VIRTUAL_ENV} ${VIRTUAL_ENV}

# Add repository code
WORKDIR ${APP_DIR}
COPY . ${APP_DIR}

ENV PATH=${VIRTUAL_ENV}/bin:$PATH
ENV PYTHONPATH=${APP_DIR}

# Expose a port
EXPOSE 4000

CMD ["dagster", "api", "grpc", "-h", "0.0.0.0", "-p", "4000", "-m", "processing"]
