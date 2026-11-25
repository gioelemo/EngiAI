# Python version — keep default in sync with .python-version.
# Override at build time with: docker build --build-arg PYTHON_VERSION=$(cat .python-version) .
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

# Set working directory (Streamlit requires non-root directory)
WORKDIR /app

# Install system dependencies including Node.js for custom component
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    postgresql-client \
    openssh-client \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# uv installs exactly the versions uv.lock pins. The same uv as CI's
# (.github/actions/install-locked); tests/test_scripts/test_lockfile.py keeps
# the two equal.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

# Copy only dependency files first for better layer caching
COPY pyproject.toml uv.lock ./

# The cad extra is the STEP export's OpenCascade; it loads libGL.so.1 on import,
# which is what libgl1 above is for -- without it, `import OCP` fails.
# --frozen installs the lock as committed: CI's --locked install already fails
# a pull request whose lock is out of date. The project itself goes in without
# dependencies, as `pip install ".[cad]"` put it there before.
# --compile-bytecode writes the .pyc files pip wrote by default (~570 MB);
# without them each fresh container compiles its imports on first start.
RUN uv export --frozen --no-emit-project --extra cad --format requirements.txt \
        -o /tmp/locked-requirements.txt \
 && uv pip install --system --no-cache --compile-bytecode -r /tmp/locked-requirements.txt \
 && uv pip install --system --no-cache --no-deps .

# Copy the rest of the application
COPY . .

# Copy and set permissions for entrypoint script
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Expose Streamlit port
EXPOSE 8501

# Configure health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Set environment variable for Streamlit
ENV PYTHONPATH=/app:/app/services
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Use custom entrypoint to set up SSH, then run Streamlit
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
