# Outlier Quarantine API — standard-library-only Python service.
# No pip dependencies are needed, which keeps the image small and the
# steady-state RSS well under the 48 MiB target.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    LISTEN_PORTS=8000,8080,5000,3000

WORKDIR /app

# The service only imports the Python standard library; copy the package.
COPY quarantine /app/quarantine

EXPOSE 8000 8080 5000 3000

HEALTHCHECK --interval=10s --timeout=4s --start-period=5s --retries=6 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3); sys.exit(0 if r.status == 200 else 1)"

# `python -m quarantine.server` reads HOST / LISTEN_PORTS / PORT.
CMD ["python", "-m", "quarantine.server"]
