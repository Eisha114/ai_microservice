# ============================================================================
# BLACK BOX INTERROGATION — Architectural Notes
# ============================================================================
# 1. VM vs Container (Hypervisor Overhead): VMs virtualize hardware, each
#    running a full Guest OS on a Hypervisor -> GBs, slow boot. Containers
#    share the Host OS kernel via the Docker Daemon -> no hypervisor,
#    no guest kernel -> MBs, millisecond startup.
# 2. Linux Namespaces (PID, NET, IPC): PID namespace gives each container
#    its own process tree (its process 1, invisible from other containers).
#    NET namespace gives its own network stack/ports. IPC namespace
#    isolates shared memory/message queues per container.
# 3. Layer Caching (O(N) -> O(1)): requirements.txt is copied and installed
#    BEFORE app code. Editing main.py only invalidates later layers; the
#    pip-install layer's hash stays the same, so Docker reuses it from
#    cache instead of reinstalling all dependencies every build.
# ============================================================================

# ---------- Stage 1: Builder ----------
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.11-slim

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /root/.local /home/appuser/.local
COPY main.py .
COPY model/ ./model/
COPY data/ ./data/

RUN chown -R appuser:appuser /app
USER appuser

ENV PATH=/home/appuser/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]