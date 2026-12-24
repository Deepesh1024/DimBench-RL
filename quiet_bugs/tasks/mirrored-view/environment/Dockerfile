FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libxrender1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --root-user-action=ignore cadquery==2.8.0 cadquery-ocp==7.9.3.1.1 matplotlib==3.11.2 pillow==13.0.0 numpy==2.5.5
RUN useradd -m -u 1000 agent && install -d -o agent -g agent /app
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /app
COPY --chown=agent:agent repo/ /app/
