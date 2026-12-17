FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Bobot model diambil dari GitHub Release, tidak disimpan di repo
ARG MODEL_URL=https://github.com/Schweinz/Multi-Chanel-Spektogram-Fusion_verAdvanced/releases/download/Bobot/best_B4_opsiC.keras
RUN mkdir -p models/pretrained && curl -fL -o models/pretrained/best_B4_opsiC.keras "$MODEL_URL"
ENV SER_BASE_DIR=/app
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
