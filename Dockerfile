FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch versión CPU (ligero y rápido para Railway)
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cargar el modelo LAION-CLAP en la imagen para arranque instantáneo
RUN python -c "from transformers import ClapModel, ClapProcessor; ClapProcessor.from_pretrained('laion/clap-htsat-unfused'); ClapModel.from_pretrained('laion/clap-htsat-unfused')"

COPY . .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
