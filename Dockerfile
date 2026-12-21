FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY tagger tagger
COPY web web
COPY models models
COPY images images

ENV HF_HOME=/opt/hf TAGGER_CORRECTIONS=/data/corrections.csv
# Fetch the backbone at build time so the container starts ready.
RUN python -c "from tagger.embed import Embedder; Embedder()"
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "tagger.api:app", "--host", "0.0.0.0", "--port", "8000"]
