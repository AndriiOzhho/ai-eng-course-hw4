# The service of the agent. The search models and the vectors of the corpus are built into the image, so a container
# starts in seconds and needs the network only for the model of the agent.
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# 1. libraries: this layer is reused until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# the service does not run as root; it writes only into output/ (and the model cache at build time)
RUN useradd --create-home app && mkdir output .models && chown app:app output .models
USER app

# 2. the search models (about 150 MB) and the vectors of the corpus: reused until the search or the corpus changes
COPY src/search.py src/
COPY data/ data/
RUN python -c "import sys; sys.path.insert(0, 'src'); import search as S; \
    S.Index(S.load_chunks()).search('hybrid+rerank', 'warm up', S.Filters(groups=('public',)))"

# 3. the code, which changes most often
COPY src/ src/
COPY prompts/ prompts/
COPY config.toml main.py ./

# the models are in the image: never ask Hugging Face again
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
# exec form: the server gets the stop signal itself and closes its connections
CMD ["python", "-m", "uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
