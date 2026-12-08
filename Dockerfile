FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir ".[cloud]"
EXPOSE 8000
CMD ["uvicorn", "convokb.api:app", "--host", "0.0.0.0", "--port", "8000"]
