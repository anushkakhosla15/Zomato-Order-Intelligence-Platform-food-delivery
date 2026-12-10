FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["sh", "-c", "python -m scripts.partD_build_index && python -m scripts.partD_evaluate --settings-only && exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"]
