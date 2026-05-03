FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["sh", "-c", \
     "python src/preprocessing/data_loader.py && \
      python src/preprocessing/cleaner.py && \
      python src/preprocessing/feature_engineering.py && \
      python src/models/train.py && \
      gunicorn -w 4 -b 0.0.0.0:5000 'src.api.app:app'"]
