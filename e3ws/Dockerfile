FROM python:3.10-slim

# The models were pickled with xgboost 1.6.1 / scikit-learn 1.1.1 (the upstream pins).
# Python 3.10 is the newest interpreter those wheels exist for; the proxy runs 3.12,
# which is why this service is its own container.
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY e3ws_service.py .
COPY fetch_models.py .
COPY functions ./functions
RUN python fetch_models.py
EXPOSE 8799
CMD ["python", "e3ws_service.py", "--host", "0.0.0.0", "--port", "8799"]
