# The gateway's container image: small Python image + 4 libraries + app.py
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .

EXPOSE 9000
# keys and settings come from environment variables at run time, never baked into the image
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
