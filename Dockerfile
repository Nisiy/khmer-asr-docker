FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/cache/huggingface
ENV PIP_DEFAULT_TIMEOUT=1000
ENV PIP_RETRIES=10

# Install CPU PyTorch
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .

# Copy trained LoRA checkpoint
COPY checkpoint-618 ./checkpoint-618

EXPOSE 7860

CMD ["python", "app.py"]