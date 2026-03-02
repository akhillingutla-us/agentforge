FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY agentforge/ agentforge/
COPY dashboard/ dashboard/

# Expose port
EXPOSE 8000

# Run the API
CMD ["uvicorn", "agentforge.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
