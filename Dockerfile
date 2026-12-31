FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
COPY scripts ./scripts

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .

RUN python -m twolane prepare \
    && python -m twolane train \
    && python -m twolane evaluate --model popularity \
    && python -m twolane evaluate --model two-tower \
    && python -m twolane evaluate --model ranked

EXPOSE 8000

CMD ["python", "-m", "twolane", "serve", "--host", "0.0.0.0", "--port", "8000"]
