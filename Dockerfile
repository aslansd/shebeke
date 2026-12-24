FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8776
CMD ["shebeke", "serve", "--host", "0.0.0.0", "--port", "8776"]
