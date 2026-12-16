FROM python:3.12-slim
WORKDIR /app
COPY playground/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY benchmarks /app/benchmarks
COPY playground /app/playground
EXPOSE 8000
CMD ["python","-m","uvicorn","playground.app:app","--host","0.0.0.0","--port","8000"]
