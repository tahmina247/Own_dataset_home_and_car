FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR / own_data_app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    gcc \
    g++ \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


RUN pip install --no-cache-dir \
    torch==2.2.0+cpu \
    torchvision==0.17.0+cpu \
    -f https://download.pytorch.org/whl/torch_stable.html


COPY req.txt .
RUN pip install --no-cache-dir -r req.txt

COPY nginx/nginx.conf /etc/nginx/conf.d/

COPY main.py .
COPY own_dataset_model.pth .
COPY dataset_classes.pth .


EXPOSE 8000

CMD ["uvicorn", "main:check_home_car", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]


