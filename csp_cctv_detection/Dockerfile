FROM python:3.11-slim

# Installation des dépendances système pour OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copie et installation des dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du reste du projet
COPY . .

# Configuration des variables d'environnement
ENV PYTHONPATH=.
ENV PYTHONUNBUFFERED=1

# Exposition du port du Dashboard
EXPOSE 8050

# Lancement de l'application
CMD ["python", "app/dashboard.py", "--host", "0.0.0.0", "--port", "8050"]
