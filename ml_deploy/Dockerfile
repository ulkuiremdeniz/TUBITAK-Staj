# Python imajı al
FROM python:3.11

# Çalışma klasörü oluştur
WORKDIR /app

# Gereksinimleri kopyala ve kur
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Proje dosyalarını kopyala
COPY . .

# FastAPI ve Streamlit portlarını expose et
EXPOSE 8000
EXPOSE 8501

# Container açıldığında hem FastAPI hem Streamlit'i başlat
# & işareti ile arka planda çalıştırıyoruz
CMD uvicorn app2:app --host 0.0.0.0 --port 8000 & \
    streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
