# 🧠 Brain Tumor MRI Classification with ResNet-50

Bu proje, manyetik rezonans görüntüleri (MRI) üzerinden beyin tümörlerini tespit etmek ve sınıflandırmak amacıyla geliştirilmiş bir **Derin Öğrenme (Deep Learning)** çalışmasıdır.

## 🎯 Proje Özeti
* **Veri Seti:** Kaggle Brain Tumor MRI Dataset (Glioma, Meningioma, Pituitary, No Tumor)
* **Model:** ResNet-50 (Transfer Learning)
* **Başarı:** Test Accuracy: **%99.16** | Macro-F1: **%99.12**
* **Arayüz:** Gradio ile canlı tahmin sistemi

## 🚀 Özellikler ve İş Akışı

### 1. Veri Ön İşleme (Preprocessing)
* Görüntüler yeniden boyutlandırıldı ve RGB formatına dönüştürüldü.
* **CLAHE** (Contrast Limited Adaptive Histogram Equalization) ile kontrast iyileştirildi.
* Veri seti Eğitim (%85), Doğrulama (%15) ve Test olarak ayrıldı.
* Normalizasyon için veri setinin Mean ve Std değerleri hesaplandı.

### 2. Model Eğitimi (Training)
* **Mimari:** ResNet-50
* **Optimizer:** AdamW
* **Loss Function:** CrossEntropyLoss
* **Scheduler:** CosineAnnealingLR
* **Augmentation:** RandomCrop, RandomRotation, HorizontalFlip teknikleri ile modelin genelleme yeteneği artırıldı.

### 3. Sonuçlar ve Analiz
Eğitim sonucunda modelin doğrulama seti üzerindeki performansı:
* **Val Accuracy:** %98.6
* **Test Accuracy:** %99.16

> **Hata Analizi:** Yapılan analizlerde modelin en çok *Glioma* ve *Meningioma* sınıflarını birbiriyle karıştırdığı, ancak yüksek güven skoruna (confidence > 0.95) sahip tahminlerde hatanın minimal olduğu gözlemlendi.

## 💻 Nasıl Çalıştırılır?

1. **Gerekli Kütüphaneleri Yükleyin:**
   
   pip install -r requirements.txt

2.Modeli Eğitin (Opsiyonel):

   python src/train_cls.py


3.Canlı Demoyu Başlatın (Gradio):

   python app.py   


📊 Örnek Çıktılar (Gradio Demo)

Kullanıcı MRI görüntüsünü yüklediğinde model anlık olarak sınıf tahmini ve olasılık değerlerini sunar.



Geliştirici: Zehra Gündüz - AIHEXA Staj Projesi



---   