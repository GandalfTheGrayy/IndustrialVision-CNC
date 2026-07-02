# IndustrialVision-CNC — Industrial Surface Defect Classification System

[![Python Version](https://img.shields.io/badge/Python-v3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/Deep%20Learning-TensorFlow%20%2F%20Keras-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An advanced **Computer Vision and Deep Learning industrial quality control system** designed to automatically classify steel sheet surface defects. Trained on the famous **NEU-DET (Northeastern University Surface Defect Database)** dataset, the system leverages a **MobileNetV2** transfer learning model optimized for low-latency, edge-computing deployments.

The project features:
1. **Model Pipeline:** Training and verification scripts with image augmentations, early stopping mechanisms, learning rate decay schedulers, confusion matrix plotters, and performance evaluations.
2. **Dashboard UI:** A user-friendly **Streamlit** web application to upload steel plate imagery, display defect classes, confidence scores, and analyze model predictions.

---

Çelik sac yüzeylerindeki üretim kusurlarını otomatik olarak sınıflandırmak için geliştirilmiş **Derin Öğrenme / Bilgisayarlı Görü sistemidir**. Sektörde yaygın olarak kullanılan **NEU-DET (Northeastern University Surface Defect Database)** veri setini temel alan bu proje, düşük gecikmeli çalışabilmesi için **MobileNetV2** Transfer Learning (aktarımlı öğrenme) mimarisini kullanır.

Sistem bileşenleri:
1. **Model Hattı:** Veri artırma (data augmentation), erken durdurma (early stopping), öğrenme oranı sönümleyicileri, hata matrisi (confusion matrix) çizimi ve sınıflandırma raporu üreten eğitim/doğrulama kodları.
2. **Kullanıcı Arayüzü:** Çelik levha görsellerini yükleyip hata sınıflarını (kazıma, çatlak, oyulma vb.) ve modelin güven skorunu canlı analiz eden **Streamlit** web uygulaması.

---

## 📋 Table of Contents / İçindekiler
- [Features / Özellikler](#-features--ozellikler)
- [Defect Classes / Yüzey Hata Sınıfları](#-defect-classes--yuzey-hata-siniflari)
- [Directory Structure / Klasör Yapısı](#-directory-structure--klasor-yapisi)
- [Getting Started / Kurulum ve Başlangıç](#-getting-started--kurulum-ve-baslangic)

---

## 🌟 Features / Özellikler

### 🇬🇧 English (Global Portfolio Layout)
* **MobileNetV2 Transfer Learning:** Retrained final dense layers on top of pre-trained ImageNet weights for highly accurate feature extractions.
* **Balanced Dataset Pipeline:** Built-in ImageDataGenerator performing rescale, rotation, shifts, shearing, zoom, and horizontal flips.
* **Callbacks Optimization:** Implements `EarlyStopping` and `ReduceLROnPlateau` parameters to prevent overfitting.
* **Evaluation & Reports:** Generates confusion matrix graphs, recall metrics, and writes structured validation outputs.
* **Streamlit UI Dashboard:** Real-time upload interface displaying class predictions alongside confidence bars.
* **Comprehensive Project Report:** Detailed documentation including training benchmarks inside [CNC_Hata_Tespit_Rapor.md](file:///CNC_Hata_Tespit_Rapor.md).

### 🇹🇷 Türkçe
* **MobileNetV2 Aktarımlı Öğrenme:** Hazır ImageNet ağırlıkları üzerine yeni sınıflandırma katmanları ekleyerek yüksek doğrulukta yüzey taraması.
* **Gelişmiş Veri Ön İşleme:** Dönüş açısı, kaydırma, kırkma, yakınlaştırma ve yatay çevirme yöntemleriyle veri çeşitlendirmesi.
* **Eğitim Kontrolcüleri:** Aşırı öğrenmeyi engelleyen Erken Durdurma (`EarlyStopping`) ve Öğrenme Oranı Azaltıcı (`ReduceLROnPlateau`) geri çağırımları.
* **Metrik Analizleri:** Sınıflandırma raporu ve hata matrisi (`confusion_matrix`) ile model performans ölçümleri.
* **Streamlit Arayüzü:** Canlı görsel yükleme ve tahmin edilen hata sınıflarını güven oranlarıyla birlikte listeleme paneli.
* **Detaylı Rapor Dokümanı:** Eğitim sonuçlarını, test başarı grafiklerini ve metrikleri özetleyen [CNC_Hata_Tespit_Rapor.md](file:///CNC_Hata_Tespit_Rapor.md) dosyası.

---

## 🔍 Defect Classes / Yüzey Hata Sınıfları
The system identifies **6 distinct types of defects** present in steel manufacturing:
1. `crazing` (Çatlak / İnce yarıklar)
2. `inclusion` (Yabancı madde birikimi)
3. `patches` (Leke / Yama kusurları)
4. `pitted_surface` (Karıncalanma / Çukurlaşmış yüzeyler)
5. `rolled-in_scale` (Haddeleme tufali / Yüzey katman kırılmaları)
6. `scratches` (Çizikler)

---

## 🏗️ Directory Structure / Klasör Yapısı

```
cnc üretim hata tespit/
├── .gitignore                  # Excludes compiled cache and configs
├── README.md                   # Premium bilingual documentation
├── CNC_Hata_Tespit_Rapor.md    # Detailed defect detection training report
│
├── cnc_defect_detection.py     # Main model training and metrics script
├── web_arayuz.py               # Streamlit web dashboard application
│
├── NEU-DET/                    # Standard dataset folder
│   ├── train/images/           # Categorized training image directories
│   └── validation/images/      # Categorized validation image directories
│
└── output/                     # Generated charts and saved models
    ├── class_distribution.png  # Training class distribution chart
    ├── confusion_matrix.png    # Validation classification confusion matrix
    ├── training_history.png    # Loss/accuracy epochs chart
    └── cnc_defect_model.h5     # Pre-compiled TensorFlow saved model
```

---

## 🚀 Getting Started / Kurulum ve Başlangıç

### Prerequisites / Gereksinimler
* Python 3.10 or higher
* pip (Python Package Installer)

---

### Step 1: Install Dependencies / Bağımlılıkları Yükleyin
Install TensorFlow, Streamlit, Scikit-learn, and visual packages:
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn streamlit
```

---

### Step 2: Train Defect Classifier / Modeli Eğitin
Execute the primary training script to evaluate the NEU-DET datasets:
```bash
python cnc_defect_detection.py
```
*Outputs, statistics reports, and the compiled `cnc_defect_model.h5` model will be saved inside the `output/` directory.*

---

### Step 3: Launch Streamlit Dashboard / Arayüzü Başlatın
Run the Streamlit application server locally:
```bash
streamlit run web_arayuz.py
```
*Access the interface on `http://localhost:8501` to test the defect detector on sample steel sheet images.*

---
Developed by **[GandalfTheGrayy](https://github.com/GandalfTheGrayy)**. Licensed under MIT.
