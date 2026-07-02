"""
CNC Üretim Hatası Tespit Sistemi
NEU-DET veri seti kullanılarak görüntü sınıflandırma
Hızlı eğitim için MobileNetV2 transfer learning kullanıldı
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime

# TensorFlow ve Keras kütüphaneleri
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU mevcut mu: {len(tf.config.list_physical_devices('GPU')) > 0}")

# Veri seti yolları
BASE_DIR = Path(r"c:\Users\Muharrem Pehlevan\OneDrive\Masaüstü\cnc üretim hata tespit")
DATASET_DIR = BASE_DIR / "NEU-DET"
TRAIN_DIR = DATASET_DIR / "train" / "images"
VAL_DIR = DATASET_DIR / "validation" / "images"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Hiperparametreler (HI İÇİN OPTİMİZE EDİLDİ)
IMG_SIZE = (128, 128)  # Daha küçük boyut = daha hızlı
BATCH_SIZE = 32
EPOCHS = 15  # Hızlı eğitim için az epoch
LEARNING_RATE = 0.001

print("\n" + "="*60)
print("CNC ÜRETİM HATASI TESPİT SİSTEMİ")
print("="*60)

# 1. VERİ SETİ ANALİZİ
print("\n1. VERİ SETİ ANALİZİ")
print("-" * 60)

classes = sorted(os.listdir(TRAIN_DIR))
print(f"Tespit edilen sınıflar: {classes}")
print(f"Toplam sınıf sayısı: {len(classes)}")

# Her sınıftaki görüntü sayısı
train_counts = {}
val_counts = {}

for cls in classes:
    train_count = len(list((TRAIN_DIR / cls).glob("*.jpg")))
    val_count = len(list((VAL_DIR / cls).glob("*.jpg")))
    train_counts[cls] = train_count
    val_counts[cls] = val_count
    print(f"  {cls:20s} - Train: {train_count:3d}, Validation: {val_count:3d}")

print(f"\nToplam eğitim görüntüsü: {sum(train_counts.values())}")
print(f"Toplam doğrulama görüntüsü: {sum(val_counts.values())}")

# Sınıf dağılımı grafiği
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.bar(train_counts.keys(), train_counts.values(), color='steelblue', alpha=0.8)
ax1.set_title('Eğitim Seti - Sınıf Dağılımı', fontsize=14, fontweight='bold')
ax1.set_xlabel('Hata Türü')
ax1.set_ylabel('Görüntü Sayısı')
ax1.tick_params(axis='x', rotation=45)
ax1.grid(axis='y', alpha=0.3)

ax2.bar(val_counts.keys(), val_counts.values(), color='coral', alpha=0.8)
ax2.set_title('Doğrulama Seti - Sınıf Dağılımı', fontsize=14, fontweight='bold')
ax2.set_xlabel('Hata Türü')
ax2.set_ylabel('Görüntü Sayısı')
ax2.tick_params(axis='x', rotation=45)
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'class_distribution.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Sınıf dağılımı grafiği kaydedildi: {OUTPUT_DIR / 'class_distribution.png'}")
plt.close()

# 2. VERİ ÖN İŞLEME VE ARTIRMA
print("\n2. VERİ ÖN İŞLEME VE ARTIRMA")
print("-" * 60)

# Veri artırma (data augmentation) - eğitim için
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Doğrulama için sadece normalizasyon
val_datagen = ImageDataGenerator(rescale=1./255)

# Veri yükleyiciler
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"✓ Eğitim veri yükleyici hazır: {train_generator.samples} görüntü")
print(f"✓ Doğrulama veri yükleyici hazır: {val_generator.samples} görüntü")
print(f"  Sınıf indeksleri: {train_generator.class_indices}")

# Örnek görüntüleri göster
print("\n3. ÖRNEK GÖRÜNTÜLERİN GÖRSELLEŞTİRİLMESİ")
print("-" * 60)

fig, axes = plt.subplots(2, 6, figsize=(18, 6))
axes = axes.ravel()

sample_batch, sample_labels = next(train_generator)

for i in range(12):
    axes[i].imshow(sample_batch[i])
    class_idx = np.argmax(sample_labels[i])
    class_name = list(train_generator.class_indices.keys())[class_idx]
    axes[i].set_title(class_name, fontsize=10)
    axes[i].axis('off')

plt.suptitle('NEU-DET Veri Seti - Örnek Görüntüler', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'sample_images.png', dpi=300, bbox_inches='tight')
print(f"✓ Örnek görüntüler kaydedildi: {OUTPUT_DIR / 'sample_images.png'}")
plt.close()

# 4. MODEL OLUŞTURMA (MobileNetV2 - HIZLI EĞİTİM)
print("\n4. MODEL OLUŞTURMA - MobileNetV2 Transfer Learning")
print("-" * 60)

# Ön eğitimli MobileNetV2 modelini yükle
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

# Base model'i dondur (fine-tuning yok, hızlı eğitim için)
base_model.trainable = False

# Yeni sınıflandırma katmanları ekle
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(classes), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Model derleme
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"✓ Model oluşturuldu")
print(f"  Base Model: MobileNetV2 (ImageNet ağırlıkları)")
print(f"  Toplam parametre sayısı: {model.count_params():,}")
print(f"  Eğitilebilir parametre: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# 5. MODEL EĞİTİMİ
print("\n5. MODEL EĞİTİMİ")
print("-" * 60)
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}, Learning Rate: {LEARNING_RATE}")
print(f"Eğitim başlıyor...")

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1,
    min_lr=1e-7
)

# Eğitim
start_time = datetime.now()

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

training_time = datetime.now() - start_time
print(f"\n✓ Eğitim tamamlandı!")
print(f"  Toplam eğitim süresi: {training_time}")

# Modeli kaydet
model_path = OUTPUT_DIR / 'cnc_defect_model.h5'
model.save(model_path)
print(f"✓ Model kaydedildi: {model_path}")

# 6. EĞİTİM GRAFİKLERİ
print("\n6. EĞİTİM SONUÇLARININ GÖRSELLEŞTİRİLMESİ")
print("-" * 60)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy grafiği
ax1.plot(history.history['accuracy'], label='Eğitim Accuracy', linewidth=2, marker='o')
ax1.plot(history.history['val_accuracy'], label='Doğrulama Accuracy', linewidth=2, marker='s')
ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(alpha=0.3)

# Loss grafiği
ax2.plot(history.history['loss'], label='Eğitim Loss', linewidth=2, marker='o')
ax2.plot(history.history['val_loss'], label='Doğrulama Loss', linewidth=2, marker='s')
ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'training_history.png', dpi=300, bbox_inches='tight')
print(f"✓ Eğitim grafikleri kaydedildi: {OUTPUT_DIR / 'training_history.png'}")
plt.close()

# 7. MODEL DEĞERLENDİRME
print("\n7. MODEL DEĞERLENDİRME")
print("-" * 60)

# Doğrulama setinde tahminler
val_generator.reset()
predictions = model.predict(val_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = val_generator.classes
class_labels = list(val_generator.class_indices.keys())

# Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_labels, 
            yticklabels=class_labels,
            cbar_kws={'label': 'Sayı'})
plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('Gerçek Sınıf', fontsize=12)
plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"✓ Confusion matrix kaydedildi: {OUTPUT_DIR / 'confusion_matrix.png'}")
plt.close()

# Classification Report
print("\nClassification Report:")
print("=" * 80)
report = classification_report(true_classes, predicted_classes, 
                               target_names=class_labels, 
                               digits=4)
print(report)

# Report'u dosyaya kaydet
report_dict = classification_report(true_classes, predicted_classes, 
                                    target_names=class_labels,
                                    output_dict=True)

with open(OUTPUT_DIR / 'classification_report.txt', 'w', encoding='utf-8') as f:
    f.write("CNC ÜRETİM HATASI TESPİT - CLASSIFICATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(report)

print(f"✓ Classification report kaydedildi: {OUTPUT_DIR / 'classification_report.txt'}")

# Classification report görselleştirme
metrics_df = {
    'Sınıf': class_labels,
    'Precision': [report_dict[cls]['precision'] for cls in class_labels],
    'Recall': [report_dict[cls]['recall'] for cls in class_labels],
    'F1-Score': [report_dict[cls]['f1-score'] for cls in class_labels]
}

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(class_labels))
width = 0.25

bars1 = ax.bar(x - width, metrics_df['Precision'], width, label='Precision', alpha=0.8)
bars2 = ax.bar(x, metrics_df['Recall'], width, label='Recall', alpha=0.8)
bars3 = ax.bar(x + width, metrics_df['F1-Score'], width, label='F1-Score', alpha=0.8)

ax.set_xlabel('Hata Türü', fontsize=12)
ax.set_ylabel('Skor', fontsize=12)
ax.set_title('Sınıf Bazında Model Performansı', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(class_labels, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'performance_metrics.png', dpi=300, bbox_inches='tight')
print(f"✓ Performans metrikleri grafiği kaydedildi: {OUTPUT_DIR / 'performance_metrics.png'}")
plt.close()

# 8. ÖRNEK TAHMİNLER
print("\n8. ÖRNEK TAHMİNLERİN GÖRSELLEŞTİRİLMESİ")
print("-" * 60)

val_generator.reset()
sample_batch, sample_labels = next(val_generator)
sample_predictions = model.predict(sample_batch, verbose=0)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.ravel()

for i in range(12):
    axes[i].imshow(sample_batch[i])
    
    true_idx = np.argmax(sample_labels[i])
    pred_idx = np.argmax(sample_predictions[i])
    
    true_label = class_labels[true_idx]
    pred_label = class_labels[pred_idx]
    confidence = sample_predictions[i][pred_idx] * 100
    
    color = 'green' if true_idx == pred_idx else 'red'
    
    title = f"Gerçek: {true_label}\n"
    title += f"Tahmin: {pred_label}\n"
    title += f"Güven: {confidence:.1f}%"
    
    axes[i].set_title(title, fontsize=9, color=color, fontweight='bold')
    axes[i].axis('off')

plt.suptitle('Model Tahmin Örnekleri (Yeşil=Doğru, Kırmızı=Yanlış)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'prediction_examples.png', dpi=300, bbox_inches='tight')
print(f"✓ Tahmin örnekleri kaydedildi: {OUTPUT_DIR / 'prediction_examples.png'}")
plt.close()

# 9. ÖZET İSTATİSTİKLER
print("\n" + "="*60)
print("ÖZET İSTATİSTİKLER")
print("="*60)

final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]

overall_accuracy = report_dict['accuracy']
macro_avg_f1 = report_dict['macro avg']['f1-score']
weighted_avg_f1 = report_dict['weighted avg']['f1-score']

print(f"\nModel Performansı:")
print(f"  • Son Eğitim Accuracy:     {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
print(f"  • Son Doğrulama Accuracy:  {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
print(f"  • Son Eğitim Loss:         {final_train_loss:.4f}")
print(f"  • Son Doğrulama Loss:      {final_val_loss:.4f}")
print(f"\nGenel Metrikler:")
print(f"  • Overall Accuracy:        {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
print(f"  • Macro Avg F1-Score:      {macro_avg_f1:.4f}")
print(f"  • Weighted Avg F1-Score:   {weighted_avg_f1:.4f}")
print(f"\nEğitim Bilgileri:")
print(f"  • Toplam Epoch:            {len(history.history['accuracy'])}")
print(f"  • Eğitim Süresi:           {training_time}")
print(f"  • Model Boyutu:            {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")

# Sonuçları JSON olarak kaydet
results = {
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'model_architecture': 'MobileNetV2',
    'image_size': IMG_SIZE,
    'batch_size': BATCH_SIZE,
    'epochs_trained': len(history.history['accuracy']),
    'training_time_seconds': training_time.total_seconds(),
    'final_training_accuracy': float(final_train_acc),
    'final_validation_accuracy': float(final_val_acc),
    'final_training_loss': float(final_train_loss),
    'final_validation_loss': float(final_val_loss),
    'overall_accuracy': float(overall_accuracy),
    'macro_avg_f1': float(macro_avg_f1),
    'weighted_avg_f1': float(weighted_avg_f1),
    'class_performance': {
        cls: {
            'precision': float(report_dict[cls]['precision']),
            'recall': float(report_dict[cls]['recall']),
            'f1-score': float(report_dict[cls]['f1-score']),
            'support': int(report_dict[cls]['support'])
        }
        for cls in class_labels
    }
}

with open(OUTPUT_DIR / 'results_summary.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n✓ Özet istatistikler kaydedildi: {OUTPUT_DIR / 'results_summary.json'}")

print("\n" + "="*60)
print("TÜM İŞLEMLER TAMAMLANDI!")
print("="*60)
print(f"\nÇıktı dosyaları: {OUTPUT_DIR}")
print(f"  • class_distribution.png")
print(f"  • sample_images.png")
print(f"  • training_history.png")
print(f"  • confusion_matrix.png")
print(f"  • performance_metrics.png")
print(f"  • prediction_examples.png")
print(f"  • classification_report.txt")
print(f"  • results_summary.json")
print(f"  • cnc_defect_model.h5")
print("\n✅ CNC üretim hatası tespit modeli başarıyla eğitildi!")
