"""
CNC Üretim Hatası Tespit - Web Arayüzü
Eğitilmiş modeli kullanarak fotoğraftan hata tespiti yapan basit arayüz
"""

import gradio as gr
import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path

# Model ve sınıf isimleri
MODEL_PATH = Path(r"output/cnc_defect_model.h5")
CLASS_NAMES = [
    'Crazing (Çatlaklar)',
    'Inclusion (Yabancı Madde)',
    'Patches (Yamalar)',
    'Pitted Surface (Çukurlu Yüzey)',
    'Rolled-in Scale (Haddelenmiş Kabuk)',
    'Scratches (Çizikler)'
]

# Modeli yükle
print("Model yükleniyor...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model başarıyla yüklendi!")

def predict_defect(image):
    """
    Görüntüden hata tespiti yapar
    """
    if image is None:
        return "Lütfen bir görüntü yükleyin", None
    
    # Görüntüyü hazırla
    img = Image.fromarray(image.astype('uint8'), 'RGB')
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Tahmin yap
    predictions = model.predict(img_array, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_idx] * 100
    
    # Tüm sınıfların olasılıklarını hazırla
    results = {}
    for i, class_name in enumerate(CLASS_NAMES):
        results[class_name] = float(predictions[0][i])
    
    # Ana sonuç metni
    result_text = f"""
    ## 🎯 Tespit Edilen Hata:
    ### **{CLASS_NAMES[predicted_idx]}**
    
    ### Güven Skoru: **{confidence:.2f}%**
    
    ---
    
    ### Açıklama:
    """
    
    # Her sınıf için açıklama
    descriptions = {
        'Crazing (Çatlaklar)': 'Metal yüzeyinde oluşan çatlak ve kırılma hataları',
        'Inclusion (Yabancı Madde)': 'Üretim sırasında malzemeye karışan yabancı maddeler',
        'Patches (Yamalar)': 'Yüzeyde oluşan düzensiz leke ve yama desenleri',
        'Pitted Surface (Çukurlu Yüzey)': 'Yüzeyde oluşan çukur ve oyuklar',
        'Rolled-in Scale (Haddelenmiş Kabuk)': 'Haddeleme işlemi sırasında oluşan kabuk yapıları',
        'Scratches (Çizikler)': 'Yüzeyde oluşan çizik ve sürtünme izleri'
    }
    
    result_text += descriptions[CLASS_NAMES[predicted_idx]]
    
    if confidence > 90:
        result_text += "\n\n✅ **Yüksek güven** - Tahmin çok güvenilir"
    elif confidence > 70:
        result_text += "\n\n⚠️ **Orta güven** - Tahmin güvenilir"
    else:
        result_text += "\n\n⚠️ **Düşük güven** - Tahmin belirsiz, manuel kontrol önerilir"
    
    return result_text, results

# Gradio arayüzü oluştur
with gr.Blocks(title="CNC Hata Tespit Sistemi", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🏭 CNC Üretim Hatası Tespit Sistemi
        
        Yapay zeka kullanarak üretim hatalarını otomatik tespit edin.
        Bir görüntü yükleyin ve modelin tahminini görün!
        
        **Model Performansı:** %97.78 Accuracy | 6 Hata Sınıfı
        """
    )
    
    with gr.Row():
        # Sol taraf - Görüntü yükleme
        with gr.Column():
            image_input = gr.Image(
                label="📸 Hatalı Ürün Görüntüsü Yükleyin",
                type="numpy",
                height=400
            )
            predict_btn = gr.Button("🔍 Hata Tespiti Yap", variant="primary", size="lg")
            gr.Markdown(
                """
                ### 💡 Kullanım İpuçları:
                - Görüntü net ve iyi ışıklandırılmış olmalı
                - Hatalı bölge görüntünün merkezinde olmalı
                - JPG, PNG formatları desteklenir
                """
            )
        
        # Sağ taraf - Sonuçlar
        with gr.Column():
            result_text = gr.Markdown(label="Tahmin Sonucu")
            result_plot = gr.Label(
                label="📊 Tüm Sınıfların Olasılıkları",
                num_top_classes=6
            )
    
    # Tahmin butonu tıklanınca
    predict_btn.click(
        fn=predict_defect,
        inputs=image_input,
        outputs=[result_text, result_plot]
    )
    


# Arayüzü başlat
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🌐 CNC Hata Tespit Web Arayüzü Başlatılıyor...")
    print("="*70)
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )
