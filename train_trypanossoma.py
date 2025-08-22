from ultralytics import YOLO
import torch
import os

# =========================
# VERIFICAÇÃO DE HARDWARE
# =========================
print("🖥️  Verificando hardware...")
print(f"GPU disponível: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    device = '0'  # Usar GPU
else:
    print("⚠️  Usando CPU - será mais lento!")
    device = 'cpu'

# =========================
# CONFIGURAÇÕES DO TREINAMENTO
# =========================
print("\n⚙️  Configurando treinamento...")

# Verificar se data.yaml existe
if not os.path.exists("dataset/data.yaml"):
    print("❌ ERRO: dataset/data.yaml não encontrado!")
    exit()

# Carregar modelo PRÉ-TREINADO (yolov8s é melhor que nano)
model = YOLO("yolov8s.pt")  

# =========================
# TREINAMENTO OTIMIZADO
# =========================
print("🚀 Iniciando treinamento...")

results = model.train(
    data="dataset/data.yaml",   # Seu dataset melhorado
    epochs=30,                  # ✅ Mais épocas
    imgsz=640,                  # ✅ Tamanho ideal (1024 é muito grande!)
    batch=8,                    # ✅ Batch menor para evitar overfitting
    device=device,              # ✅ Usar GPU se disponível
    patience=15,                # ✅ Parar se não melhorar
    lr0=0.01,                   # ✅ Taxa de aprendizado
    weight_decay=0.0005,
    warmup_epochs=3,
    optimizer='AdamW',          # ✅ Optimizer moderno
    mixup=0.1,                  # ✅ Data augmentation
    copy_paste=0.1,             # ✅ Bom para objetos pequenos
    overlap_mask=True,
    dropout=0.1,                # ✅ Regularização
    verbose=True,               # ✅ Ver progresso
    name='trypanossoma_train_v2' # ✅ Nome descritivo
)

print("✅ Treinamento concluído!")

# =========================
# VALIDAÇÃO DETALHADA
# =========================
print("\n📊 Validando modelo...")

# Carregar MELHOR modelo
best_model_path = "runs/detect/trypanossoma_train_v2/weights/best.pt"
best_model = YOLO(best_model_path)

# Validar com métricas detalhadas
metrics = best_model.val(
    split='val',
    conf=0.001,  # ✅ Confiança baixa para ver TUDO
    iou=0.45
)

print(f"mAP50-95: {metrics.box.map:.3f}")
print(f"mAP50: {metrics.box.map50:.3f}")
print(f"Precision: {metrics.box.mp:.3f}")
print(f"Recall: {metrics.box.mr:.3f}")

# =========================
# TESTE INTELIGENTE
# =========================
print("\n🔍 Testando detecção...")

test_image = "dataset/images/val/V2_frame10.jpg"

# Testar com DIFERENTES níveis de confiança
for conf in [0.25, 0.15, 0.10, 0.05]:
    print(f"\n🧪 Testando com confiança: {conf}")
    
    results = best_model.predict(
        test_image,
        save=True,
        conf=conf,      # ✅ Testar várias confianças
        iou=0.45,
        save_txt=True,  # ✅ Salvar anotações
        save_conf=True  # ✅ Salvar confianças
    )
    
    # Verificar detecções
    for result in results:
        if result.boxes is not None:
            tryp_count = 0
            cell_count = 0
            
            for box in result.boxes:
                cls = int(box.cls[0].cpu().numpy())
                conf_value = box.conf[0].cpu().numpy()
                
                if cls == 1:  # Trypanossoma
                    tryp_count += 1
                    print(f"   ✅ Trypanossoma detectado! Conf: {conf_value:.3f}")
                else:  # Célula
                    cell_count += 1
            
            print(f"   📊 Total: {tryp_count} trypanossomas, {cell_count} células")
            
            if tryp_count == 0:
                print(f"   ⚠️  Nenhum trypanossoma detectado com conf={conf}")
        else:
            print(f"   ❌ Nenhuma detecção com conf={conf}")

# =========================
# TESTE EM VÍDEO (OPCIONAL)
# =========================
print("\n🎥 Testando em vídeo...")

video_path = "videos/test/V2.avi"
if os.path.exists(video_path):
    results = best_model.predict(
        video_path,
        save=True,
        conf=0.15,      # ✅ Confiança média para vídeo
        iou=0.45,
        stream=True     # ✅ Para vídeos grandes
    )
    print("✅ Vídeo processado! Verifique a pasta runs/detect/")
else:
    print("⚠️  Vídeo não encontrado, pulando teste de vídeo")

print("\n🎯 TREINAMENTO E TESTE CONCLUÍDOS!")
print("📁 Resultados salvos em: runs/detect/trypanossoma_train_v2/")