import cv2
import os
import pandas as pd
import yaml
import numpy as np
from tqdm import tqdm

# =========================
# CONFIGURAÇÕES APRIMORADAS
# =========================
csv_train_path = "trajectories/train.csv"
csv_val_path = "trajectories/test.csv"
videos_train_path = "videos/train"
videos_val_path = "videos/test"
output_path = "dataset"

# ✅ Tamanhos de BBOX ADAPTATIVOS por classe
BOX_SIZES = {
    0: 30,   # Células - maiores
    1: 12    # Trypanossomas - menores (AJUSTE CRÍTICO!)
}

# ✅ Criar pasta de visualização
os.makedirs(os.path.join(output_path, "visualization"), exist_ok=True)

# =========================
# LER E VALIDAR CSVs
# =========================
print("📊 Analisando arquivos CSV...")
df_train = pd.read_csv(csv_train_path)
df_val = pd.read_csv(csv_val_path)

# Limpar nomes de colunas
df_train.columns = [c.strip() for c in df_train.columns]
df_val.columns = [c.strip() for c in df_val.columns]

# ✅ Verificar se tem trypanossomas
print("\n🔍 Estatísticas dos dados:")
print(f"Treino - Células: {len(df_train[df_train['Class'] == 0])}")
print(f"Treino - Trypanossomas: {len(df_train[df_train['Class'] == 1])}")
print(f"Validação - Células: {len(df_val[df_val['Class'] == 0])}")
print(f"Validação - Trypanossomas: {len(df_val[df_val['Class'] == 1])}")

# Detectar classes
classes = sorted(set(df_train["Class"].unique()).union(set(df_val["Class"].unique())))
print(f"Classes detectadas: {classes}")

# =========================
# FUNÇÃO APRIMORADA PARA PROCESSAR VÍDEOS
# =========================
def process_videos_enhanced(videos_path, df, split):
    print(f"\n🎬 Processando {split}...")
    
    video_files = [f for f in os.listdir(videos_path) if f.endswith(".avi")]
    
    for video_file in tqdm(video_files, desc=f"Vídeos {split}"):
        video_name = video_file.replace(".avi", "")
        video_path = os.path.join(videos_path, video_file)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Erro ao abrir {video_file}")
            continue

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"   📹 {video_name}: {frame_width}x{frame_height}, {total_frames} frames")

        frame_id = 0
        frames_with_annotations = 0
        annotations_count = {0: 0, 1: 0}

        # ✅ Barra de progresso para frames
        pbar = tqdm(total=total_frames, desc=f"Frames {video_name}", leave=False)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Nome do frame
            img_name = f"{video_name}_frame{frame_id}.jpg"
            img_path = os.path.join(output_path, "images", split, img_name)

            # ✅ Procurar labels no CSV
            rows = df[(df["Video"] == video_name) & (df["Frame"] == frame_id)]
            
            if len(rows) > 0:
                frames_with_annotations += 1
                label_path = os.path.join(output_path, "labels", split, img_name.replace(".jpg", ".txt"))
                
                with open(label_path, "w") as f:
                    for _, row in rows.iterrows():
                        cls = int(row["Class"])
                        x = row["Px"]
                        y = row["Py"]
                        
                        # ✅ Tamanho ADAPTATIVO da bounding box
                        box_size = BOX_SIZES.get(cls, 20)
                        
                        # Criar bounding box
                        x_min = max(0, x - box_size)
                        y_min = max(0, y - box_size)
                        x_max = min(frame_width, x + box_size)
                        y_max = min(frame_height, y + box_size)
                        
                        # Converter para YOLO
                        x_center = (x_min + x_max) / 2.0 / frame_width
                        y_center = (y_min + y_max) / 2.0 / frame_height
                        w = (x_max - x_min) / frame_width
                        h = (y_max - y_min) / frame_height
                        
                        f.write(f"{cls} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
                        
                        # Contar anotações por classe
                        annotations_count[cls] += 1
                
                # ✅ Salvar frame APENAS se tiver anotações
                cv2.imwrite(img_path, frame)
                
                # ✅ Visualização de exemplo (a cada 50 frames)
                if frame_id % 50 == 0:
                    viz_frame = frame.copy()
                    for _, row in rows.iterrows():
                        cls = int(row["Class"])
                        x, y = int(row["Px"]), int(row["Py"])
                        box_size = BOX_SIZES.get(cls, 20)
                        
                        # Cores diferentes por classe
                        color = (0, 255, 0) if cls == 0 else (0, 0, 255)  # Verde: célula, Vermelho: tryp
                        
                        cv2.rectangle(viz_frame, 
                                    (x-box_size, y-box_size), 
                                    (x+box_size, y+box_size), 
                                    color, 2)
                        cv2.putText(viz_frame, f"Cls{cls}", 
                                  (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                  0.5, color, 1)
                    
                    viz_path = os.path.join(output_path, "visualization", f"{split}_{img_name}")
                    cv2.imwrite(viz_path, viz_frame)

            frame_id += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        # ✅ Estatísticas do vídeo
        print(f"   ✅ {video_name}: {frames_with_annotations}/{total_frames} frames com anotações")
        print(f"   📊 Anotações - Células: {annotations_count[0]}, Trypanossomas: {annotations_count[1]}")

# =========================
# PROCESSAR TREINO E VAL
# =========================
# ✅ Criar pastas necessárias
for split in ["train", "val"]:
    for folder in ["images", "labels"]:
        os.makedirs(os.path.join(output_path, folder, split), exist_ok=True)

print("\n" + "="*50)
print("🚀 INICIANDO PROCESSAMENTO DOS VÍDEOS")
print("="*50)

process_videos_enhanced(videos_train_path, df_train, "train")
process_videos_enhanced(videos_val_path, df_val, "val")

# =========================
# ANÁLISE FINAL DO DATASET
# =========================
print("\n" + "="*50)
print("📈 ANÁLISE DO DATASET CRIADO")
print("="*50)

def analyze_dataset(split):
    labels_path = os.path.join(output_path, "labels", split)
    class_counts = {0: 0, 1: 0}
    total_files = 0
    
    for file in os.listdir(labels_path):
        if file.endswith(".txt"):
            total_files += 1
            with open(os.path.join(labels_path, file), "r") as f:
                for line in f:
                    cls = int(line.split()[0])
                    class_counts[cls] += 1
    
    print(f"{split.upper()}:")
    print(f"   Arquivos: {total_files}")
    print(f"   Anotações totais: {sum(class_counts.values())}")
    print(f"   Células: {class_counts[0]} ({class_counts[0]/sum(class_counts.values())*100:.1f}%)")
    print(f"   Trypanossomas: {class_counts[1]} ({class_counts[1]/sum(class_counts.values())*100:.1f}%)")
    
    return class_counts

train_stats = analyze_dataset("train")
val_stats = analyze_dataset("val")

# =========================
# CRIAR data.yaml
# =========================
yaml_path = os.path.join(output_path, "data.yaml")
data_yaml = {
    "train": os.path.abspath(os.path.join(output_path, "images/train")),
    "val": os.path.abspath(os.path.join(output_path, "images/val")),
    "nc": len(classes),
    "names": ["celula", "trypanossoma"]  # ✅ Nomes explícitos
}

with open(yaml_path, "w") as f:
    yaml.dump(data_yaml, f)

print(f"\n✅ Dataset YOLO criado com sucesso!")
print(f"📁 Configuração: {yaml_path}")
print(f"👀 Visualizações salvas em: {output_path}/visualization/")

# ✅ Verificação final
print("\n🔍 VERIFICAÇÃO FINAL:")
print("Abra algumas imagens em dataset/visualization/")
print("Verifique se as bboxes estão corretas:")
print("- Células: caixas verdes maiores")
print("- Trypanossomas: caixas vermelhas menores")