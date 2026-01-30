import sys, os, cv2, torch, numpy as np
import time
from collections import defaultdict, Counter
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from pathlib import Path

# Try importing psutil for CPU metrics
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("提示: 未安装 psutil，将跳过 CPU 占用统计。")

# ---------- 路径处理 ----------
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# ---------- 导入自定义模型 ----------
try:
    from model_peft import CLIP_FER_Model
except ImportError as e:
    import traceback
    print("\n" + "="*50)
    print("错误: 导入 'model_peft.py' 失败，请检查依赖（peft/timm等）。")
    traceback.print_exc()
    print("="*50 + "\n")
    exit(1)

from facenet_pytorch import MTCNN
from torchvision import transforms

# ---------- 模型权重 ----------
MODEL_PATH = os.path.join(current_dir, 'best_model_clip_peft.pth')

# ---------- 情绪标签 ----------
EMOTION_LIST = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']

# ---------- CLIP 预处理 ----------
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
])

# ---------- 颜色映射 ----------
COLOR_MAP = {
    'Surprise': (255, 255, 0),
    'Fear': (128, 0, 128),
    'Disgust': (0, 128, 0),
    'Happiness': (0, 255, 255),
    'Sadness': (255, 0, 0),
    'Anger': (0, 0, 255),
    'Neutral': (255, 255, 255)
}

# ---------- 辅助函数: 计算 IOU ----------
def calculate_iou(box1, box2):
    # box: [x1, y1, x2, y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

# ---------- 绘图库 ----------
try:
    import matplotlib
    matplotlib.use('Agg') # 不显示窗口，直接保存
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("提示: 未安装 matplotlib，将跳过图表生成。")

# ---------- 性能统计类 ----------
class MetricsCollector:
    def __init__(self):
        self.latencies = defaultdict(list) # key: 'mtcnn', 'preprocess', 'inference'
        self.fps_records = defaultdict(list) # key: '0_faces', '1_face', 'multi_faces'
        self.frame_times = [] 
        self.vram_usage = []
        self.cpu_usage = []
        self.confidences = []
        self.emotion_counts = Counter()
        self.cold_start_time = 0
        self.model_params = {}
        self.lora_size_mb = 0 
        self.start_time = time.time()
        
        # Robustness Metrics
        self.prev_label = None
        self.prev_box = None
        self.label_changes = 0
        self.total_predictions = 0
        self.ious = []

    def record_latency(self, name, ms):
        self.latencies[name].append(ms)

    def record_fps(self, num_faces, fps, loop_time_ms):
        if num_faces == 0:
            key = '0_faces'
        elif num_faces == 1:
            key = '1_face'
        else:
            key = 'multi_faces'
        self.fps_records[key].append(fps)
        self.frame_times.append(loop_time_ms)

    def record_resource(self):
        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1024 / 1024
            self.vram_usage.append(mem)
        if PSUTIL_AVAILABLE:
            self.cpu_usage.append(psutil.cpu_percent(interval=None))

    def record_prediction(self, label, conf, box):
        self.confidences.append(conf)
        self.emotion_counts[label] += 1
        
        # Robustness: Label Stability
        if self.prev_label is not None:
            if label != self.prev_label:
                self.label_changes += 1
        self.prev_label = label
        self.total_predictions += 1
        
        # Robustness: Box Stability (IOU)
        if self.prev_box is not None:
            iou = calculate_iou(self.prev_box, box)
            self.ious.append(iou)
        self.prev_box = box

    def generate_charts(self):
        if not MATPLOTLIB_AVAILABLE:
            return

        print("\n正在生成可视化图表...")
        
        # 1. 延迟分布饼图 (Latency Breakdown)
        plt.figure(figsize=(8, 6))
        labels = []
        sizes = []
        for k, v in self.latencies.items():
            if v:
                labels.append(k)
                sizes.append(np.mean(v))
        
        if sizes:
            plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=['#ff9999','#66b3ff','#99ff99'])
            plt.title('Module Latency Breakdown (Avg)')
            plt.axis('equal')
            plt.savefig('metrics_latency_pie.png')
            print("- 已保存: metrics_latency_pie.png")
        plt.close()

        # 2. 情绪分布柱状图 (Emotion Distribution)
        plt.figure(figsize=(10, 6))
        emotions = list(self.emotion_counts.keys())
        counts = list(self.emotion_counts.values())
        if emotions:
            plt.bar(emotions, counts, color='skyblue')
            plt.xlabel('Emotion Class')
            plt.ylabel('Count')
            plt.title('Predicted Emotion Distribution (Bias Check)')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('metrics_emotion_dist.png')
            print("- 已保存: metrics_emotion_dist.png")
        plt.close()

        # 3. 帧时间稳定性折线图 (Frame Time Stability)
        plt.figure(figsize=(12, 5))
        if self.frame_times:
            plt.plot(self.frame_times, label='Frame Time (ms)', color='purple', alpha=0.7)
            avg_ft = np.mean(self.frame_times)
            plt.axhline(y=avg_ft, color='r', linestyle='--', label=f'Avg: {avg_ft:.1f}ms')
            plt.axhline(y=33.3, color='g', linestyle=':', label='33ms (30FPS)')
            plt.xlabel('Frame Index')
            plt.ylabel('Time (ms)')
            plt.title('Frame Time Consistency & Stability')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig('metrics_stability_line.png')
            print("- 已保存: metrics_stability_line.png")
        plt.close()

    def generate_report(self):
        report = []
        report.append("="*70)
        report.append("       PROFESSIONAL ACADEMIC METRICS REPORT       ")
        report.append("="*70)
        
        # 1. Time Efficiency
        report.append("\n[1. Time Efficiency & Stability]")
        report.append(f"Cold Start Latency : {self.cold_start_time:.2f} ms")
        
        report.append("\n--- End-to-End FPS ---")
        for k, v in self.fps_records.items():
            if v:
                avg_fps = np.mean(v)
                std_fps = np.std(v)
                report.append(f"  {k:<12}: {avg_fps:.2f} ± {std_fps:.2f} FPS (samples: {len(v)})")
        
        report.append("\n--- Frame Time Consistency ---")
        if self.frame_times:
            avg_ft = np.mean(self.frame_times)
            std_ft = np.std(self.frame_times)
            jank_threshold = max(33.3, avg_ft * 1.5)
            jank_count = sum(1 for t in self.frame_times if t > jank_threshold)
            jank_rate = (jank_count / len(self.frame_times)) * 100
            report.append(f"  Avg Frame Time : {avg_ft:.2f} ± {std_ft:.2f} ms")
            report.append(f"  Jank Rate      : {jank_rate:.2f}% (Threshold: {jank_threshold:.1f}ms)")
        
        report.append("\n--- Latency & Bottleneck Analysis ---")
        report.append(f"  {'Module':<12} | {'Avg (ms)':<10} | {'% of Total':<10} | {'Std (Jitter)':<12} | {'P99 (ms)':<8}")
        report.append("-" * 75)
        
        total_avg_latency = sum(np.mean(v) for v in self.latencies.values() if v)
        if total_avg_latency == 0: total_avg_latency = 1
        
        for k, v in self.latencies.items():
            if v:
                avg_lat = np.mean(v)
                std_lat = np.std(v)
                p99 = np.percentile(v, 99)
                pct = (avg_lat / total_avg_latency) * 100
                report.append(f"  {k:<12} | {avg_lat:<10.2f} | {pct:<10.1f}% | {std_lat:<12.2f} | {p99:<8.2f}")

        # 2. Resource Efficiency
        report.append("\n[2. Space & Resource Efficiency]")
        if self.vram_usage:
            max_vram = np.max(self.vram_usage)
            avg_vram = np.mean(self.vram_usage)
            report.append(f"VRAM Usage       : Peak {max_vram:.2f} MB / Avg {avg_vram:.2f} MB")
        else:
            report.append("VRAM Usage       : N/A")
            
        if self.cpu_usage:
            avg_cpu = np.mean(self.cpu_usage)
            max_cpu = np.max(self.cpu_usage)
            report.append(f"CPU Usage        : Peak {max_cpu:.1f}% / Avg {avg_cpu:.1f}%")

        report.append("\n--- Model Complexity ---")
        report.append(f"Total Params     : {self.model_params.get('total', 0):,}")
        report.append(f"Trainable Params : {self.model_params.get('trainable', 0):,}")
        report.append(f"Trainable Ratio  : {self.model_params.get('ratio', 0):.4f}%")
        report.append(f"Theoretical Size : {self.lora_size_mb:.2f} MB (LoRA weights only)")

        # 3. Robustness & Quality
        report.append("\n[3. Robustness & Quality]")
        if self.confidences:
            avg_conf = np.mean(self.confidences)
            std_conf = np.std(self.confidences)
            report.append(f"Avg Confidence   : {avg_conf:.4f} ± {std_conf:.4f}")
        
        # Prediction Stability
        if self.total_predictions > 1:
            flicker_rate = (self.label_changes / (self.total_predictions - 1)) * 100
            stability_score = 100 - flicker_rate
            report.append(f"Pred Stability   : {stability_score:.2f}% (Flicker Rate: {flicker_rate:.2f}%)")
        
        # Box Stability
        if self.ious:
            avg_iou = np.mean(self.ious)
            report.append(f"Box Stability    : {avg_iou:.4f} (Avg IOU between frames)")

        report.append("\n--- Emotion Distribution ---")
        total_preds = sum(self.emotion_counts.values())
        for emo, count in self.emotion_counts.most_common():
            pct = (count / total_preds) * 100
            report.append(f"  {emo:<12}: {count:<5} ({pct:.1f}%)")

        report_str = "\n".join(report)
        print(report_str)
        
        with open("metrics_report.txt", "w", encoding="utf-8") as f:
            f.write(report_str)
        print("\nReport saved to 'metrics_report.txt'")
        
        # 生成图表
        self.generate_charts()

metrics = MetricsCollector()

# ---------- 初始化模型 ----------
def init_model(device):
    print(f"Using device: {device}")
    if not os.path.exists(MODEL_PATH):
        print(f"找不到模型文件：{MODEL_PATH}")
        exit(1)
    
    model = CLIP_FER_Model(num_classes=7).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    lora_size_bytes = trainable_params * 4 
    metrics.lora_size_mb = lora_size_bytes / 1024 / 1024
    
    metrics.model_params = {
        'total': total_params,
        'trainable': trainable_params,
        'ratio': (trainable_params / total_params) * 100 if total_params > 0 else 0
    }
    
    print("Model loaded!")
    return model

# ---------- 预热函数 ----------
def warmup_model(model, mtcnn, device):
    print("正在预热模型 (Warm-up)...")
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # 预热 MTCNN
    mtcnn.detect(dummy_frame)
    # 预热 CLIP
    dummy_face = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        model(dummy_face)
    print("预热完成！")

# ---------- 单张推理 ----------
def predict_emotion(model, face_img, device):
    try:
        t0 = time.time()
        img_tensor = transform(face_img).unsqueeze(0).to(device)
        t1 = time.time()
        metrics.record_latency('preprocess', (t1 - t0) * 1000)

        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        t2 = time.time()
        metrics.record_latency('inference', (t2 - t1) * 1000)

        idx = np.argmax(probs)
        conf = probs[idx]
        label = EMOTION_LIST[idx]
        
        return label, conf
    except Exception as e:
        print(f"预测出错: {e}")
        return None, 0.0

# ---------- 主循环 ----------
def main():
    script_start_time = time.time()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = init_model(device)

    mtcnn = MTCNN(keep_all=True, post_process=False, min_face_size=40, device=device)
    
    # 执行预热
    warmup_model(model, mtcnn, device)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n>>> 实时情绪识别（按 q 退出） <<<\n")
    
    first_frame_done = False
    frame_count = 0
    DETECT_INTERVAL = 3  # 每 3 帧检测一次
    current_boxes = None
    
    while True:
        loop_start = time.time()
        
        ret, frame = cap.read()
        if not ret:
            break
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_count += 1
        
        # MTCNN 检测 (带跳帧优化 + 降采样优化)
        t_det_start = time.time()
        if frame_count % DETECT_INTERVAL == 0 or current_boxes is None:
            # 降采样检测 (0.5x) - 核心优化
            h, w = rgb.shape[:2]
            small_rgb = cv2.resize(rgb, (w // 2, h // 2))
            boxes_small, _ = mtcnn.detect(small_rgb, landmarks=False)
            
            if boxes_small is not None:
                # 坐标还原 (x2)
                boxes = boxes_small * 2.0
            else:
                boxes = None
                
            current_boxes = boxes
            metrics.record_latency('mtcnn', (time.time() - t_det_start) * 1000)
        else:
            # 复用上一帧的框 (模拟跟踪)
            boxes = current_boxes
            # 跳过帧不记录 MTCNN 延迟
        
        num_faces = 0
        if boxes is not None:
            num_faces = len(boxes)
            for b in boxes:
                if b is None:
                    continue
                x1, y1, x2, y2 = [max(0, int(v)) for v in b]
                x2, y2 = min(x2, frame.shape[1]), min(y2, frame.shape[0])
                face = rgb[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                
                label, conf = predict_emotion(model, face, device)
                
                if label is None:
                    continue
                
                # 记录预测结果和 Box
                metrics.record_prediction(label, conf, [x1, y1, x2, y2])
                
                color = COLOR_MAP.get(label, (128, 128, 128))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 记录资源
        metrics.record_resource()

        loop_end = time.time()
        loop_time = loop_end - loop_start
        fps = 1.0 / loop_time if loop_time > 0 else 0
        metrics.record_fps(num_faces, fps, loop_time * 1000)
        
        if not first_frame_done:
            metrics.cold_start_time = (time.time() - script_start_time) * 1000
            first_frame_done = True

        # OSD 显示
        # 1. FPS & Frame Time
        ft_str = f"FPS: {fps:.1f} ({loop_time*1000:.1f}ms)"
        cv2.putText(frame, ft_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 2. Resource Usage
        vram_mb = metrics.vram_usage[-1] if metrics.vram_usage else 0
        cpu_pct = metrics.cpu_usage[-1] if metrics.cpu_usage else 0
        res_str = f"VRAM: {vram_mb:.0f}MB | CPU: {cpu_pct:.0f}%"
        cv2.putText(frame, res_str, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # 3. Latency Breakdown
        det_lat = metrics.latencies['mtcnn'][-1] if metrics.latencies['mtcnn'] else 0
        inf_lat = metrics.latencies['inference'][-1] if metrics.latencies['inference'] else 0
        lat_str = f"Det: {det_lat:.1f}ms | Inf: {inf_lat:.1f}ms"
        cv2.putText(frame, lat_str, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        # 4. Stability
        stab_score = 100.0
        if metrics.total_predictions > 1:
            flicker_rate = (metrics.label_changes / (metrics.total_predictions - 1)) * 100
            stab_score = 100 - flicker_rate
        cv2.putText(frame, f"Stab: {stab_score:.1f}%", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # 5. Model Info & Optimization Status
        cv2.putText(frame, f"Model: CLIP ViT-L (LoRA) | Opt: Skip-3+DS", (10, frame.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("CLIP Emotion Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    metrics.generate_report()

if __name__ == '__main__':
    main()
