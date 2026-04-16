from ultralytics import YOLO

# 1. 加载YOLOv8小模型（速度快，适合PCB检测）
model = YOLO("yolov8s.pt")

# 2. 开始训练（直接用你做好的dataset数据集）
# 你的数据集路径、类别已经全部配置好，一键训练
model.train(
    data="dataset/data.yaml",  # 自动读取你的数据集
    epochs=50,                 # 训练轮数
    imgsz=416,                 # 图片尺寸（和你cfg一致）
    batch=8,                   # 批次大小（显存小就改4）
    device="cpu"               # 用CPU训练（有显卡自动切换）
)