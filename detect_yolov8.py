from ultralytics import YOLO
from tkinter import Tk, filedialog

# 加载你训练好的最优模型
model = YOLO(r"D:\AAAFinalDesign\PCB_Project\PCB_defect_detection-main\runs\detect\train\weights\best.pt")

# 隐藏空白窗口
root = Tk()
root.withdraw()

# 选择PCB图片
file_path = filedialog.askopenfilename(
    title="选择PCB图片",
    filetypes=[("图片文件", "*.jpg *.png *.jpeg")]
)

if not file_path:
    print("未选择图片")
    exit()

# 执行检测（置信度0.3，低漏检模式，无报错参数）
results = model.predict(
    source=file_path,
    save=True,
    conf=0.3,
    show=True
)

# 打印检测结果
print("\n✅ 检测完成！")
for result in results:
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        conf = float(box.conf[0])
        print(f"缺陷：{name} | 置信度：{conf:.2f}")