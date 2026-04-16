from ultralytics import YOLO
import os
from pathlib import Path

# 加载训练好的模型
model = YOLO(r"D:\AAAFinalDesign\PCB_Project\PCB_defect_detection-main\runs\detect\train\weights\best.pt")

# 验证集路径（批量测试）
TEST_IMAGE_PATH = r"D:\AAAFinalDesign\PCB_Project\PCB_defect_detection-main\dataset\images\val"
# 结果保存路径
SAVE_DIR = r"D:\AAAFinalDesign\PCB_Project\PCB_defect_detection-main\runs\detect\batch_test"
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

# 统计缺陷
total_stats = {}
total_images = 0
total_defects = 0

# 遍历所有验证集图片
for img_name in os.listdir(TEST_IMAGE_PATH):
    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    total_images += 1
    img_path = os.path.join(TEST_IMAGE_PATH, img_name)

    # 执行检测
    results = model.predict(
        source=img_path,
        save=True,
        conf=0.3,
        project=SAVE_DIR,
        name="results",
        exist_ok=True
    )

    # 统计缺陷
    for result in results:
        for box in result.boxes:
            class_name = result.names[int(box.cls[0])]
            total_defects += 1
            if class_name in total_stats:
                total_stats[class_name] += 1
            else:
                total_stats[class_name] = 1

# 生成测试报告
report_path = os.path.join(SAVE_DIR, "PCB缺陷检测批量测试报告.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("PCB缺陷检测系统 批量测试报告\n")
    f.write("=" * 60 + "\n")
    f.write(f"测试图片总数：{total_images} 张\n")
    f.write(f"检测到缺陷总数：{total_defects} 个\n")
    f.write("\n【各类缺陷统计】\n")
    for name, count in sorted(total_stats.items()):
        f.write(f"  {name:12}：{count} 个\n")
    f.write("=" * 60 + "\n")

print("\n✅ 批量测试完成！")
print(f"📄 测试报告：{report_path}")
print(f"🖼️ 标注图：{os.path.join(SAVE_DIR, 'results')}")