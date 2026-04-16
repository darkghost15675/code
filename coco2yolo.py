import json
import os
import shutil
from pathlib import Path

# ==============================================
# 🔧 仅需确认这2个路径（已按你的截图填好，直接用即可）
# 1. 数据集根目录（你解压的PCB_DATASET文件夹路径）
DATASET_ROOT = r"D:\BaiduNetdiskDownload\新建文件夹 (2)\PCB缺陷检测数据集\PCB_DATASET_JSON\PCB_DATASET"
# 2. 项目dataset目录（你刚创建的dataset文件夹路径）
PROJECT_DATASET_ROOT = r"D:\AAAFinalDesign\PCB_Project\PCB_defect_detection-main\dataset"
# ==============================================

# 固定配置（无需修改）
ANNOTATIONS_PATH = os.path.join(DATASET_ROOT, "Annotations")
IMAGES_PATH = os.path.join(DATASET_ROOT, "images")
TRAIN_JSON = os.path.join(ANNOTATIONS_PATH, "train.json")
VAL_JSON = os.path.join(ANNOTATIONS_PATH, "val.json")

# 自动创建目标目录（如果不存在）
Path(f"{PROJECT_DATASET_ROOT}/images/train").mkdir(parents=True, exist_ok=True)
Path(f"{PROJECT_DATASET_ROOT}/images/val").mkdir(parents=True, exist_ok=True)
Path(f"{PROJECT_DATASET_ROOT}/labels/train").mkdir(parents=True, exist_ok=True)
Path(f"{PROJECT_DATASET_ROOT}/labels/val").mkdir(parents=True, exist_ok=True)


def convert_coco_to_yolo(json_path, split_type):
    """
    转换COCO JSON为YOLO格式标注，并自动复制对应图片
    split_type: "train" 或 "val"
    """
    # 加载COCO JSON标注
    with open(json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # 构建映射：image_id → 图片信息（文件名、宽高）
    image_id_to_info = {img["id"]: img for img in coco_data["images"]}
    # 构建映射：category_id → 类别名
    cat_id_to_name = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
    # 生成类别列表（用于obj.names）
    class_list = [cat["name"] for cat in sorted(coco_data["categories"], key=lambda x: x["id"])]

    # 遍历所有标注，转换格式+复制图片
    for ann in coco_data["annotations"]:
        # 获取对应图片的基础信息
        img_id = ann["image_id"]
        img_info = image_id_to_info[img_id]
        img_name = img_info["file_name"]
        img_w, img_h = img_info["width"], img_info["height"]

        # 自动复制图片到对应train/val目录（避免重复复制）
        src_img_path = os.path.join(IMAGES_PATH, img_name)
        dst_img_path = os.path.join(PROJECT_DATASET_ROOT, f"images/{split_type}", img_name)
        if not os.path.exists(dst_img_path):
            shutil.copy2(src_img_path, dst_img_path)

        # COCO bbox格式: [x_min, y_min, width, height] → 转换为YOLO归一化格式
        x_min, y_min, bbox_w, bbox_h = ann["bbox"]
        # 计算中心坐标 + 归一化（除以图片宽高，YOLO要求0-1范围）
        x_center = (x_min + bbox_w / 2) / img_w
        y_center = (y_min + bbox_h / 2) / img_h
        yolo_w = bbox_w / img_w
        yolo_h = bbox_h / img_h

        # 类别ID转换：COCO从1开始 → YOLO从0开始，自动减1
        yolo_class_id = ann["category_id"] - 1

        # 生成YOLO格式txt标注（与图片同名，.txt后缀）
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(PROJECT_DATASET_ROOT, f"labels/{split_type}", txt_name)

        # 追加写入（支持一张图多个缺陷标注，避免覆盖）
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {yolo_w:.6f} {yolo_h:.6f}\n")

    # 仅在训练集转换时生成obj.names（类别文件，自动从JSON读取）
    if split_type == "train":
        obj_names_path = os.path.join(PROJECT_DATASET_ROOT, "obj.names")
        with open(obj_names_path, "w", encoding="utf-8") as f:
            for class_name in class_list:
                f.write(f"{class_name}\n")
        print(f"✅ 已自动生成类别文件: {obj_names_path}")

    print(f"✅ {split_type}集转换完成！共处理 {len(image_id_to_info)} 张图片")
    return class_list


# 执行转换
print("🚀 开始转换训练集...")
train_classes = convert_coco_to_yolo(TRAIN_JSON, "train")
print("\n🚀 开始转换验证集...")
val_classes = convert_coco_to_yolo(VAL_JSON, "val")

# 验证训练/验证集类别一致性
if train_classes == val_classes:
    print(f"\n✅ 类别验证通过！共 {len(train_classes)} 类缺陷: {train_classes}")
else:
    print("\n⚠️ 警告：训练集与验证集类别不一致！请检查JSON文件")


# 生成YOLOv3训练必需的train.txt/val.txt（图片路径列表）
def generate_path_list(split_type):
    img_dir = os.path.join(PROJECT_DATASET_ROOT, f"images/{split_type}")
    txt_path = os.path.join(PROJECT_DATASET_ROOT, f"{split_type}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for img_name in os.listdir(img_dir):
            if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                # 写入相对路径（YOLOv3标准要求）
                f.write(f"dataset/images/{split_type}/{img_name}\n")
    print(f"✅ 已自动生成{split_type}路径列表: {txt_path}")


generate_path_list("train")
generate_path_list("val")

print("\n🎉 所有转换完成！数据集已100%适配YOLOv3项目")