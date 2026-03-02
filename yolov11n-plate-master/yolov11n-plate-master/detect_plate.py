from ultralytics import YOLO

# 加载预训练的YOLOv8n模型
model = YOLO('/yolov11n-plate-master/weights/yolov11n.pt')

# 在'bus.jpg'上运行推理，并附加参数
model.predict('E:\YOLOv8carnumber\yolov8-plate-master\imgs\double_yellow.jpg',
              save=True, imgsz=320, conf=0.5)