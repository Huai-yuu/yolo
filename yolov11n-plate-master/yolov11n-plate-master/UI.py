import sys
import os
import cv2
import time
import torch
import torch.nn as nn
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QFileDialog,
    QWidget, QVBoxLayout, QHBoxLayout
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap

# -------------------- 车牌识别相关函数 --------------------
# 从你提供的代码中导入（确保模块路径正确）
from plate_recognition.plateNet import myNet_ocr, myNet_ocr_color


# 能够读取中文路径的图片
def cv_imread(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
    return img


# 解码识别结果（去除重复字符）
def decodePlate(preds):
    pre = 0
    newPreds = []
    index = []
    for i in range(len(preds)):
        if preds[i] != 0 and preds[i] != pre:
            newPreds.append(preds[i])
            index.append(i)
        pre = preds[i]
    return newPreds, index


# 图像预处理：resize、归一化等
mean_value, std_value = (0.588, 0.193)


def image_processing(img, device):
    img = cv2.resize(img, (168, 48))
    # 注意：确保输入尺寸与训练时保持一致
    img = np.reshape(img, (48, 168, 3))
    img = img.astype(np.float32)
    img = (img / 255. - mean_value) / std_value
    img = img.transpose([2, 0, 1])
    img = torch.from_numpy(img)
    img = img.to(device)
    img = img.view(1, *img.size())
    return img


# 根据传入图像返回车牌号以及颜色（如果 is_color 为 True）
# 返回格式：如果 is_color 为 True 则返回 (plate, prob, plate_color, color_conf)
def get_plate_result(img, device, model, is_color=False):
    input_tensor = image_processing(img, device)
    if is_color:
        preds, color_preds = model(input_tensor)
        color_preds = torch.softmax(color_preds, dim=-1)
        color_conf, color_index = torch.max(color_preds, dim=-1)
        color_conf = color_conf.item()
    else:
        preds = model(input_tensor)
    preds = torch.softmax(preds, dim=-1)
    prob, index = preds.max(dim=-1)
    index = index.view(-1).detach().cpu().numpy()
    prob = prob.view(-1).detach().cpu().numpy()

    newPreds, new_index = decodePlate(index)
    prob = prob[new_index]
    # 定义车牌字符集合（包含汉字、字母、数字）
    plateName = r"#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"
    plate = ""
    for i in newPreds:
        plate += plateName[i]
    if is_color:
        # 定义颜色类别对应名称
        color = ['黑色', '蓝色', '绿色', '白色', '黄色']
        return plate, prob, color[color_index], color_conf
    else:
        return plate, prob


# 初始化车牌识别模型
def init_model(device, model_path, is_color=False):
    # 加载权重
    check_point = torch.load(model_path, map_location=device, weights_only=False)
    model_state = check_point['state_dict']
    cfg = check_point['cfg']
    color_classes = 5 if is_color else 0  # 如果需要颜色识别，则颜色类别数为 5
    model = myNet_ocr_color(
        num_classes=len(r"#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ险品"),
        export=True, cfg=cfg, color_num=color_classes)
    model.load_state_dict(model_state, strict=False)
    model.to(device)
    model.eval()
    return model


# -------------------- 全局设置 --------------------
device = torch.device('cuda') if torch.cuda.is_available() else torch.device("cpu")
MODEL_PATH = r"E:\YOLOv8carnumber\yolov8-plate-master\weights\plate_rec_color.pth"  # 请确认路径正确


# -------------------- PySide6 图形界面 --------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("车牌识别系统")
        self.resize(900, 700)

        # 显示原图和标注后的图像
        self.image_label = QLabel("请加载一张图片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: #ccc;")

        # 显示识别结果的文本标签
        self.result_label = QLabel("识别结果：")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("background-color: #eee; font-size: 16px;")

        # 按钮：加载图片、识别车牌
        self.btn_load = QPushButton("加载图片")
        self.btn_recognize = QPushButton("识别车牌")
        self.btn_recognize.setEnabled(False)

        # 布局设置
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_recognize)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.image_label, stretch=4)
        main_layout.addWidget(self.result_label, stretch=1)
        main_layout.addLayout(btn_layout)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # 信号连接
        self.btn_load.clicked.connect(self.load_image)
        self.btn_recognize.clicked.connect(self.recognize_plate)

        self.current_image = None  # 当前加载的图像
        # 初始化模型（注意加载模型可能需要一定时间）
        self.model = init_model(device, MODEL_PATH, is_color=True)

    def load_image(self):
        # 弹出文件选择对话框，选择图片文件
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.jpg *.png *.jpeg *.bmp)")
        if file_path:
            img = cv_imread(file_path)  # 使用自定义函数，支持中文路径
            if img is None:
                self.result_label.setText("加载图像失败！")
                return
            self.current_image = img
            qimg = self.convert_cv_to_qt(img)
            self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio))
            self.btn_recognize.setEnabled(True)
            self.result_label.setText("识别结果：")

    def recognize_plate(self):
        if self.current_image is None:
            self.result_label.setText("请先加载图片！")
            return

        # 调用识别函数，获取车牌号和颜色信息
        try:
            plate, prob, plate_color, color_conf = get_plate_result(self.current_image, device, self.model,
                                                                    is_color=True)
            result_text = f"车牌号：{plate}\n颜色：{plate_color}\n颜色置信度：{color_conf:.2f}"
        except Exception as e:
            result_text = f"识别出错：{e}"
        self.result_label.setText(result_text)

        # 可选：在图像上绘制识别结果
        #img_draw = self.current_image.copy()
        #cv2.putText(img_draw, plate, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        #qimg = self.convert_cv_to_qt(img_draw)
        #self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            #self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio))

    def convert_cv_to_qt(self, cv_img):
        """将 OpenCV BGR 图像转换为 QImage"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytesPerLine = ch * w
        qimg = QImage(rgb_image.data, w, h, bytesPerLine, QImage.Format_RGB888)
        return qimg


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
