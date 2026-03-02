import sys
import os
import copy
import time
import torch
import cv2
import numpy as np

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QTabWidget, QTextEdit
)
from PySide6.QtCore import Qt, QThread, Signal, Slot, QTimer
from PySide6.QtGui import QImage, QPixmap

# -------------------- 导入你已有的模块 --------------------
from ultralytics.nn.tasks import attempt_load_weights
from plate_recognition.plate_rec import get_plate_result, init_model, cv_imread
from plate_recognition.double_plate_split_merge import get_split_merge
from fonts.cv_puttext import cv2ImgAddText


# -------------------- 车牌定位与识别相关函数 --------------------
#递归遍历目录获取所有文件路径
def allFilePath(rootPath, allFIleList):
    fileList = os.listdir(rootPath)
    for temp in fileList:
        if os.path.isfile(os.path.join(rootPath, temp)):
            allFIleList.append(os.path.join(rootPath, temp))
        else:
            allFilePath(os.path.join(rootPath, temp), allFIleList)

#透视变换矫正车牌区域
def four_point_transform(image, pts):
    rect = pts.astype('float32')
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

#图像预处理：保持比例填充至固定尺寸
def letter_box(img, size=(640, 640)):
    h, w, _ = img.shape
    r = min(size[0] / h, size[1] / w)
    new_h, new_w = int(h * r), int(w * r)
    new_img = cv2.resize(img, (new_w, new_h))
    left = int((size[1] - new_w) / 2)
    top = int((size[0] - new_h) / 2)
    right = size[1] - left - new_w
    bottom = size[0] - top - new_h
    img = cv2.copyMakeBorder(new_img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, left, top

#加载YOLO检测模型
def load_model(weights, device):
    model = attempt_load_weights(weights, device=device)
    return model
#坐标格式转换：中心坐标转边界框
def xywh2xyxy(det):
    y = det.clone()
    y[:, 0] = det[:, 0] - det[:, 2] / 2
    y[:, 1] = det[:, 1] - det[:, 3] / 2
    y[:, 2] = det[:, 0] + det[:, 2] / 2
    y[:, 3] = det[:, 1] + det[:, 3] / 2
    return y
#自定义非极大值抑制（NMS）实现，NMS算法实现

def my_nums(dets, iou_thresh):
    y = dets.clone()
    y_box_score = y[:, :5]
    index = torch.argsort(y_box_score[:, -1], descending=True)
    keep = []
    while index.size()[0] > 0:
        i = index[0].item()
        keep.append(i)
        x1 = torch.maximum(y_box_score[i, 0], y_box_score[index[1:], 0])
        y1 = torch.maximum(y_box_score[i, 1], y_box_score[index[1:], 1])
        x2 = torch.minimum(y_box_score[i, 2], y_box_score[index[1:], 2])
        y2 = torch.minimum(y_box_score[i, 3], y_box_score[index[1:], 3])
        zero_ = torch.tensor(0).to(device)
        w = torch.maximum(zero_, x2 - x1)
        h = torch.maximum(zero_, y2 - y1)
        inter_area = w * h
        nuion_area1 = (y_box_score[i, 2] - y_box_score[i, 0]) * (y_box_score[i, 3] - y_box_score[i, 1])
        union_area2 = (y_box_score[index[1:], 2] - y_box_score[index[1:], 0]) * (
                    y_box_score[index[1:], 3] - y_box_score[index[1:], 1])
        iou = inter_area / (nuion_area1 + union_area2 - inter_area)
        idx = torch.where(iou <= iou_thresh)[0]
        index = index[idx + 1]
    return keep

#恢复原始图像坐标系
def restore_box(dets, r, left, top):
    dets[:, [0, 2]] = dets[:, [0, 2]] - left
    dets[:, [1, 3]] = dets[:, [1, 3]] - top
    dets[:, :4] /= r
    return dets

#检测结果后处理流程
def post_processing(prediction, conf, iou_thresh, r, left, top):
    prediction = prediction.permute(0, 2, 1).squeeze(0)
    xc = prediction[:, 4:6].amax(1) > conf
    x = prediction[xc]
    if not len(x):
        return []
    boxes = x[:, :4]
    boxes = xywh2xyxy(boxes)
    score, index = torch.max(x[:, 4:6], dim=-1, keepdim=True)
    x = torch.cat((boxes, score, x[:, 6:14], index), dim=1)
    score = x[:, 4]
    keep = my_nums(x, iou_thresh)
    x = x[keep]
    x = restore_box(x, r, left, top)
    return x

#图像预处理流程
def pre_processing(img, opt, device):
    img, r, left, top = letter_box(img, (opt.img_size, opt.img_size))
    # 转 BGR -> RGB, HWC -> CHW
    img = img[:, :, ::-1].transpose((2, 0, 1)).copy()
    img = torch.from_numpy(img).to(device).float() / 255.0
    img = img.unsqueeze(0)
    return img, r, left, top

#完整车牌检测识别流程上
def det_rec_plate(img, img_ori, detect_model, plate_rec_model):
    result_list = []
    img, r, left, top = pre_processing(img, opt, device)
    predict = detect_model(img)[0]
    outputs = post_processing(predict, 0.3, 0.5, r, left, top)
    for output in outputs:
        result_dict = {}
        output = output.squeeze().cpu().numpy().tolist()
        rect = output[:4]
        rect = [int(x) for x in rect]
        label = output[-1]
        roi_img = img_ori[rect[1]:rect[3], rect[0]:rect[2]]
        if int(label):
            roi_img = get_split_merge(roi_img)
        plate_number, rec_prob, plate_color, color_conf = get_plate_result(roi_img, device, plate_rec_model,
                                                                           is_color=True)
        result_dict['plate_no'] = plate_number
        result_dict['plate_color'] = plate_color
        result_dict['rect'] = rect
        result_dict['detect_conf'] = output[4]
        result_dict['roi_height'] = roi_img.shape[0]
        result_dict['color_conf'] = color_conf
        result_dict['plate_type'] = int(label)
        result_list.append(result_dict)
    return result_list

#可视化绘制检测结果
def draw_result(orgimg, dict_list, is_color=False):
    result_str = ""
    for result in dict_list:
        rect_area = result['rect']
        x, y, w, h = rect_area[0], rect_area[1], rect_area[2] - rect_area[0], rect_area[3] - rect_area[1]
        padding_w = 0.05 * w
        padding_h = 0.11 * h
        rect_area[0] = max(0, int(x - padding_w))
        rect_area[1] = max(0, int(y - padding_h))
        rect_area[2] = min(orgimg.shape[1], int(rect_area[2] + padding_w))
        rect_area[3] = min(orgimg.shape[0], int(rect_area[3] + padding_h))
        height_area = result['roi_height']
        result_p = result['plate_no']
        if result['plate_type'] == 0:
            result_p += " " + result['plate_color']
        else:
            result_p += " " + result['plate_color'] + "双层"
        result_str += result_p + " "
        cv2.rectangle(orgimg, (rect_area[0], rect_area[1]), (rect_area[2], rect_area[3]), (0, 0, 255), 2)
        labelSize = cv2.getTextSize(result_p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        if rect_area[0] + labelSize[0][0] > orgimg.shape[1]:
            rect_area[0] = int(orgimg.shape[1] - labelSize[0][0])
        orgimg = cv2.rectangle(orgimg,
                               (rect_area[0], int(rect_area[1] - round(1.6 * labelSize[0][1]))),
                               (int(rect_area[0] + round(1.2 * labelSize[0][0])), rect_area[1] + labelSize[1]),
                               (255, 255, 255), cv2.FILLED)
        orgimg = cv2ImgAddText(orgimg, result_p, rect_area[0],
                               int(rect_area[1] - round(1.6 * labelSize[0][1])), (0, 0, 0), 21)
    print(result_str)
    return orgimg, result_str


# -------------------- 全局参数及模型初始化 --------------------
class Opt:
    def __init__(self):
        self.img_size = 640


opt = Opt()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DETECT_MODEL_PATH = r'D:\work\yolov11n-plate-master\yolov11n-plate-master\weights\yolov11n.pt'
REC_MODEL_PATH = r'D:\work\yolov11n-plate-master\yolov11n-plate-master\weights\plate_rec_color.pth'

detect_model = load_model(DETECT_MODEL_PATH, device)
plate_rec_model = init_model(device, REC_MODEL_PATH, is_color=True)
detect_model.eval()
total = sum(p.numel() for p in detect_model.parameters())
total_1 = sum(p.numel() for p in plate_rec_model.parameters())
print("yolov11 detect params: %.2fM, rec params: %.2fM" % (total / 1e6, total_1 / 1e6))


# -------------------- 视频与摄像头处理线程 --------------------
class VideoThread(QThread):
    frameProcessed = Signal(np.ndarray, str)

    def __init__(self, capture, parent=None):
        super().__init__(parent)
        self.capture = capture
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.capture.read()
            if not ret:
                break
            frame_ori = copy.deepcopy(frame)
            try:
                result_list = det_rec_plate(frame, frame_ori, detect_model, plate_rec_model)
                processed_frame, result_str = draw_result(frame, result_list)
            except Exception as e:
                result_str = f"识别错误: {e}"
                processed_frame = frame
            self.frameProcessed.emit(processed_frame, result_str)
            time.sleep(0.03)
        self.capture.release()

    def stop(self):
        self.running = False


# -------------------- 高级图形界面 --------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的车牌定位与识别系统")
        self.resize(1200, 900)
        self.setStyleSheet("""
            QMainWindow { background-color: #f0f0f0; }
            QLabel { font-family: Arial; }
            QPushButton { background-color: #4CAF50; color: white; padding: 8px 16px; border-radius: 4px; }
            QPushButton:disabled { background-color: #a5d6a7; }
            QTextEdit { background-color: #ffffff; border: 1px solid #ccc; font-size: 14px; }
        """)

        self.tabs = QTabWidget()
        self.imageTab = ImageTab()
        self.videoTab = VideoTab()
        self.cameraTab = CameraTab()

        self.tabs.addTab(self.imageTab, "图片模式")
        self.tabs.addTab(self.videoTab, "视频文件模式")
        self.tabs.addTab(self.cameraTab, "摄像头模式")

        self.setCentralWidget(self.tabs)


# -------------------- 图片模式 --------------------
class ImageTab(QWidget):
    def __init__(self):
        super().__init__()
        self.current_image = None

        self.image_label = QLabel("请加载图片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("background-color: #ccc;")

        # 使用 QTextEdit 替换原来的 QPlainTextEdit 以支持 HTML 显示
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将在此显示...")

        self.btn_load = QPushButton("加载图片")
        self.btn_process = QPushButton("定位并识别车牌")
        self.btn_process.setEnabled(False)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_process)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label, stretch=4)
        layout.addWidget(self.result_text, stretch=1)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

        self.btn_load.clicked.connect(self.load_image)
        self.btn_process.clicked.connect(self.process_image)

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png *.bmp)")
        if file_path:
            img = cv2.imread(file_path)
            if img is None:
                self.result_text.setPlainText("加载图像失败！")
                return
            self.current_image = img
            qimg = self.convert_cv_to_qt(img)
            self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio))
            self.result_text.setHtml("<p style='font-size:16px; text-align:center;'>图片加载成功，请点击‘定位并识别车牌’按钮。</p>")
            self.btn_process.setEnabled(True)

    def process_image(self):
        if self.current_image is None:
            self.result_text.setPlainText("请先加载图片！")
            return
        img = self.current_image.copy()
        img_ori = copy.deepcopy(img)
        t0 = time.time()
        #调用模型进行检测 model(img)
        result_list = det_rec_plate(img, img_ori, detect_model, plate_rec_model)
        processed_img, result_str = draw_result(img, result_list)
        t1 = time.time()
        process_time = (t1 - t0) * 1000
        qimg = self.convert_cv_to_qt(processed_img)
        self.image_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio))
        self.result_text.setHtml(f"""
            <div style="background-color:#e0f7fa; border:2px solid #00838f; border-radius:8px; padding:10px;">
                <h3 style="color:#006064; text-align:center;">识别结果</h3>
                <p style="font-size:16px; color:#004d40; text-align:center;">{result_str}</p>
                <p style="font-size:14px; text-align:right; color:#004d40;">处理时间: {process_time:.1f} ms</p>
            </div>
        """)

    def convert_cv_to_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytesPerLine = ch * w
        return QImage(rgb_image.data, w, h, bytesPerLine, QImage.Format_RGB888)


# -------------------- 视频文件模式 --------------------
class VideoTab(QWidget):
    def __init__(self):
        super().__init__()
        self.capture = None
        self.video_thread = None

        self.video_label = QLabel("请选择视频文件")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: #ccc;")

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将在此显示...")

        self.btn_load = QPushButton("加载视频文件")
        self.btn_start = QPushButton("开始播放")
        self.btn_stop = QPushButton("停止播放")
        self.btn_stop.setEnabled(False)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_load)
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)

        layout = QVBoxLayout()
        layout.addWidget(self.video_label, stretch=4)
        layout.addWidget(self.result_text, stretch=1)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

        self.btn_load.clicked.connect(self.load_video)
        self.btn_start.clicked.connect(self.start_video)
        self.btn_stop.clicked.connect(self.stop_video)

    def load_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi *.mov *.mkv)")
        if file_path:
            self.capture = cv2.VideoCapture(file_path)
            if not self.capture.isOpened():
                self.result_text.setPlainText("无法打开视频文件！")
                return
            self.result_text.setHtml("<p style='font-size:16px; text-align:center;'>视频加载成功，请点击‘开始播放’。</p>")
            self.btn_start.setEnabled(True)

    def start_video(self):
        if self.capture is None:
            self.result_text.setPlainText("请先加载视频文件！")
            return
        self.video_thread = VideoThread(self.capture)
        self.video_thread.frameProcessed.connect(self.update_frame)
        self.video_thread.start()
        self.btn_stop.setEnabled(True)
        self.btn_start.setEnabled(False)

    def stop_video(self):
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.quit()
            self.video_thread.wait()
            self.video_thread = None
            self.btn_stop.setEnabled(False)
            self.btn_start.setEnabled(True)
            self.result_text.append("<p style='font-size:14px; color:#bf360c;'>视频播放已停止。</p>")

    @Slot(np.ndarray, str)
    def update_frame(self, frame, result_str):
        qimg = self.convert_cv_to_qt(frame)
        self.video_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio))
        self.result_text.setHtml(f"""
            <div style="background-color:#fff3e0; border:2px solid #fb8c00; border-radius:8px; padding:10px;">
                <h3 style="color:#e65100; text-align:center;">识别结果</h3>
                <p style="font-size:16px; color:#bf360c; text-align:center;">{result_str}</p>
            </div>
        """)

    def convert_cv_to_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytesPerLine = ch * w
        return QImage(rgb_image.data, w, h, bytesPerLine, QImage.Format_RGB888)


# -------------------- 摄像头模式 --------------------
class CameraTab(QWidget):
    def __init__(self):
        super().__init__()
        self.capture = None
        self.camera_thread = None

        self.camera_label = QLabel("摄像头未启动")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 480)
        self.camera_label.setStyleSheet("background-color: #ccc;")

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("识别结果将在此显示...")

        self.btn_start = QPushButton("启动摄像头")
        self.btn_stop = QPushButton("停止摄像头")
        self.btn_stop.setEnabled(False)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)

        layout = QVBoxLayout()
        layout.addWidget(self.camera_label, stretch=4)
        layout.addWidget(self.result_text, stretch=1)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

        self.btn_start.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_camera)

    def start_camera(self):
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            self.result_text.setPlainText("无法启动摄像头！")
            return
        self.camera_thread = VideoThread(self.capture)
        self.camera_thread.frameProcessed.connect(self.update_frame)
        self.camera_thread.start()
        self.btn_stop.setEnabled(True)
        self.btn_start.setEnabled(False)

    def stop_camera(self):
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.quit()
            self.camera_thread.wait()
            self.camera_thread = None
        self.btn_stop.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.result_text.append("<p style='font-size:14px; color:#2e7d32;'>摄像头已停止。</p>")

    @Slot(np.ndarray, str)
    def update_frame(self, frame, result_str):
        qimg = self.convert_cv_to_qt(frame)
        self.camera_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.camera_label.width(), self.camera_label.height(), Qt.KeepAspectRatio))
        self.result_text.setHtml(f"""
            <div style="background-color:#e8f5e9; border:2px solid #43a047; border-radius:8px; padding:10px;">
                <h3 style="color:#2e7d32; text-align:center;">识别结果</h3>
                <p style="font-size:16px; color:#1b5e20; text-align:center;">{result_str}</p>
            </div>
        """)

    def convert_cv_to_qt(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytesPerLine = ch * w
        return QImage(rgb_image.data, w, h, bytesPerLine, QImage.Format_RGB888)


# -------------------- 程序入口 --------------------
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
