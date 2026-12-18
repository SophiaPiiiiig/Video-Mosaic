"""SCRFD-10G (buffalo_l/det_10g.onnx) 人臉偵測；不辨識身分。
依官方 SCRFD 的 3 層 FPN、2 anchors、distance-to-box 格式實作。
只支援該模型常見的 6/9 組輸出（分數、距離、可選關鍵點）。
參考：https://github.com/deepinsight/insightface/tree/master/detection/scrfd
"""
from pathlib import Path
import numpy as np


def nms(boxes, scores, threshold=0.4):
    """保留分數較高的框，去除重複偵測。座標為 x1,y1,x2,y2。"""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    area = np.maximum(0, boxes[:, 2]-boxes[:, 0]) * np.maximum(0, boxes[:, 3]-boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.maximum(hi-lo, 0), axis=1)
        union = area[i]+area[rest]-inter
        overlap = np.divide(inter, union, out=np.zeros_like(inter), where=union>0)
        order = rest[overlap <= threshold]
    return np.asarray(keep, dtype=int)


def decode(outputs, width, height, confidence):
    """將 SCRFD 三層輸出轉為模型輸入圖上的矩形框與信心值。"""
    if len(outputs) not in (6, 9):
        raise ValueError(f"不支援的模型輸出數量：{len(outputs)}；請使用 det_10g.onnx")
    boxes, scores = [], []
    for i, stride in enumerate((8, 16, 32)):
        score = np.asarray(outputs[i]).reshape(-1)
        distance = np.asarray(outputs[i+3]).reshape(-1, 4)
        yy, xx = np.indices((height//stride, width//stride))
        centers = np.repeat(np.stack((xx, yy), axis=-1).reshape(-1, 2), 2, axis=0)*stride
        if len(score) != len(centers) or len(distance) != len(centers):
            raise ValueError(f"stride={stride} 模型輸出尺寸不符，請確認權重及輸入尺寸")
        valid = np.isfinite(score) & (score >= confidence) & np.isfinite(distance).all(axis=1)
        c = centers[valid]
        d = distance[valid]*stride
        boxes.append(np.column_stack((c[:, 0]-d[:, 0], c[:, 1]-d[:, 1],
                                      c[:, 0]+d[:, 2], c[:, 1]+d[:, 3])))
        scores.append(score[valid])
    return np.concatenate(boxes).astype(np.float32), np.concatenate(scores)


class SCRFDFaceDetector:
    def __init__(self, confidence=0.5, model_path="models/det_10g.onnx",
                 input_size=640, tiles=1, nms_threshold=0.4):
        import onnxruntime as ort
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"找不到模型：{model_path}")
        if not 0 < confidence <= 1 or input_size < 32 or input_size % 32:
            raise ValueError("confidence 需為 0~1；input_size 需為正的 32 倍數")
        if tiles not in (1, 2, 3):
            raise ValueError("tiles 必須是 1、2 或 3")
        self.confidence = confidence
        self.tiles = tiles
        self.nms_threshold = nms_threshold
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.width = self.height = input_size
        # 靜態模型不能任意調整輸入大小。
        h, w = inp.shape[-2:]
        if isinstance(h, int) and isinstance(w, int) and (h, w) != (input_size, input_size):
            raise ValueError(f"模型固定輸入為 {w}x{h}，請使用相符的 --size")
        if len(self.session.get_outputs()) not in (6, 9):
            raise ValueError("不是支援的 SCRFD-10G 輸出格式")

    def _infer(self, frame):
        import cv2
        h, w = frame.shape[:2]
        # 等比例縮放，未使用區域補黑，不扭曲人臉。
        scale = min(self.width/w, self.height/h)
        rw, rh = max(1, int(w*scale)), max(1, int(h*scale))
        padded = np.zeros((self.height, self.width, 3), np.uint8)
        padded[:rh, :rw] = cv2.resize(frame, (rw, rh))
        # 模型需要 RGB、NCHW 與標準化。
        blob = cv2.dnn.blobFromImage(padded, 1/128.0,
            (self.width, self.height), (127.5,)*3, swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})
        boxes, scores = decode(outputs, self.width, self.height, self.confidence)
        boxes[:, [0, 2]] *= w/rw
        boxes[:, [1, 3]] *= h/rh
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        valid = (boxes[:, 2]>boxes[:, 0]) & (boxes[:, 3]>boxes[:, 1])
        boxes, scores = boxes[valid], scores[valid]
        keep = nms(boxes, scores, self.nms_threshold)
        return boxes[keep], scores[keep]

    def detect_scored(self, frame):
        """整張圖 + 選用重疊切片，再全域 NMS。回原始座標。"""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("影格必須是 BGR uint8 三通道影像")
        h, w = frame.shape[:2]
        if not h or not w:
            raise ValueError("空影格")
        boxes, scores = self._infer(frame)
        all_boxes, all_scores = [boxes], [scores]
        if self.tiles > 1:
            # 每塊向外增加約 15% 的寬高，以降低邊界切斷人臉的問題。
            for iy in range(self.tiles):
                for ix in range(self.tiles):
                    x0 = max(0, int((ix-0.15)*w/self.tiles))
                    y0 = max(0, int((iy-0.15)*h/self.tiles))
                    x1 = min(w, int((ix+1.15)*w/self.tiles))
                    y1 = min(h, int((iy+1.15)*h/self.tiles))
                    b, s = self._infer(frame[y0:y1, x0:x1])
                    b += np.array([x0,y0,x0,y0], dtype=np.float32)
                    all_boxes.append(b)
                    all_scores.append(s)
        boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
        result = []
        for i in nms(boxes, scores, self.nms_threshold):
            x1,y1 = np.floor(boxes[i,:2]).astype(int)
            x2,y2 = np.ceil(boxes[i,2:]).astype(int)
            if x2>x1 and y2>y1:
                result.append(((int(x1),int(y1),int(x2-x1),int(y2-y1)),float(scores[i])))
        return result

    def detect_faces(self, frame):
        """與原本 B 模組相同：回傳 list[(x,y,w,h)]。"""
        return [box for box, _ in self.detect_scored(frame)]

    def close(self):
        self.session = None


class EnhancedSCRFDFaceDetector(SCRFDFaceDetector):
    """加入影像前處理的 SCRFD 人臉偵測器。"""

    def __init__(self, confidence=0.5):

        import cv2

        # 設定模型路徑
        model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "det_10g.onnx"
        )

        # 初始化原本的 SCRFD 偵測器
        super().__init__(
            confidence=confidence,
            model_path=str(model_path),
            input_size=640,
            tiles=2,
            nms_threshold=0.4
        )

        # Gamma Correction
        self.gamma = 0.6

        # 預先建立 Gamma 查找表
        self.gamma_table = (
            (np.arange(256) / 255.0) ** self.gamma * 255
        ).astype(np.uint8)

        # 初始化 CLAHE
        self.clahe = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        )

    def preprocess(self, frame):
        """執行亮度及局部對比增強。"""

        import cv2

        # 1. Gamma Correction
        enhanced = cv2.LUT(frame, self.gamma_table)

        # 2. 轉換到 LAB 色彩空間
        lab = cv2.cvtColor(
            enhanced, cv2.COLOR_BGR2LAB
        )

        # 3. 分離亮度與色彩
        l, a, b = cv2.split(lab)

        # 4. 對亮度通道進行 CLAHE
        l = self.clahe.apply(l)

        # 5. 合併通道
        lab = cv2.merge((l, a, b))

        # 6. 轉回 BGR
        return cv2.cvtColor(
            lab, cv2.COLOR_LAB2BGR
        )

    def detect_scored(self, frame):

        # 先執行影像前處理
        enhanced_frame = self.preprocess(frame)

        # 再交給原本 SCRFD 進行偵測
        return super().detect_scored(enhanced_frame)