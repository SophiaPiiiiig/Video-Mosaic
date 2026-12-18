# Video-Mosaic

## 人臉偵測模型(12.19最新版)

本專案提供兩種人臉偵測模式，可於網頁側邊欄自行切換。

| 偵測模型 | 模式 | 適用情境 |
| --- | --- | --- |
| MediaPipe | 快速模式 | 一般影片、近距離人臉 |
| SCRFD-10G | 高精度模式 | 演唱會、低光源、遠距離及小尺寸人臉 |

SCRFD 模式額外加入以下影像處理技術：

- Gamma Correction（亮度校正）
- CLAHE（局部對比增強）
- 分區人臉偵測
- NMS（重複偵測框去除）

影像前處理僅供人臉偵測使用，不會改變最終輸出影片的亮度與色彩。

## SCRFD 模型下載與設定

MediaPipe 模式不需要額外下載模型。

若要使用 SCRFD 高精度模式，需自行下載 ONNX 模型權重。

### 1. 下載模型

從 InsightFace 官方 GitHub 下載 buffalo_l 模型套件：

- [下載 buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)
- [InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)

### 2. 解壓縮模型

將下載的 `buffalo_l.zip` 解壓縮。

本專案僅需要以下檔案：

`det_10g.onnx`

其餘 ONNX 模型不需要放入本專案。

### 3. 放置模型

在 Video-Mosaic 專案根目錄建立 `models` 資料夾，
並將 `det_10g.onnx` 放入其中。

專案目錄結構如下：

```text
Video-Mosaic/
├── models/
│   └── det_10g.onnx
├── modules/
├── tests/
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

請確認模型的檔名與放置路徑正確：

`models/det_10g.onnx`

### 4. 安裝或更新依賴套件

啟動原本的 Python 虛擬環境：

```powershell
.\.venv\Scripts\Activate.ps1
```

安裝最新版本專案所需的套件：

```powershell
python -m pip install -r requirements.txt
```

檢查套件相容性：

```powershell
python -m pip check
```

### 5. 確認 SCRFD 模型可以正常載入

```powershell
python -c "from modules.detector_factory import create_detector; d = create_detector('scrfd'); d.close(); print('SCRFD OK')"
```

若顯示 `SCRFD OK`，代表模型已成功初始化。

### 6. 啟動網頁

```powershell
python -m streamlit run app.py
```

瀏覽器網址：

http://localhost:8501

於網頁側邊欄的「人臉偵測模型」選項中，
選擇 SCRFD（高精度模式）即可使用。

### 注意事項

- SCRFD 模型權重未包含在本專案的 GitHub Repository 中。
- 若未下載 SCRFD 模型，仍可使用 MediaPipe 模式。
- SCRFD 加入影像前處理及分區偵測，因此處理時間可能較長。
- 本專案於本地端執行，不會將影片上傳至雲端進行模型推論。
- InsightFace 預訓練模型僅供非商業研究用途，本專案用於課程學習與研究展示。
- 自動人臉偵測仍可能發生漏偵測或誤偵測，輸出影片須經人工確認。

五人、兩週 Python 影片隱私保護專案。使用者手動指定要保留的人物區域，後續在連續鏡頭內追蹤；其他偵測到的人臉進行遮蔽。此版本為**開發框架**，不是完整影片處理系統。僅提供可執行的合成資料示範、UI 原型及部分介面測試。

## 快速開始（Windows PowerShell）(V1)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mock
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

建議先驗證 Python 3.11 與套件相容性。requirements 尚未鎖定版本。mock 產出 output/mock_demo.ppm，為合成圖形而非實際影片。FFmpeg 若需要由 A 確認安裝方式。模型由 B 選擇並記錄合法取得方式，不提交私人素材。

## 分工

| 人員 | 檔案 | 任務 | 分支 |
|---|---|---|---|
| A | modules/video_io.py | 讀取、metadata、逐幀寫入、音訊、資源釋放 | feature/video-io |
| B | modules/face_detector.py | 模型初始化、偵測、座標轉換、信心門檻 | feature/face-detector |
| C | modules/target_tracker.py | 手動指定、區域追蹤、失敗處理、遮蔽清單 | feature/target-tracker |
| D | modules/mosaic.py | 馬賽克、高斯模糊、黑色遮蔽、邊界 | feature/mosaic |
| E | main.py, app.py | UI、流程控制、進度、下載、整合 | feature/app-ui |

各人負責對應 tests/test_*.py。E 管理共同設定與 contracts.py，介面變更需全員同意。

## 共用契約

- Frame：NumPy uint8，形狀 (height,width,3)，BGR。
- Box：(x,y,w,h)，整數像素，左上角起算，原始影格座標。
- B：FaceDetector.detect_faces(frame) -> list[Box]，無偵測回傳 []。
- C：TargetTracker.set_target(frame, box) 初始化；track_target(frame, faces) -> TrackingResult。追蹤失敗不豁免任何已偵測人臉。
- D：apply_mosaic(frame, boxes, mode, strength) -> 新影格；不得修改原始輸入。強度 1–100。
- A：get_video_info -> width,height,fps,total_frames；read_frames -> iterator；writer 寫入後必須釋放；merge_audio 將原始音訊合併至最終檔案。
- E：process_video -> 輸出路徑；以第一幀選擇目標，未選擇則遮蔽全部已偵測人臉。第一幀初始化後才處理後續影格。進度 callback 接收已處理及總影格數（未知總數用 0）。

流程：A 讀取 → B 偵測 → C 選擇遮蔽區域 → D 處理 → A 輸出 → E 顯示結果。

## GitHub 協作

組長建立名為 Video-Mosaic 的空白 Private repository（不要初始化 README），解壓後在專案根目錄執行：

```bash
git init -b main
git add .
git commit -m "chore: initialize Video-Mosaic scaffold"
git remote add origin https://github.com/YOUR_USERNAME/Video-Mosaic.git
git push -u origin main
```

在 Settings 邀請其他四人為 collaborators。其他成員 clone 後，從 main 建立自己的分支，例如 B：

```bash
git clone https://github.com/YOUR_USERNAME/Video-Mosaic.git
cd Video-Mosaic
git switch -c feature/face-detector
git push -u origin feature/face-detector
```

每次完成小功能，執行測試後 commit、push，再在 GitHub 建立 PR 至 main。至少一位組員審查。每日先 commit 或保存未完成修改，再更新：

```bash
git switch main
git pull --ff-only origin main
git switch feature/face-detector
git merge main
```

不直接修改 main，不強制推送，不提交影片及虛擬環境。PR 合併後，下一項工作從最新 main 建立新分支。

## 14 天里程碑

- Day 1–2：環境、介面、分支及測試資料確認。
- Day 3–5：各模組獨立開發；C/E 可先用模擬 boxes。
- Day 6–7：A+B+D 整合，輸出全部偵測人臉遮蔽影片。
- Day 8–10：加入指定區域追蹤、UI。
- Day 11–13：音訊、例外處理、測試、修正。
- Day 14：展示及文件。

## 限制

先支援 15–60 秒、720p、單一連續鏡頭、單一指定人物、離線處理。追蹤不是身分辨識，鏡頭切換、遮擋或偵測遺漏可能造成錯誤；輸出須人工確認，不能保證匿名化。測試素材需有授權。

# Video-Mosaic(V2)

基於 Python、OpenCV、MediaPipe 與 Streamlit 的影片人臉追蹤及馬賽克處理系統。

使用者可以上傳影片，指定欲保留的人臉，系統會嘗試持續追蹤指定人物，並對其他偵測到的人臉進行遮蔽。

## Features 功能介紹

- 影片上傳及預覽
- 自動人臉偵測
- 指定目標人臉
- CSRT 目標追蹤
- 影片起始影格選擇
- 像素馬賽克、高斯模糊及黑色遮蔽
- 人臉偵測門檻與遮蔽強度設定
- 影片處理進度顯示
- 原始音訊合併
- 處理結果預覽及下載

## Project Structure 專案架構

| 檔案 | 負責功能 |
|---|---|
| modules/video_io.py | 影片讀取、寫入及音訊合併 |
| modules/face_detector.py | 人臉偵測 |
| modules/target_tracker.py | 目標追蹤與遮蔽判斷 |
| modules/mosaic.py | 馬賽克處理 |
| modules/contracts.py | 共用資料結構與介面 |
| main.py | 後端功能整合 |
| app.py | Streamlit 網頁介面 |
| tests/ | 自動化測試 |
| requirements.txt | Python 套件依賴 |

## Installation 安裝方式

### 1. 環境需求

- Python 3.11.9（64-bit）
- Git
- VS Code（建議）

### 2. 下載專案

第一次下載：

```
git clone https://github.com/SophiaPiiiiig/Video-Mosaic.git
cd Video-Mosaic
```

如果已經下載過專案，請先保存個人修改，再更新 main：

```
git fetch origin
git switch main
git merge --ff-only origin/main
```

### 3. 建立虛擬環境

以下指令適用於 Windows PowerShell：

```
py -3.11 -m venv .venv
```

啟動虛擬環境：

```
.\.venv\Scripts\Activate.ps1
```

如果 PowerShell 限制腳本執行，可在目前終端機執行：

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

再重新啟動虛擬環境。

### 4. 安裝套件

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

檢查套件相容性：

```
python -m pip check
```

請勿自行升級 MediaPipe、NumPy 或 OpenCV，以免發生相容性問題。

## Usage 使用方式

### 啟動網頁

```
python -m streamlit run app.py
```

瀏覽器網址：

http://localhost:8501

本專案於本地端執行，不需要 Streamlit 帳號或雲端服務。

### 操作流程

1. 上傳影片。
2. 選擇欲開始追蹤的影格。
3. 選擇欲保留的人臉。
4. 設定人臉偵測門檻。
5. 選擇馬賽克模式與強度。
6. 開始影片處理。
7. 預覽及下載處理完成的影片。

若欲停止網頁服務，請在終端機按下 Ctrl + C。

## Testing 自動化測試

```
python -m pytest -v
```

## Team Responsibilities 組員分工

| 成員 | 負責功能 |
|---|---|
| A | 影片讀寫及音訊合併 |
| B | 人臉偵測 |
| C | 指定目標追蹤 |
| D | 馬賽克影像處理 |
| E | 系統整合及 Streamlit 網頁介面 |

## Development Workflow 開發流程

main 分支保留目前整合完成的穩定版本。

新增功能或修正錯誤時，請先更新 main，再建立新的功能分支。

```
git fetch origin
git switch main
git merge --ff-only origin/main
git switch -c feature/new-feature
```

完成修改及測試後，提交程式碼並建立 Pull Request，經過確認後合併至 main。

請勿將虛擬環境、測試影片及輸出影片等不必要的檔案提交至 Repository。

## Known Limitations 已知限制

- 遠距離、模糊、側臉及快速移動的人臉可能無法穩定偵測。
- 目標追蹤依賴人臉偵測結果。
- 目標遺失後暫不支援自動恢復追蹤。
- 高解析度或長時間影片可能需要較長的處理時間。
- 本系統為課程專案原型，無法保證所有人臉均被完整遮蔽。
- 目前採用本地端執行方式，尚未進行雲端部署。
