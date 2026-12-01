# Video-Mosaic

五人、兩週 Python 影片隱私保護專案。使用者手動指定要保留的人物區域，後續在連續鏡頭內追蹤；其他偵測到的人臉進行遮蔽。此版本為**開發框架**，不是完整影片處理系統。僅提供可執行的合成資料示範、UI 原型及部分介面測試。

## 快速開始（Windows PowerShell）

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
