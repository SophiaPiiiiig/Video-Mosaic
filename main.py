"""Owner E: 整合影片讀寫、人臉偵測、追蹤及馬賽克。"""
import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable
from modules.contracts import Box


def process_video(input_path: str, output_path: str, target_box: Box | None = None,
                  mode: str = 'pixel', strength: int = 60,
                  progress: Callable[[int, int], None] | None = None,
                  *, start_frame: int = 0, confidence: float = 0.5,
                  model_type: str = "mediapipe"
                  ) -> str:
    """處理整部影片。start_frame 為指定目標的影格編號（從 0 開始）。

    指定影格之前，或未選擇目標時，遮蔽所有已偵測人臉。
    progress(已處理影格數, 總影格數)；未知總數以 0 表示。
    """
    # 延後匯入：原本的 --mock 示範仍可在沒有影像套件時執行。
    from modules.video_io import (get_video_info, read_frames, create_writer,
                                  write_frame, close_writer, merge_audio)
    from modules.detector_factory import create_detector
    from modules.target_tracker import TargetTracker
    from modules.mosaic import apply_mosaic

    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if source == output:
        raise ValueError('輸出路徑不可與原始影片相同。')
    if output.suffix.lower() != '.mp4':
        raise ValueError('輸出檔案必須是 MP4。')
    if not isinstance(start_frame, int) or isinstance(start_frame, bool) or start_frame < 0:
        raise ValueError('起始影格必須是非負整數。')
    if not 0 < confidence <= 1:
        raise ValueError('confidence 必須大於 0 且不超過 1。')
    if mode not in ('pixel', 'blur', 'black'):
        raise ValueError('不支援的遮蔽模式。')
    if not isinstance(strength, int) or isinstance(strength, bool) or not 1 <= strength <= 100:
        raise ValueError('遮蔽強度必須是 1～100 的整數。')

    # A：取得原始影片資訊，建立輸出時使用相同 FPS 與尺寸。
    info = get_video_info(str(source))
    total = max(0, int(info['total_frames']))
    if not math.isfinite(info['fps']) or info['fps'] <= 0:
        raise ValueError('無法取得有效的影片 FPS。')
    if info['width'] <= 0 or info['height'] <= 0:
        raise ValueError('影片解析度無效。')
    if info['width'] % 2 or info['height'] % 2:
        raise ValueError('目前 MP4 編碼流程需要偶數寬高，請先轉換影片尺寸。')
    if target_box is not None and total and start_frame >= total:
        raise ValueError('選擇的影格超出影片範圍。')
    output.parent.mkdir(parents=True, exist_ok=True)

    # 暫存無聲影片與最終成品；成功後才移動到指定輸出路徑。
    # 暫存目錄會自動清理，避免留下半成品。
    with TemporaryDirectory(prefix='mosaic_', dir=str(output.parent)) as temp:
        silent = str(Path(temp) / 'silent.mp4')
        final = str(Path(temp) / 'final.mp4')
        # 可選擇不同人臉辨識模型
        detector = create_detector(model_type=model_type,
                                    confidence=confidence
                                    )
        tracker = None
        frames = None
        writer = None
        count = 0
        initialized = False

        try:
            # B、C：每部影片只建立一次物件，不可每幀重新初始化。
            tracker = TargetTracker(
                max_lost_frames=max(1,round(info['fps']*5))
            )
            frames = read_frames(str(source))
            writer = create_writer(silent, info)
            if not writer.isOpened():
                raise RuntimeError('無法建立影片寫入器。')
            if progress is not None:
                progress(0, total)

            for index, frame in enumerate(frames):
                # B：輸入原始 BGR 影格，回傳 (x, y, w, h) 清單。
                faces = detector.detect_faces(frame)

                # C：只有到達指定影格時，才初始化指定人物。
                # 選擇前仍以未初始化狀態執行 C，保留其遮蔽歷史。
                if target_box is not None and index == start_frame:
                    # set_target 會清空 C 的歷史；保留這之前的遮蔽框
                    # 以免剛好漏偵測的人臉立即解除遮蔽。
                    previous_masks = list(tracker.mask_history)
                    tracker.set_target(frame, target_box)
                    tracker.mask_history = previous_masks
                    initialized = True

                # 第一幀初始化後，也要在同一幀呼叫 track_target。
                # 沒有目標或追蹤失敗時，C 回傳全部已偵測人臉及歷史遮蔽框。
                result = tracker.track_target(frame, faces)
                boxes = result['mosaic_boxes']
                if not result['tracking_ok']:
                    # 額外確保沒有豁免任何目前已偵測到的人臉。
                    boxes = list(dict.fromkeys([*boxes, *faces]))

                # D：回傳新的 BGR 影格；不可將除錯框寫入正式輸出。
                processed = apply_mosaic(frame, boxes, mode=mode, strength=strength)

                # 為測試用，正式介面中不保留
                # # ===== DEBUG START =====
                # import cv2

                # # 紅框：最終遮蔽範圍
                # for x, y, w, h in boxes:
                #     cv2.rectangle(
                #         processed,
                #         (x, y), (x + w, y + h),
                #         (0, 0, 255), 2
                #     )

                # # 綠框：目前認定的追蹤目標
                # if result["target_box"] is not None:
                #     x, y, w, h = result["target_box"]
                #     cv2.rectangle(
                #         processed,
                #         (x, y), (x + w, y + h),
                #         (0, 255, 0), 2
                #     )

                # # 顯示影格編號、FSM 狀態及遺失幀數
                # debug_text = (
                #     f"Frame: {index} | "
                #     f"State: {tracker.state.name} | "
                #     f"Lost: {tracker.lost_frames}"
                # )

                # cv2.putText(
                #     processed, debug_text,
                #     (20, 30),
                #     cv2.FONT_HERSHEY_SIMPLEX,
                #     0.7, (0, 255, 255), 2
                # )
                # # ===== DEBUG END =====

                # A：立即寫入，避免把整部影片的影格存進記憶體。
                write_frame(writer, processed)
                count += 1
                if progress is not None:
                    progress(count, total)
        finally:
            # 即使中途發生錯誤，也要釋放影片及模型資源。
            try:
                if writer is not None:
                    close_writer(writer)
            finally:
                try:
                    if frames is not None:
                        frames.close()
                finally:
                    try:
                        if tracker is not None:
                            tracker.reset_tracker()
                    finally:
                        detector.close()

        if count == 0:
            raise RuntimeError('影片沒有可讀取的影格。')
        if target_box is not None and not initialized:
            raise ValueError('影片結束前未讀到指定影格。')
        if total and count != total:
            raise RuntimeError(f'讀到 {count} 幀，與影片標示的 {total} 幀不符。')
        silent_info = get_video_info(silent)
        if silent_info['total_frames'] != count:
            raise RuntimeError('無聲影片的輸出影格數不正確。')
        # A：先關閉 writer，再合併音訊，以免影片尚未完整存檔。
        merge_audio(str(source), silent, final)
        final_info = get_video_info(final)
        if (final_info['width'], final_info['height'], final_info['total_frames']) != (info['width'], info['height'], count):
            raise RuntimeError('合併音訊後的影片尺寸或影格數不一致。')
        os.replace(final, output)
    return str(output_path)


def mock_demo(output: str = 'output/mock_demo.ppm') -> str:
    """保留原始框架的合成圖示範，讓既有測試仍然可以使用。"""
    w, h = 320, 180
    pixels = bytearray([35, 42, 55] * w * h)
    for index, (x, y) in enumerate([(35, 80), (135, 35), (235, 80)]):
        for yy in range(y, y + 55):
            for xx in range(x, x + 50):
                color = (215, 170, 140) if index == 1 else ((95, 105, 120) if ((xx-x)//8+(yy-y)//8)%2 else (160, 150, 145))
                pos = (yy*w+xx)*3
                pixels[pos:pos+3] = bytes(color)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f'P6\n{w} {h}\n255\n'.encode() + pixels)
    return str(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Video-Mosaic')
    parser.add_argument('--mock', action='store_true', help='產生合成示範圖片')
    parser.add_argument('--input', help='原始影片路徑')
    parser.add_argument('--output', default='output/result.mp4')
    parser.add_argument('--target-box', nargs=4, type=int, metavar=('X', 'Y', 'W', 'H'))
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--confidence', type=float, default=0.5)
    parser.add_argument('--mode', choices=['pixel', 'blur', 'black'], default='pixel')
    parser.add_argument('--strength', type=int, default=60)
    args = parser.parse_args()
    if args.mock:
        print(mock_demo())
    elif args.input:
        def show_progress(done, total):
            print(f'\r已處理 {done}/{total or "?"} 幀', end='', flush=True)
        result = process_video(args.input, args.output,
                               tuple(args.target_box) if args.target_box else None,
                               args.mode, args.strength, show_progress,
                               start_frame=args.start_frame, confidence=args.confidence)
        print(f'\n輸出完成：{result}')
    else:
        parser.print_help()
