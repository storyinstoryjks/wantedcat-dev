"""
opencv의 libGL.so.1 오류 해결 (나중에, init.sh로 만들면 됨)
1. pip install opencv-python
2. sudo apt-get update
    sudo apt-get install -y libgl1-mesa-glx
3. (경로 확인) ldconfig -p | grep libGL

"""

from ultralytics import settings, YOLO
from roboflow import Roboflow
import os, json, shutil, itertools, csv
import time
# from google.colab import files # CoLab 전용 api
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import optuna
import albumentations as A
from collections import Counter, defaultdict
import random
import itertools
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


## For YOLO모델(2번) : 사용자 업로드 사진 blob storage 다운로드 함수
def customer_upload_image_download(blob_storage_base_url, # list(blob_storage_url/origin/고객id/나비_n.jpg) -> /content/drive/MyDrive/KT AIVLE/Big_Project/home/추가사진
                                   cat_names, # google_drive 전용
                                   ):

  download_dir = 'tmp/origin/1/'
  os.makedirs(download_dir, exist_ok=True)

  cnts=[0]*len(cat_names)
  for i,name in enumerate(cat_names):
    file_idx=1
    for file in os.listdir(os.path.join(blob_storage_base_url, name)):
      if file.endswith('.jpg') or file.endswith('.png'):
        src = os.path.join(os.path.join(blob_storage_base_url, name), file)
        dst = os.path.join(download_dir, f"{name}_{file_idx}.jpg")
        shutil.copy2(src, dst)
        cnts[i]+=1
        file_idx+=1
    print(f"[저장완료] 고양이명: {name} / 개수: {cnts[i]}")


## For YOLO모델(2번) : 사용자 업로드 사진 bbox 추론 및 좌표 얻기
def bbox_predict_and_points(model, # best.pt (yolo(0)모델)
                            base_dir, # /tmp
                            img_dir, # origin/1
                            project_name, # /tmp/predict/1
                                          # conf0.5_iou0.7
                            conf, # 0.5
                            iou): # 0.7

  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
  img_path = os.path.join(BASE_DIR, base_dir, img_dir)
  project_path = os.path.join(base_dir, project_name, f"conf{conf}_iou{iou}")
  print(img_path)
  results = []
  origin_img_paths = []
  class_names = []
  for file in os.listdir(img_path):
    img_source = os.path.join(img_path, file)
    result = model.predict(source=img_source,
                               save=True,
                               project=project_path,
                               name="",
                               exist_ok=True,
                               conf=conf,
                               iou=iou)
    results.append(result[0])
    origin_img_paths.append(img_source)
    class_names.append(file.split('_')[0])

  print(f"[bbox 추론 완료] results: {len(results)}개 / origin_img_paths: {len(origin_img_paths)}개 / class_names: {len(class_names)}개")

  name_and_bbox = [] # {origin_img_path:"/tmp/origin/1/기쁨_1.jpg" ,class:"기쁨", xyxy:[]}

  for path, class_name, result in zip(origin_img_paths, class_names, results):
     item = {
         'origin_img_path' : path,
         'class' : class_name,
         'xyxy' : result.boxes.xyxy.tolist()
     }
     name_and_bbox.append(item)

  return name_and_bbox



## 동영상 이미지 추출
# 10분, 15fps 가정 : 600*15 = 9000장
def videos_extractor(output_base_dir, # /content/sample_mp4
                     video_name): # stream_2025-07-29_19-03
  # uploaded = files.upload()

  output_dir = os.path.join(output_base_dir, video_name, 'frames') # /content/sample_mp4/stream_2025-07-29_19-03/frames
  os.makedirs(output_dir, exist_ok=True)

  video_path = os.path.join(output_base_dir, video_name+".mp4") # '/content/sample_mp4/stream_2025-07-29_18-25.mp4'
  cap = cv2.VideoCapture(video_path)
  # cap = cv2.VideoCapture(uploaded)

  frame_count = 0
  success = True

  while success:
      success, frame = cap.read()
      if success:
          frame_filename = os.path.join(output_dir, f'frame_{frame_count:05d}.jpg')
          cv2.imwrite(frame_filename, frame)
          frame_count += 1

  cap.release()

  print(f"총 {frame_count}개의 프레임이 저장")


## 동영상 이미지 추출
# 30초에 1프레임 저장 : 10*2=20장
def videos_extractor_frame_interval(output_base_dir, video_name, frame_count, saved_count):
  # uploaded = files.upload() #

  #output_dir = '/content/sample_mp4/stream_2025-07-29_19-03/frames'
  output_dir = os.path.join(output_base_dir, video_name+"/frames")
  os.makedirs(output_dir, exist_ok=True)

  #video_path = '/content/sample_mp4/2025-07-29/stream_2025-07-29_18-25.mp4'
  cap = cv2.VideoCapture(os.path.join(output_base_dir, video_name+".mp4"))
  # cap = cv2.VideoCapture(uploaded)

  fps = cap.get(cv2.CAP_PROP_FPS)
  if frame_count==0:
    print(f"FPS: {fps}")
  # frame_interval = int(fps)  # 1초에 1프레임 저장
  # frame_interval = int(fps/2) # 1초에 2프레임 저장
  # frame_interval = int(fps * 5) # 5초에 1프레임 저장
  # frame_interval = int(fps * 10) # 10초에 1프레임 저장
  frame_interval = int(fps * 30) # 30초에 1프레임 저장
  # frame_interval = int(fps * 60) # 1분에 1프레임 저장

  #frame_count = 0
  #saved_count = 0
  success = True
  while success:
      success, frame = cap.read()
      if not success:
          break

      if frame_count % frame_interval == 0:
          frame_filename = os.path.join(output_dir, f'frame_{saved_count:05d}.jpg')
          cv2.imwrite(frame_filename, frame)
          saved_count += 1

      frame_count += 1

  cap.release()
  print(f"\t {saved_count-1}장 저장")

  return frame_count, saved_count

  #print(f"총 {saved_count}개의 프레임이 저장 (간격: {frame_interval})")


# def videos_extractor_frame_interval(output_base_dir, video_name, frame_count, saved_count):
# fc,sc = videos_extractor_frame_interval(os.path.join(BASE_DIR, 'sample_mp4'),
#                                         'stream_2025-07-29_19-03',
#                                         0,
#                                         0)
# start_t ~ end_t 구간의 모든 프레임별 이미지 추출
def videos_extractor_time_interval(output_base_dir, video_name, start_t, end_t):
    output_dir = os.path.join(output_base_dir, f"{video_name}_frames_time_{start_t}_{end_t}")
    os.makedirs(output_dir, exist_ok=True)

    video_path = os.path.join(output_base_dir, video_name + ".mp4")
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(start_t * fps)
    end_frame = int(end_t * fps)

    # 시작 프레임으로 이동
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame
    saved_count = 0

    while current_frame < end_frame:
        success, frame = cap.read()
        if not success:
            break

        frame_filename = os.path.join(output_dir, f'frame_{saved_count:05d}.jpg')
        cv2.imwrite(frame_filename, frame)
        saved_count += 1
        current_frame += 1

    cap.release()
    print(f"[완료] {start_t}초 ~ {end_t}초 구간에서 총 {saved_count}개의 프레임 저장 (FPS={fps})")


## 프레임별 이미지 -> 동영상(mp4)
def images_to_video(image_dir, output_path, fps=15):
    images = sorted([img for img in os.listdir(image_dir) if img.endswith(".jpg")])
    if not images:
        print("No images found.")
        return

    first_frame = cv2.imread(os.path.join(image_dir, images[0]))
    height, width, _ = first_frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img in images:
        frame = cv2.imread(os.path.join(image_dir, img))
        video_writer.write(frame)

    video_writer.release()
    print(f"[완료] {len(images)}장의 프레임을 기반으로 {output_path} 영상 생성 완료")


## 이미지를 x행 y열로 시각화
def show_images(path, save_one_path, cnt, x, y, font_base_path):
    image_files = sorted([
        f for f in os.listdir(path) if f.endswith('.jpg')
    ])

    image_files = image_files[:cnt]  # 필요한 개수만 잘라냄

    fig, axes = plt.subplots(x, y, figsize=(y * 4, x * 4))
    axes = axes.flatten()

    font_path = os.path.join(font_base_path, "NanumSquareR.ttf")
    font_prop = fm.FontProperties(fname=font_path, size=10)

    for i in range(x * y):
        if i < len(image_files):
            img_path = os.path.join(path, image_files[i])
            img = mpimg.imread(img_path)
            axes[i].imshow(img)
            axes[i].set_title(image_files[i], fontsize=10, fontproperties=font_prop)
            axes[i].axis('off')
        else:
            axes[i].axis('off')

    plt.tight_layout()

    if save_one_path:
        os.makedirs(os.path.dirname(save_one_path), exist_ok=True)
        fig.savefig(save_one_path, dpi=300)
        print(f"[INFO] 이미지 저장 완료: {save_one_path}")

    plt.show()


# 1. BBOX 잘라서 저장
def crop_bboxes_and_save(origin_img_path, bbox_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    img = cv2.imread(origin_img_path)

    cropped_paths = []
    for idx, (x1, y1, x2, y2) in enumerate(bbox_list):
        crop = img[int(y1):int(y2), int(x1):int(x2)]
        crop_path = os.path.join(save_dir, f'crop_{idx:02d}.jpg')
        cv2.imwrite(crop_path, crop)
        cropped_paths.append(crop_path)

    return cropped_paths

def crop_bboxes_and_save_demo(origin_img_path, bbox_list, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    img = cv2.imread(origin_img_path)

    frame_name = os.path.splitext(os.path.basename(origin_img_path))[0]

    cropped_paths = []
    for idx, (x1, y1, x2, y2) in enumerate(bbox_list):
        crop = img[int(y1):int(y2), int(x1):int(x2)]
        crop_path = os.path.join(save_dir, f'{frame_name}_crop_{idx:02d}.jpg')
        cv2.imwrite(crop_path, crop)
        cropped_paths.append(crop_path)

    return cropped_paths


# 2. YOLO로 예측
def classify_crops_with_yolo(crop_paths, yolo_model):
    class_names = []
    for path in crop_paths:
        results = yolo_model.predict(source=path, conf=0.5, iou=0.5, save=False)
        if len(results) > 0 and len(results[0].boxes.cls) > 0:
            class_id = int(results[0].boxes.cls[0])
            class_name = results[0].names[class_id]
        else:
            class_name = 'unknown'
        class_names.append(class_name)
    return class_names

# 2. YOLO로 예측
def classify_crops_with_yolo_dev(crop_dir, project_name, enhance_version, yolo_model):
    class_names = []
    file_names = []
    for file in os.listdir(crop_dir):
        crop_img_path = os.path.join(crop_dir, file)
        results = yolo_model.predict(source=crop_img_path, 
                                     conf=0.5, 
                                     iou=0.7, 
                                     save=True,
                                     project=project_name,
                                     name=enhance_version,
                                     exist_ok=True)
        if len(results) > 0 and len(results[0].boxes.cls) > 0: # 어처피 고양이 단일로 crop한거이기 때문에 0 또는 1임. (results[0].boxes.cls)
            class_id = int(results[0].boxes.cls[0])
            class_name = results[0].names[class_id]
        else:
            class_name = 'unknown'
        class_names.append(class_name)
        file_names.append(file)
    return class_names,file_names

# 2. YOLO로 예측
def classify_crops_with_yolo_demo(crop_dir, project_name, enhance_version, yolo_model):
    return_results = []
    for file in os.listdir(crop_dir):
        crop_img_path = os.path.join(crop_dir, file)
        results = yolo_model.predict(source=crop_img_path, 
                                     conf=0.5, 
                                     iou=0.7, 
                                     save=True,
                                     project=project_name,
                                     name=enhance_version,
                                     exist_ok=True)
        if len(results) > 0 and len(results[0].boxes.cls) > 0: # 어처피 고양이 단일로 crop한거이기 때문에 0 또는 1임. (results[0].boxes.cls)
            class_id = int(results[0].boxes.cls[0])
            class_name = results[0].names[class_id]
            confidence = round(float(results[0].boxes.conf[0]), 2)
        else:
            class_name = 'unknown'
            confidence = 0.0
        return_results.append({
            'file_name' : file,
            'class' : class_name,
            'conf' : confidence
        })
    return return_results

# 3. bbox에 클래스 이름 써서 원본 이미지에 그리기 (폐기)
"""
def draw_class_labels(origin_img_path, bbox_list, class_names, output_img_path):
    img = cv2.imread(origin_img_path)

    for (x1, y1, x2, y2), label in zip(bbox_list, class_names):
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        cv2.rectangle(img, pt1, pt2, (0, 255, 0), 2)
        cv2.putText(img, label, (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imwrite(output_img_path, img)
"""

# 3. bbox에 클래스 이름 써서 원본 이미지에 그리기
def draw_class_labels_with_conf(origin_img_path, bbox_list, label_list, output_img_path, font_base_path):
    # img = cv2.imread(origin_img_path)

    # OpenCV로 이미지 로드 → RGB 변환 → PIL 이미지로 변환
    img_cv = cv2.imread(origin_img_path)
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) #
    img_pil = Image.fromarray(img_rgb) #
    draw = ImageDraw.Draw(img_pil) #

    # 한글 폰트 경로 (NanumGothic 설치되어 있어야 함)
    font_path = os.path.join(font_base_path, "NanumSquareR.ttf")
    font = ImageFont.truetype(font_path, 32)

    # bbox 및 라벨 + confidence 표시
    for (x1, y1, x2, y2), label in zip(bbox_list, label_list):
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2), int(y2))
        draw.rectangle([pt1, pt2], outline=(0, 0, 255), width=3)  # 진한 파란색 bbox
        draw.text((pt1[0], pt1[1] - 35), label, font=font, fill=(255, 0, 0))  # 빨간색 글자

    # for (x1, y1, x2, y2), label in zip(bbox_list, label_list):
    #     pt1 = (int(x1), int(y1))
    #     pt2 = (int(x2), int(y2))
    #     cv2.rectangle(img, pt1, pt2, (255, 0, 0), 2)
    #     cv2.putText(img, label, (int(x1), int(y1) - 10),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    # cv2.imwrite(output_img_path, img)

    # PIL → OpenCV BGR 변환 후 저장
    img_final = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    cv2.imwrite(output_img_path, img_final)


# 3. bbox에 클래스 이름 써서 원본 이미지에 그리기
def visualize_one_frame(frame_id, enhanced_bbox_results, name_and_bbox, save_dir, font_base_path):
    # 1. frame_id로부터 관련 결과 추출
    target_filename_prefix = f"frame_{frame_id:05d}_crop_"

    # 해당 frame에 대한 예측 정보만 필터링
    results_for_frame = [r for r in enhanced_bbox_results if r["file_name"].startswith(target_filename_prefix)]

    # 2. name_and_bbox에서 해당 프레임에 대한 정보 찾기
    origin_img_filename = f"frame_{frame_id:05d}.jpg"
    match = next((item for item in name_and_bbox if origin_img_filename in item["origin_img_path"]), None)
    if not match:
        print(f"frame_{frame_id:05d}에 해당하는 원본 이미지가 없습니다.")
        return

    origin_img_path = match["origin_img_path"]
    bbox_list = match["xyxy"]

    # 3. bbox 인덱스를 기준으로 class + conf 결합한 라벨 생성
    label_list = []
    for r in results_for_frame:
        crop_index = int(r["file_name"].split("_")[-1].split(".")[0])  # 예: "00" from crop_00
        if crop_index < len(bbox_list):
            label = f"{r['class']} ({r['conf']:.2f})"
            label_list.append((crop_index, label))

    # 4. bbox 순서에 맞춰 라벨 정렬
    sorted_label_list = [None] * len(bbox_list)
    for idx, label in label_list:
        sorted_label_list[idx] = label

    # None인 라벨은 unknown으로 채움
    sorted_label_list = [l if l else "unknown" for l in sorted_label_list]

    # 5. 시각화 후 저장
    output_path = os.path.join(save_dir, f"final_frame_{frame_id:05d}.jpg")
    draw_class_labels_with_conf(origin_img_path, bbox_list, sorted_label_list, output_path, font_base_path)
    print(f"저장 완료: {output_path}")


# 3. bbox에 클래스 이름 써서 원본 이미지에 그리기 (실행함수 전체 이미지에 대해)
def visualize_all_frames(enhanced_bbox_results, name_and_bbox, save_dir, font_base_path):
    # 존재하는 프레임 id 추출 (예: frame_00000 -> 0)
    frame_ids = set([
        int(item['file_name'].split("_")[1]) for item in enhanced_bbox_results
    ])
    frame_ids = sorted(frame_ids)

    print(f"총 {len(frame_ids)}개의 프레임을 처리합니다...")

    for frame_id in frame_ids:
        try:
            visualize_one_frame(frame_id, enhanced_bbox_results, name_and_bbox, save_dir, font_base_path)
        except Exception as e:
            print(f"frame_{frame_id:05d} 처리 중 오류 발생: {e}")
            exit(0)


# 화질개선 : 샤프닝 기법 v1
def enhance_image_opencv_v1(image_path, output_path):
    img = cv2.imread(image_path)

    # 샤프닝 필터 적용
    sharpening_kernel = np.array([[0, -1, 0],
                                  [-1, 5, -1],
                                  [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, sharpening_kernel)

    # 히스토그램 평활화 (대비 향상) - YUV 공간
    yuv = cv2.cvtColor(sharpened, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    # 저장
    cv2.imwrite(output_path, enhanced)

def enhance_all_images_v1(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname)
            enhance_image_opencv_v1(in_path, out_path)


# 화질개선 : 샤프닝 기법 v2
"""
샤프닝 강화: Unsharp masking 기법 추가
디테일 보존 필터: cv2.bilateralFilter로 노이즈 감소 + 디테일 유지
CLAHE (적응형 히스토그램 평활화): 일반 equalizeHist보다 훨씬 자연스럽고 효과적
감마 보정: 밝기 개선
조절 가능한 파라미터로 향후 fine-tuning 가능
"""
def adjust_gamma(image, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(image, table)

def enhance_image_opencv_v2(image_path, output_path):
    img = cv2.imread(image_path)

    # 노이즈 제거 및 디테일 유지
    denoised = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    # 샤프닝 (Unsharp Masking)
    gaussian = cv2.GaussianBlur(denoised, (0, 0), sigmaX=3)
    unsharp = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)

    # CLAHE (적응형 히스토그램 평활화)
    lab = cv2.cvtColor(unsharp, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_enhanced = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 감마 보정 (조절 가능)
    final = adjust_gamma(enhanced, gamma=1.1)  # 밝기 조금 향상

    # 저장
    cv2.imwrite(output_path, final)

def enhance_all_images_v2(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname)
            enhance_image_opencv_v2(in_path, out_path)


# 화질개선 : 샤프닝 기법 v3
"""
v2 + 해상도 4배 증가 + 파라미터 미세 조절 (수동..)
"""
def enhance_image_opencv_v3(image_path, output_path, upscale_factor=4):
    img = cv2.imread(image_path)

    # 해상도 업스케일 (INTER_CUBIC)
    h, w = img.shape[:2]
    upscaled = cv2.resize(img, (w * upscale_factor, h * upscale_factor), interpolation=cv2.INTER_CUBIC)

    # 노이즈 제거 및 디테일 유지
    denoised = cv2.bilateralFilter(upscaled, d=9, sigmaColor=75, sigmaSpace=75)

    # 샤프닝 (Unsharp Masking)
    gaussian = cv2.GaussianBlur(denoised, (0, 0), sigmaX=2)
    unsharp = cv2.addWeighted(denoised, 1.8, gaussian, -0.8, 0)

    # CLAHE (적응형 히스토그램 평활화)
    lab = cv2.cvtColor(unsharp, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_enhanced = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 감마 보정 (조절 가능)
    enhanced = adjust_gamma(enhanced, gamma=1.15)

    # 경계선 강조 (Laplacian 기반)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Laplacian(gray, cv2.CV_64F)
    edges = cv2.convertScaleAbs(edges)
    edges_blur = cv2.GaussianBlur(edges, (3, 3), 0)
    edges_norm = cv2.normalize(edges_blur, None, 0, 1.0, cv2.NORM_MINMAX, cv2.CV_32F)

    img_float = enhanced.astype(np.float32) / 255.0
    sharpened = img_float + img_float * edges_norm[..., np.newaxis] * 0.4
    final = np.clip(sharpened * 255, 0, 255).astype(np.uint8)

    # 저장
    cv2.imwrite(output_path, final)

def enhance_all_images_v3(input_dir, output_dir, upscale_factor=4):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname)
            enhance_image_opencv_v3(in_path, out_path, upscale_factor=upscale_factor)