from common.data_processing import *
from common.learning import *
from utils import *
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


## 0번 : 사용자 업로드 이미지 및 yolo모델(0번) 다운로드 받기
# 직접 폴더 삽입함.
# 추후에는 해당하는 customer_upload_image_download()를 수정해서 적용해야 함.

yolo0_best_model = YOLO('./best_model/yolo0/best.pt')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

## 1번 / 2-1번
"""
print("[1번/2-1번] YOLO모델(0번) : 사용자 업로드 이미지 bbox 예측")
print('='*100)
name_and_bbox = bbox_predict_and_points(model=yolo0_best_model,
                                        base_dir='tmp',
                                        img_dir='origin/1',
                                        project_name='predict/1',
                                        conf=0.5,
                                        iou=0.7)
print()
"""

## 2-2번 / 2-3번
"""
print("[2-2번/2-3번] 학습데이터셋 구성 : 원본 + 데이터 증강 (blob storage 누적 미구현)")
print('='*100)
start_time = time.time()
yaml_path, train_data_cnt, valid_data_cnt = config_train_datasets(name_and_bbox=name_and_bbox,
                                                                  ai_datasets_base_path=os.path.join(BASE_DIR,'tmp/datasets/1'))
end_time = time.time()
print(f'총 실행 시간: {(end_time-start_time)//60}분')
print(f"Train, Valid = {train_data_cnt}, {valid_data_cnt}")
print(yaml_path)
print()
"""

## 2-4번
"""
print("[2-4번] corrupt JPEG 복구 및 yolo모델(2번) 학습")
# corrupt JPEG restored and saved 해결
from PIL import Image
import os
from glob import glob
from tqdm import tqdm

for type_ in ['train', 'valid']:
  image_dir = f"tmp/datasets/1/{type_}/images"
  image_paths = glob(os.path.join(BASE_DIR, image_dir, "*.jpg"))

  for img_path in tqdm(image_paths):
      try:
          with Image.open(img_path) as img:
              img = img.convert("RGB")  # RGB 보장
              img.save(img_path, "JPEG", quality=95)
      except Exception as e:
          print(f"[ERROR] {img_path} - {e}")
print()
# yolo모델(2번) 학습 (개발단계이므로, 직접 업로드해서 사용)
# 모델 학습(훈련) : Best Hyperparameter
# start_time = time.time()
# best_model_config = Hybrid_FineTuning_YOLO(base_dir=BASE_DIR,
#                                          dataset_name='tmp/datasets/1',
#                                          train_output_name='yolo(2)_train_lab1_1',
#                                          epoch_list=[35],
#                                          model_list=['yolo11s'],
#                                            n_trial=1)
# end_time = time.time()
# print()
"""

## 3번
# print("[3번] YOLO모델(2번) 베스트 모델 가져오기")
# # yolo2_lab1_best_model_3_2 = YOLO(os.path.join(BASE_DIR, 'best_model/1/yolo2/yolo11s_ep35_optuna_lr000725/best.pt'))
yolo2_lab1_best_model_3_2 = YOLO(os.path.join(BASE_DIR, 'best_model/yolo2/yolo11s_ep35_optuna_lr000725/best.pt'))
# print()

#### YOLO모델(2번)에 해당되는 새로운 실험 : bbox별 Crop -> 화질 개선 -> YOLO모델(2번) 예측 -> (라벨get) -> 해당 bbox 좌표에 라벨 그리기 (프레임 이미지 1장으로 실험) ####
###############################################################################################################################

# 동영상 프레임별 이미지 추출
"""
print("[동영상 이미지 추출]")
fc,sc = videos_extractor_frame_interval(os.path.join(BASE_DIR, 'sample_mp4'),
                                        'stream_2025-07-29_19-03',
                                        0,
                                        0)
print(f"총 {sc}개의 프레임이 저장")
print()
"""

# YOLO모델(0번)으로 프레임별 이미지 bbox 예측
"""
print("[New 1] YOLO모델(0번)으로 프레임별 이미지 bbox 예측")
name_and_bbox = bbox_predict_and_points(model=yolo0_best_model,
                                        base_dir=os.path.join(BASE_DIR, 'sample_mp4'),
                                        img_dir='stream_2025-07-29_19-03/frames',
                                        project_name='predict_frames_3_3_yolo0',
                                        conf=0.5,
                                        iou=0.7)
print()
"""

# bbox 예측된 각 이미지의 bbox 영역 Crop (1장 테스트)
"""
print("[New 2] bbox 예측된 각 이미지의 bbox 영역 Crop (1장 테스트)")
cropped_images = crop_bboxes_and_save(name_and_bbox[0]['origin_img_path'], 
                                      name_and_bbox[0]['xyxy'], 
                                      os.path.join(BASE_DIR, 'cropped_bboxed_test'))
print()

print(name_and_bbox[0])
"""

# 화질 개선
# (1) chmod +x real_esrgan.sh : 나중에 Dockerfile 안에 넣어야 된다. 지금은 gitpod 실행할 때마다 실행.
# (2) ./real_esrgan.sh
# (3) pip install numpy==1.24.4 --force-reinstall --no-cache-dir
# 원래 numpy 버전 : 2.2.6
# 가장 안전 버전 조합
# torch==2.0.1+cu118
# torchvision==0.15.2+cu118
# numpy==1.24.4
# opencv-python==4.9.0.80
# 근데 이러면 cv2, yolo 훈련 과정에서 버전이 안맞아서 문제가 발생할 수 있음 -> venv 또는 Dockerfile로 배포해서 독립된 환경에서 Real-ESRGAN을 실행해야함..
# 즉, 새로운 pod를 만들어서 이미지를 주고 받아야함. (너무 복잡해짐) 깔끔하게 폐기
# 그냥 SharpningFilter로 화질 개선을 어떻게든 해보자.
"""
print("[New 3] 화질개선 v1~v3 (1장 테스트)")
enhance_all_images_v1(os.path.join(BASE_DIR, 'cropped_bboxed_test'), 
                      os.path.join(BASE_DIR, 'enhanced_v1_cropped_bboxes_test'))

enhance_all_images_v2(os.path.join(BASE_DIR, 'cropped_bboxed_test'), 
                      os.path.join(BASE_DIR, 'enhanced_v2_cropped_bboxes_test'))

enhance_all_images_v3(os.path.join(BASE_DIR, 'cropped_bboxed_test'), 
                      os.path.join(BASE_DIR, 'enhanced_v3_cropped_bboxes_test'))
print()
"""

"""
print("[New 4] 각 버전별 화질개선된 이미지를 yolo모델(2번)으로 라벨 분류 예측")
class_names, file_names = classify_crops_with_yolo_dev(crop_dir=os.path.join(BASE_DIR,'cropped_bboxed_test'), 
                                                       project_name="enhanced_yolo2_test", 
                                                       enhance_version="origin", 
                                                       yolo_model=yolo2_lab1_best_model_3_2) # 원본

class_names, file_names = classify_crops_with_yolo_dev(crop_dir=os.path.join(BASE_DIR,'enhanced_v1_cropped_bboxes_test'), 
                                                       project_name="enhanced_yolo2_test", 
                                                       enhance_version="v1", 
                                                       yolo_model=yolo2_lab1_best_model_3_2)

class_names, file_names = classify_crops_with_yolo_dev(crop_dir=os.path.join(BASE_DIR,'enhanced_v2_cropped_bboxes_test'), 
                                                       project_name="enhanced_yolo2_test", 
                                                       enhance_version="v2", 
                                                       yolo_model=yolo2_lab1_best_model_3_2)

class_names, file_names = classify_crops_with_yolo_dev(crop_dir=os.path.join(BASE_DIR,'enhanced_v3_cropped_bboxes_test'), 
                                                       project_name="enhanced_yolo2_test", 
                                                       enhance_version="v3", 
                                                       yolo_model=yolo2_lab1_best_model_3_2)
"""


#### YOLO모델(2번)에 해당되는 새로운 실험 : 프레임 이미지 전체 ####
###############################################################################################################################
# 동영상 프레임별 이미지 추출
"""
print("[동영상 이미지 추출]")
fc,sc = videos_extractor_frame_interval(os.path.join(BASE_DIR, 'sample_mp4'),
                                        'stream_2025-07-29_19-03',
                                        0,
                                        0)
print(f"총 {sc}개의 프레임이 저장")
print()
"""

"""
show_images(path=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/frames'), 
            save_one_path=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/frames/frame_interval20_origin_total_image.jpg'), 
            cnt=20, 
            x=5, y=4,
            font_base_path=BASE_DIR)
"""

# YOLO모델(0번)으로 프레임별 이미지 bbox 예측
"""
print("[New 1] YOLO모델(0번)으로 프레임별 이미지 bbox 예측")
name_and_bbox = bbox_predict_and_points(model=yolo0_best_model,
                                        base_dir=os.path.join(BASE_DIR, 'sample_mp4'),
                                        img_dir='stream_2025-07-29_19-03/frames',
                                        project_name='predict_frames_3_3_yolo0',
                                        conf=0.5,
                                        iou=0.7)
print()

show_images(path=os.path.join(BASE_DIR, 'sample_mp4/predict_frames_3_3_yolo0/conf0.5_iou0.7/predict'), 
            save_one_path=os.path.join(BASE_DIR, 'sample_mp4/predict_frames_3_3_yolo0/conf0.5_iou0.7/predict/frame_interval20_predict_conf0.5_iou0.7_total_image.jpg'), 
            cnt=20, 
            x=5, y=4,
            font_base_path=BASE_DIR)
"""

# bbox 예측된 각 이미지의 bbox 영역 Crop (전체)
"""
print("[New 2] bbox 예측된 각 이미지의 bbox 영역 Crop (전체)")
cropped_images = []
for e in name_and_bbox:
    cropped_image = crop_bboxes_and_save_demo(e['origin_img_path'], 
                                              e['xyxy'], 
                                              os.path.join(BASE_DIR, 'cropped_bboxed'))
    cropped_images.append(cropped_image)
print()
print(cropped_images[0])
print()
"""

# 화질 개선 (전체)
"""
print("[New 3] 화질개선 v1 (전체)")
enhance_all_images_v1(os.path.join(BASE_DIR, 'cropped_bboxed'), 
                      os.path.join(BASE_DIR, 'enhanced_v1_cropped_bboxes'))
print()
"""

# YOLO모델(2번)을 통해 라벨 분류 예측
"""
print("[New 4] v1버전으로 화질개선된 이미지를 yolo모델(2번)으로 라벨 분류 예측")
enhanced_bbox_results = classify_crops_with_yolo_demo(crop_dir=os.path.join(BASE_DIR,'enhanced_v1_cropped_bboxes'), 
                                                       project_name="enhanced_yolo2", 
                                                       enhance_version="v1", 
                                                       yolo_model=yolo2_lab1_best_model_3_2)
print()
for i in enhanced_bbox_results[:30]:
    print(i)
print()
unknown_cnt=0
for i in enhanced_bbox_results:
    if i['class']=='unknown':
        unknown_cnt+=1
print(f"전체 대비 unknown 수 : ({unknown_cnt} / {len(enhanced_bbox_results)})") # (11 / 55) : 80% 라벨 예측, 20% 라벨 unknown (이정도면..)
print()
"""

"""
print("[New 5] 원본 이미지에 라벨과 신뢰도 그리기")
# 원본 이미지에 class(라벨) 및 conf를 그리기
visualize_all_frames(
    enhanced_bbox_results=enhanced_bbox_results,
    name_and_bbox=name_and_bbox,
    save_dir=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/final'),
    font_base_path=BASE_DIR
)

# 최종 프레임별 이미지를 시각화하고 저장하기
show_images(path=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/final'), 
            save_one_path=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/final/frame_interval20_final_total_image.jpg'), 
            cnt=20, 
            x=5, y=4,
            font_base_path=BASE_DIR)
"""

#### YOLO모델(2번)에 해당되는 실전 테스트 (stream_2025-07-29_19-03.mp4 : 0초~30초 구간을 bbox 및 라벨을 그려 다시 동영상으로 만들기) ####
###############################################################################################################################
# 동영상 프레임별 이미지 추출

print("[동영상 이미지 추출]")

videos_extractor_time_interval(
    output_base_dir=os.path.join(BASE_DIR, 'sample_mp4'),
    video_name="stream_2025-07-29_19-03",
    start_t=0,
    end_t=30
) # 30초*15fps = 450장 기대

print()


# YOLO모델(0번)으로 프레임별 이미지 bbox 예측
print("[New 1] YOLO모델(0번)으로 프레임별 이미지 bbox 예측")
name_and_bbox = bbox_predict_and_points(model=yolo0_best_model,
                                        base_dir=os.path.join(BASE_DIR, 'sample_mp4'),
                                        img_dir='stream_2025-07-29_19-03_frames_time_0_30',
                                        project_name='predict_frames_all_yolo0',
                                        conf=0.5,
                                        iou=0.7)
print()


# bbox 예측된 각 이미지의 bbox 영역 Crop (전체)

print("[New 2] bbox 예측된 각 이미지의 bbox 영역 Crop (전체)")
cropped_images = []
for e in name_and_bbox:
    cropped_image = crop_bboxes_and_save_demo(e['origin_img_path'], 
                                              e['xyxy'], 
                                              os.path.join(BASE_DIR, 'cropped_bboxed_all'))
    cropped_images.append(cropped_image)
print()
print(cropped_images[0])
print()


# 화질 개선 (전체)

print("[New 3] 화질개선 v1 (전체)")
enhance_all_images_v1(os.path.join(BASE_DIR, 'cropped_bboxed_all'), 
                      os.path.join(BASE_DIR, 'enhanced_v1_cropped_bboxes_all'))
print()


# YOLO모델(2번)을 통해 라벨 분류 예측

print("[New 4] v1버전으로 화질개선된 이미지를 yolo모델(2번)으로 라벨 분류 예측")
enhanced_bbox_results = classify_crops_with_yolo_demo(crop_dir=os.path.join(BASE_DIR,'enhanced_v1_cropped_bboxes_all'), 
                                                       project_name="enhanced_yolo2_all", 
                                                       enhance_version="v1", 
                                                       yolo_model=yolo2_lab1_best_model_3_2)
print()
for i in enhanced_bbox_results[:30]:
    print(i)
print()
unknown_cnt=0
for i in enhanced_bbox_results:
    if i['class']=='unknown':
        unknown_cnt+=1
print(f"전체 대비 unknown 수 : ({unknown_cnt} / {len(enhanced_bbox_results)})") # 전체 대비 unknown 수 : (108 / 1526)
                                                                               # unknown 약 7%, 라벨링 약 93% (오 생각보다 좋은데?)
print()


# 원본 이미지에 class(라벨) 및 conf를 그리기
print("[New 5] 원본 이미지에 라벨과 신뢰도 그리기")
visualize_all_frames(
    enhanced_bbox_results=enhanced_bbox_results,
    name_and_bbox=name_and_bbox,
    save_dir=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/final_all'),
    font_base_path=BASE_DIR
)


# 동영상으로 합치기
print("[New 5] 원본 이미지에 라벨과 신뢰도 그리기")
images_to_video(image_dir=os.path.join(BASE_DIR, 'sample_mp4/stream_2025-07-29_19-03/final_all'), 
                output_path=os.path.join(BASE_DIR, 'reconstructed_0_30_bbox.mp4'), 
                fps=15)


