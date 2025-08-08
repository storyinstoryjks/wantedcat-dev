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


## GridSearch
def GridSearch_YOLO(epochs,
                    lr0s,
                    models,
                    base_dir,
                    dataset_name,
                    train_output_name,
                    csv_name):

  data_path = os.path.join(base_dir, dataset_name, 'data.yaml')
  base_project = os.path.join(base_dir, train_output_name, 'gridsearch')
  result_csv = os.path.join(base_dir, train_output_name, csv_name)

  results = []
  for epoch, lr0, model_name in itertools.product(epochs, lr0s, models):
      run_name = f"{model_name}_ep{epoch}_lr{lr0}"
      model_path = os.path.join(base_dir, f"{model_name}.pt")

      # print(f"Training: {run_name}")
      model = YOLO(model=f"{model_name}.pt", task='detect')
      model.train(
          model=model_path,
          data=data_path,
          epochs=epoch,
          seed=20,
          pretrained=True,
          project=base_project,
          name=run_name,
          lr0=lr0,
          optimizer='Adam'
      )

      model_val = model.val(data=data_path,
                          split="val",
                          save=True,
                          project=base_project,
                          name=f"val_ep{epoch}_lr{lr0}")

      metrics_path = os.path.join(base_project, run_name, "results.csv")
      if os.path.exists(metrics_path):
          with open(metrics_path) as csvfile:
              reader = csv.DictReader(csvfile)
              rows = list(reader)

              # 가장 높은 mAP50을 가진 row -> best.pt 기준
              best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", 0)))

              map50 = float(best_row.get("metrics/mAP50(B)", 0))
              precision = float(best_row.get("metrics/precision(B)", 0))
              recall = float(best_row.get("metrics/recall(B)", 0))

              mp, mr, map50_val, map5095 = model_val.box.mean_results()
              val_precision = mp
              val_recall = mr
              val_map50 = map50_val

              results.append({
                  "model": model_name,
                  "epochs": epoch,
                  "lr0": lr0,
                  "run_name": run_name,
                  "map50": map50,
                  "precision": precision,
                  "recall": recall,
                  "val_map50": val_map50,
                  "val_precision": val_precision,
                  "val_recall": val_recall
              })

  # 상위 1개 추출
  #results.sort(key=lambda x: x["map50"], reverse=True)
  results.sort(key=lambda x: x["val_map50"], reverse=True)
  top1 = results[:1]

  # print("GridSearch : Top 2 조합:")
  # for r in top2:
  #     print('\t',r)

  with open(result_csv, "w", newline="") as f:
      writer = csv.DictWriter(f, fieldnames=results[0].keys())
      writer.writeheader()
      writer.writerows(results)

  return top1


## Optuna
def Optuna_FineTuning_TOP1(top1,
                           base_dir,
                           dataset_name,
                           train_output_name,
                           csv_name,
                           n_trials,
                           lr_range_start,
                           lr_range_end):

    data_path = os.path.join(base_dir, dataset_name, 'data.yaml')
    base_project = os.path.join(base_dir, train_output_name, 'optuna')
    result_csv = os.path.join(base_dir, train_output_name, csv_name)

    results = []
    for config in top1:
        model_name = config["model"]
        fixed_epochs = config["epochs"]
        model_path = os.path.join(base_dir, f"{model_name}.pt") # /content/yolo11n.pt
        id_tag = f"{model_name}_ep{fixed_epochs}" # yolo11n_ep30

        def objective(trial):
            lr0 = trial.suggest_float("lr0", lr_range_start, lr_range_end, log=True)
            run_name = f"{id_tag}_optuna_{trial.number}_lr{lr0:.5f}" # yolo11n_ep30_optuna_1_lr0.001

            model = YOLO(model=f"{model_name}.pt", task='detect')
            model.train(
                model=model_path,
                data=data_path,
                epochs=fixed_epochs,
                seed=20,
                pretrained=True,
                project=base_project, # /content/yolo(0)_train/optuna
                name=run_name, # yolo11n_ep30_optuna_1_lr0.001
                lr0=lr0
            )

            model_val = model.val(data=data_path,
                                split="val",
                                save=True,
                                project=base_project,
                                name=f"val_ep{fixed_epochs}_lr{lr0}")

            metrics_path = os.path.join(base_project, run_name, "results.csv")
            with open(metrics_path) as csvfile:
                reader = csv.DictReader(csvfile)
                rows = list(reader)

                # 가장 높은 mAP50을 가진 row -> best.pt 기준
                best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50(B)", 0.0)))

                map50 = float(best_row.get("metrics/mAP50(B)", 0.0))
                precision = float(best_row.get("metrics/precision(B)", 0.0))
                recall = float(best_row.get("metrics/recall(B)", 0.0))

            mp, mr, map50_val, map5095 = model_val.box.mean_results()
            val_precision = mp
            val_recall = mr
            val_map50 = map50_val

            trial.set_user_attr("best_model_path", os.path.join(base_project, run_name, "weights", "best.pt"))
            trial.set_user_attr("precision", precision)
            trial.set_user_attr("recall", recall)
            trial.set_user_attr("val_map50", val_map50)
            trial.set_user_attr("val_precision", val_precision)
            trial.set_user_attr("val_recall", val_recall)

            return map50

        print(f"\nOptuna 시작 : [{id_tag}]")
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        best_model_path = study.best_trial.user_attrs["best_model_path"]
        precision = study.best_trial.user_attrs.get("precision", 0.0)
        recall = study.best_trial.user_attrs.get("recall", 0.0)
        val_map50 = study.best_trial.user_attrs.get("val_map50", 0.0)
        val_precision = study.best_trial.user_attrs.get("val_precision", 0.0)
        val_recall = study.best_trial.user_attrs.get("val_recall", 0.0)

        print(f"\t Best model for [{id_tag}] saved to: {best_model_path}")
        print(f"\t Best (Train mAP50, precision, recall): ({study.best_value:.4f}, {precision:.4f}, {recall:.4f})")
        print(f"\t Best (Val   mAP50, precision, recall): ({val_map50:.4f}, {val_precision:.4f}, {val_recall:.4f})")
        print(f"\t Best params: {study.best_params}")

        results.append({
            'model_path': best_model_path,
            'mAP50': study.best_value,
            'precision': precision,
            'recall': recall,
            'val_map50': val_map50,
            'val_precision': val_precision,
            'val_recall': val_recall,
            'params': study.best_params
        })

    results.sort(key=lambda x: x["val_map50"], reverse=True)

    with open(result_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    return results


## Hybrid
def Hybrid_FineTuning_YOLO(base_dir,
                           dataset_name,
                           train_output_name,
                           epoch_list,
                           model_list,
                           n_trial):

  top1_gridsearch_results = GridSearch_YOLO(epochs=epoch_list,
                                          lr0s=[0.001],
                                          models=model_list,
                                          base_dir=base_dir,
                                          dataset_name=dataset_name,
                                          train_output_name=train_output_name,
                                          csv_name='gridsearch_results.csv')

  optuna_results = Optuna_FineTuning_TOP1(top1_gridsearch_results,
                                        base_dir,
                                        dataset_name,
                                        train_output_name,
                                        csv_name='optuna_results.csv',
                                        n_trials=n_trial,
                                        lr_range_start=0.001,
                                        lr_range_end=0.01)

  #return optuna_results[0]['model_path']
  return optuna_results[0] # 최종 best 모델
