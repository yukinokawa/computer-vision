# Computer Vision

이미지 분류 모델의 학습 코드를 디버깅하고, skip connection의 효과를 실험으로 확인한 PyTorch 프로젝트입니다.

| 프로젝트 | 내용 | 핵심 개념 | 시기 |
|:---|:---|:---|:---|
| [CIFAR-100 Skip Connection](./cifar100-skip-connection) | 파라미터 수가 같은 두 CNN으로 skip connection의 효과 비교 | residual block, pre-activation, GAP | 2026년 11월 |

## 프로젝트 소개

### CIFAR-100 Skip Connection

깊이, 분류기, skip connection을 함께 바꾸면 CNN의 정확도가 올라도 무엇의 효과인지 알 수 없습니다. 그래서 층 구성, 파라미터 수, 초깃값, 학습 조건을 그대로 두고 최종 모델에서 skip connection만 빼서 비교했습니다.

![세 모델의 train/test loss와 accuracy. 15 epoch 동안 skip이 있는 모델의 loss가 가장 낮고 accuracy가 가장 높음](./cifar100-skip-connection/images/learning_curves.png)

| 모델 | 파라미터 수 | Test accuracy |
|:---|---:|---:|
| SimpleCNN (버그 수정 후) | 837,700 | 46.28% |
| 최종 모델에서 skip 제거 | 882,308 | 53.22% |
| **최종 모델** | **882,308** | **61.37%** |

- **디버깅:** 전처리, 모델, 학습, 평가 코드의 버그 8개를 고쳤습니다. 그중 6개는 오류 없이 학습이 끝까지 진행되어 알아채기 어려운 버그였습니다.
- **모델 개선:** 다섯 차례 실험으로 처음 모델보다 파라미터를 37.9% 줄이면서 test accuracy를 39.74%에서 61.47%로 높였습니다. 위 표의 61.37%는 같은 모델을 다시 학습한 결과입니다.
- **비교 실험:** Skip connection을 빼면 test accuracy가 8.15%p, train accuracy가 11.52%p 낮아졌습니다.

Seed 하나로 15 epoch만 학습한 결과입니다. 버그별 원인, 실험 과정, 한계는 [CIFAR-100 Skip Connection README](./cifar100-skip-connection/README.md)에 있습니다.

## 실행 방법

Google Colab의 GPU 런타임에서 실행합니다. 데이터셋은 자동으로 내려받습니다.

1. 아래 링크로 노트북을 열고 런타임 유형을 GPU로 바꿉니다.
2. 첫 번째 코드 셀의 `WORK_DIR`을 결과를 저장할 Google Drive 경로로 바꾼 뒤, 위에서부터 차례로 실행합니다.

| 노트북 | 내용 |
|:---|:---|
| [`fixed_train.ipynb`](https://colab.research.google.com/github/yukinokawa/computer-vision/blob/main/cifar100-skip-connection/fixed_train.ipynb) | 버그를 고친 SimpleCNN 학습 |
| [`skip_train.ipynb`](https://colab.research.google.com/github/yukinokawa/computer-vision/blob/main/cifar100-skip-connection/skip_train.ipynb) | 최종 모델 학습, `TRAIN_WITH_SKIP = False`로 바꾸면 skip 제거 모델 학습 |

## 폴더 구조

```text
computer-vision/
└── cifar100-skip-connection/
    ├── fixed_train.ipynb    # 버그를 고친 SimpleCNN
    ├── skip_train.ipynb     # 최종 모델과 skip 제거 모델
    ├── images/              # 학습 곡선
    └── results/             # 실험별 epoch 기록과 설정
```
