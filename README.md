# Computer Vision

영상처리 논문을 C++로 구현한 프로젝트와 이미지 분류 모델을 PyTorch로 개선한 프로젝트입니다. 두 프로젝트 모두 결과를 수치로 비교하고, 잘 되지 않은 부분과 그 원인까지 정리했습니다.

| 프로젝트 | 내용 | 핵심 개념 | 시기 |
|:---|:---|:---|:---|
| [Fast Motion Deblurring](./fast-motion-deblurring) | 흐린 영상 한 장에서 blur kernel을 추정하고 영상을 복원하는 논문 구현 | blind deconvolution, coarse-to-fine, CG, FFT | 2025년 12월~2026년 6월 |
| [CIFAR-100 Skip Connection](./cifar100-skip-connection) | 파라미터 수가 같은 두 CNN으로 skip connection의 효과 비교 | residual block, pre-activation, GAP | 2026년 11월 |

## 프로젝트 소개

### Fast Motion Deblurring

Cho와 Lee의 논문 Fast Motion Deblurring(2009)의 핵심 알고리즘을 C++와 OpenCV로 구현했습니다. 흐린 영상 한 장에서 흔들린 궤적인 blur kernel을 추정하고, 그 커널로 영상을 복원합니다.

| 흐린 영상 | 추정한 커널 | 복원 결과 |
|:---:|:---:|:---:|
| <img src="./fast-motion-deblurring/images/rocket-blurred.png" width="340" alt="대각선으로 흔들려 철탑과 로켓이 번진 발사대 사진"> | <img src="./fast-motion-deblurring/images/rocket-kernel.png" width="130" alt="왼쪽 위에서 오른쪽 아래로 이어지는 대각선 커널"> | <img src="./fast-motion-deblurring/images/rocket-restored.png" width="340" alt="철탑의 구조와 로켓의 윤곽이 다시 보이는 복원 결과. 하늘에 옅은 줄무늬가 있음"> |

선명한 사진을 일부러 흐리게 만든 뒤, 흐린 영상만 보고 복원한 결과입니다.

- **커널 추정:** 45° 방향의 커널로 흐리게 만든 사진 4장에서 커널의 방향을 44.0°~48.3°로 추정했습니다. 다른 방향으로 바꾼 실험에서도 24번 중 23번은 오차가 10° 이내였습니다.
- **복원:** 노이즈를 누르는 정규화 강도를 0.1에서 0.7로 높이자 45° 실험의 평균 PSNR(높을수록 정답에 가까움)이 21.62 dB에서 25.51 dB로 올랐습니다. 복원하기 전의 흐린 영상은 25.05 dB입니다.
- **한계:** 방향을 맞혀도 복원이 항상 좋아지지는 않습니다. 다른 방향의 실험에서 흐린 영상보다 PSNR이 높아진 것은 24번 중 11번입니다.

동작 원리, 결과 분석, 실행 방법은 [Fast Motion Deblurring README](./fast-motion-deblurring/README.md)에 있습니다.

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

Seed 하나로 15 epoch만 학습했고, validation set 없이 test accuracy를 보고 구조를 골랐습니다. 그래서 최종 정확도는 실제 성능보다 높게 나왔을 수 있습니다. 버그별 원인, 실험 과정, 한계는 [CIFAR-100 Skip Connection README](./cifar100-skip-connection/README.md)에 있습니다.

## 실행 방법

### Fast Motion Deblurring

CMake와 OpenCV를 설치한 뒤 빌드합니다. 설치 명령과 조작 방법은 [프로젝트 README](./fast-motion-deblurring/README.md#실행-방법)에 있습니다.

```bash
git clone https://github.com/yukinokawa/computer-vision.git
cd computer-vision/fast-motion-deblurring
cmake -B build
cmake --build build
./build/deblur samples/rocket.png
```

### CIFAR-100 Skip Connection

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
├── fast-motion-deblurring/
│   ├── CMakeLists.txt
│   ├── src/                 # 알고리즘과 GUI
│   ├── samples/             # 실험에 쓴 선명한 사진
│   └── images/              # 실험 결과와 프로그램 화면
└── cifar100-skip-connection/
    ├── fixed_train.ipynb    # 버그를 고친 SimpleCNN
    ├── skip_train.ipynb     # 최종 모델과 skip 제거 모델
    ├── images/              # 학습 곡선
    └── results/             # 실험별 epoch 기록과 설정
```
