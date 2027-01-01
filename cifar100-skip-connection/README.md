# CIFAR-100 Skip Connection

CIFAR-100 이미지를 100개 클래스로 분류하는 CNN을 개선하고, skip connection이 학습에 주는 효과를 확인한 프로젝트입니다.

1. 제공된 SimpleCNN 학습 코드에서 버그 8개를 찾아 고쳤습니다.
2. 다섯 차례 실험으로 Conv2d 15개와 skip connection 6회로 이루어진 모델을 만들었습니다.
3. 최종 모델에서 skip connection만 제거하고 다시 학습해 비교했습니다.

## 핵심 결과

![세 모델의 train/test loss와 accuracy. 15 epoch 동안 skip이 있는 모델의 loss가 가장 낮고 accuracy가 가장 높음](./images/learning_curves.png)

| 모델 | 층 수 (Conv2d + Linear) | 파라미터 수 | Train accuracy | Test accuracy |
|:---|---:|---:|---:|---:|
| SimpleCNN (버그 수정 후) | 8 | 837,700 | 38.55% | 46.28% |
| 최종 모델에서 skip 제거 | 16 | 882,308 | 56.32% | 53.22% |
| 최종 모델 | 16 | 882,308 | **67.84%** | **61.37%** |

- 파라미터 수가 같아도 skip connection이 있으면 test accuracy가 **8.15%p** 높았습니다.
- Train accuracy도 11.52%p 높았습니다. 과적합이 줄어서라기보다 **학습 자체가 더 잘된 결과**로 해석했습니다.
- 최종 모델은 SimpleCNN보다 15.09%p 높지만 깊이, 분류기, Dropout도 달라서 모두 skip connection의 효과는 아닙니다.

Train accuracy는 augmentation을 적용한 이미지로 학습하는 도중에, test accuracy는 epoch가 끝난 뒤 평가 모드에서 측정했습니다. 그래서 SimpleCNN처럼 test가 더 높을 수 있습니다.

## 1. 학습 코드 디버깅

| # | 문제 코드 | 원인 | 수정 |
|:---:|:---|:---|:---|
| 1 | `T.Normalize(MEAN, MEAN)` | 표준편차 자리에 평균을 전달 | `T.Normalize(MEAN, STD)` |
| 2 | `test_transform`에 `ToTensor()`만 있음 | 학습 입력과 테스트 입력의 수치 범위가 다름 | 테스트에도 같은 정규화 적용 |
| 3 | 마지막 `conv_bn_relu(64, 128)` | 앞 층이 128채널을 출력해 입력 채널이 맞지 않음 | `conv_bn_relu(128, 128)` |
| 4 | `nn.Linear(128 * 8 * 8, 256)` | 32×32 입력에 풀링을 세 번 하면 4×4가 됨 | `nn.Linear(128 * 4 * 4, 256)` |
| 5 | epoch 루프 밖의 `model.train()` | 평가 후 2번째 epoch부터 BatchNorm과 Dropout이 평가 모드로 동작 | 매 epoch 학습을 시작할 때 `model.train()` 호출 |
| 6 | 배치 루프 밖의 `optimizer.zero_grad()` | 이전 배치의 기울기가 계속 누적됨 | 배치마다 기울기 초기화 |
| 7 | `running_loss += loss * images.size(0)` | 기록용 합계가 autograd 그래프를 계속 참조 | `loss.item()`으로 숫자만 누적 |
| 8 | `return correct / len(loader)` | 정답 수를 샘플 수가 아닌 배치 수로 나눔 | `correct / total` |

3번과 4번은 실행하면 오류가 나서 드러나지만, 1, 2, 5, 6, 8번은 오류 없이 학습이 진행되고 결과만 잘못됩니다.

## 2. 모델 개선

회차마다 직전 결과를 근거로 바꿀 점을 정하고, AI에 지시해 코드를 수정한 뒤 학습했습니다. 성능이 떨어진 실험도 기록에 남겼습니다.

| 회차 | 확인하려던 것 | 변경 사항 | 파라미터 수 | Test accuracy |
|:---:|:---|:---|---:|---:|
| 초기 | | 채널 32/64/128, Conv2d 15개, skip 6회, MLP 분류기, Dropout 0.5 | 1,419,652 | 39.74% |
| 1 | Dropout이 학습을 제한하는가 | Dropout 0.5 → 0.2 | 1,419,652 | 52.22% |
| 2 | 채널을 늘리면 좋아지는가 | 채널 48/96/192 | 2,766,228 | 38.80% |
| 3 | 2회차의 하락이 초기화 때문인가 | Conv2d에 Kaiming 초기화 적용 | 2,766,228 | 1.00% |
| 4 | 분류기가 너무 큰가 | 1회차로 되돌린 뒤 MLP 분류기를 GAP + Linear로 교체 | 882,308 | 60.19% |
| 5 | BN과 ReLU의 위치가 영향을 주는가 | Pre-activation 구조로 변경 | 882,308 | **61.47%** |

- **2회차:** 파라미터가 약 1.95배로 늘었지만 정확도는 떨어졌습니다. 모델을 키우는 것만으로는 좋아지지 않았습니다.
- **3회차:** loss가 4.6052에서 멈췄습니다. 100개 클래스를 모두 같은 확률로 예측할 때의 cross entropy인 ln(100) ≈ 4.6052와 같아, 사실상 학습이 되지 않은 상태입니다. 원인은 확정하지 못했습니다.
- **4회차:** 1회차보다 파라미터가 37.9% 줄었는데 정확도는 7.97%p 올랐습니다. GAP를 넣으면서 은닉 Linear와 Dropout도 함께 없앴으므로 GAP만의 효과라고 볼 수는 없습니다.
- **5회차:** 이 구조를 최종 모델로 정했습니다. 같은 설정으로 다시 학습한 결과는 61.37%이고, 위의 비교에는 이 값을 사용했습니다.

### 최종 구조

| 구간 | 연산 | 출력 크기 | Conv2d | Skip |
|:---|:---|:---|---:|---:|
| Stem | Conv 3→32, BN, ReLU | 32×32×32 | 1 | |
| Stage 1 | Residual block 2개, MaxPool | 32×16×16 | 4 | 2 |
| Stage 2 | Conv 32→64, BN, ReLU, residual block 2개, MaxPool | 64×8×8 | 5 | 2 |
| Stage 3 | Conv 64→128, BN, ReLU, residual block 2개, MaxPool | 128×4×4 | 5 | 2 |
| 분류기 | GAP, Flatten, Linear 128→100 | 100 | | |

출력 크기는 채널×높이×너비입니다.

## 3. Skip connection만 제거한 비교

```python
identity = x
out = self.conv1(self.relu1(self.bn1(x)))
out = self.conv2(self.relu2(self.bn2(out)))
if self.use_skip:
    return out + identity
return out
```

`use_skip=False`이면 마지막 덧셈만 빠집니다. 블록 안에서 채널 수와 크기가 바뀌지 않아 입력을 그대로 더할 수 있고, skip 경로에는 학습할 파라미터가 없습니다. 그래서 두 모델의 파라미터 수가 같습니다.

초깃값의 차이가 결과에 섞이지 않도록 같은 난수 상태에서 두 모델을 만들고, 모든 파라미터와 BN 버퍼가 일치하는지 학습 전에 검사합니다.

### 왜 차이가 나는가

Skip connection이 있으면 residual block은 출력 전체가 아니라 입력에 더할 변화량만 학습합니다. 역전파에서도 기울기가 Conv를 거치지 않고 덧셈을 따라 앞쪽으로 전달되는 경로가 생깁니다. Pre-activation 구조는 덧셈 뒤에 ReLU를 두지 않아 블록 안에서 이 경로를 그대로 유지합니다.

Train loss가 1.5403에서 1.0963으로 낮아진 결과는 이 설명과 맞습니다. 다만 기울기 크기를 측정하지 않았으므로, skip이 없는 모델의 성능이 낮은 원인을 기울기 소실이라고 확정할 수는 없습니다.

## 학습 조건

모든 실험에 같은 조건을 적용했습니다.

| 항목 | 값 |
|:---|:---|
| Epoch, batch size | 15, 128 |
| Optimizer | SGD (momentum 0.9, weight decay 5e-4) |
| Learning rate | 0.05에서 시작해 6 epoch마다 0.1배 |
| Augmentation | RandomCrop(32, padding=4), RandomHorizontalFlip |
| Seed | 0 |
| 환경 | Google Colab, Tesla T4, PyTorch 2.14.1 (SkipCNN 실험 기준) |

## 한계

- **Seed 하나로만 학습했습니다.** 같은 seed로 다시 학습해도 61.47%와 61.37%로 달랐습니다. 4회차와 5회차의 차이(1.28%p)처럼 작은 차이는 여러 seed로 반복해야 확인할 수 있습니다.
- **Test accuracy를 보고 구조를 골랐습니다.** Validation set을 따로 나누지 않았으므로 최종 정확도는 처음 보는 데이터에서의 성능보다 높게 나왔을 수 있습니다.
- **15 epoch만 학습했습니다.** 더 오래 학습하면 모델 사이의 차이가 달라질 수 있습니다.

## 실행 방법

Google Colab의 GPU 런타임을 기준으로 작성했습니다. CIFAR-100은 실행할 때 자동으로 내려받습니다.

1. 노트북을 Colab에서 열고 런타임 유형을 GPU로 바꿉니다.
2. 첫 번째 코드 셀의 `WORK_DIR`을 결과를 저장할 Google Drive 경로로 바꿉니다.
3. 위에서부터 차례로 실행합니다.

| 노트북 | 실행 결과 |
|:---|:---|
| [`fixed_train.ipynb`](./fixed_train.ipynb) | 버그를 고친 SimpleCNN 학습 |
| [`skip_train.ipynb`](./skip_train.ipynb) | 최종 모델 학습, `TRAIN_WITH_SKIP = False`로 바꾸면 skip을 제거한 모델 학습 |

`skip_train.ipynb`의 비교 그래프에서 새로 학습한 모델을 제외한 나머지는 코드에 적어 둔 이전 기록입니다.

## 폴더 구조

```text
cifar100-skip-connection/
├── fixed_train.ipynb           # 버그 8개를 고친 SimpleCNN
├── skip_train.ipynb            # 최종 모델과 skip 제거 모델
├── images/                     # 학습 곡선
└── results/                    # 실험별 epoch 기록(history.csv)과 설정(results.json)
    ├── simple_cnn/
    ├── exp0_initial_skip_cnn/
    ├── exp1_dropout_0.2/
    ├── exp2_wider_channels/
    ├── exp3_kaiming_init/
    ├── exp4_gap_classifier/
    ├── exp5_pre_activation/
    ├── final_with_skip/        # 최종 모델을 다시 학습한 결과
    └── final_without_skip/
```

모델 가중치와 데이터셋은 저장소에 포함하지 않았습니다.
