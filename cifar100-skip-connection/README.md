# CIFAR-100 Skip Connection

> 파라미터 수가 같은 두 CNN에서 skip connection만 빼면 정확도가 얼마나 달라질까?

버그 8개가 있던 학습 코드를 고치고, 다섯 차례 실험으로 이미지 분류 모델을 개선했습니다. 그다음 최종 모델에서 skip connection만 제거해 다시 학습했고, test accuracy가 61.37%에서 53.22%로 **8.15%p** 떨어지는 것을 확인했습니다.

![세 모델의 train/test loss와 accuracy. 15 epoch 동안 skip이 있는 모델의 loss가 가장 낮고 accuracy가 가장 높음](./images/learning_curves.png)

| 모델 | 파라미터 수 | Train accuracy | Test accuracy |
|:---|---:|---:|---:|
| SimpleCNN (버그 수정 후) | 837,700 | 38.55% | 46.28% |
| 최종 모델에서 skip 제거 | 882,308 | 56.32% | 53.22% |
| **최종 모델** | **882,308** | **67.84%** | **61.37%** |

## 프로젝트 정보

| 항목 | 내용 |
|:---|:---|
| 기간, 인원 | 2026년 11월, 1명 |
| 데이터 | CIFAR-100 (32×32 컬러 이미지, 100개 클래스, 학습 50,000장, 테스트 10,000장) |
| 기술 | Python, PyTorch, Google Colab (Tesla T4) |
| 한 일 | 학습 코드 디버깅, 모델 개선 실험, skip connection 비교 실험, 결과 분석 |
| 제공받은 부분 | 버그가 있는 SimpleCNN 학습 코드 |
| AI 활용 | 직전 실험 결과를 근거로 바꿀 점을 정하고, 모델 코드 수정을 AI에 지시 |

## 핵심 문제와 해결

### 1. 오류 없이 결과만 틀리는 버그 찾기

- **문제:** 버그 8개 중 오류를 내며 멈추는 것은 텐서 크기가 맞지 않는 2개뿐입니다. 나머지는 학습이 끝까지 진행되어 결과만 봐서는 알아채기 어렵습니다.
- **해결:** 입력 값의 범위, 텐서 크기, 모델의 모드, 기울기 누적, 정확도 계산에서 잘못된 부분을 찾아 원인별로 고쳤습니다.
- **결과:** 8개를 모두 고친 SimpleCNN의 test accuracy는 46.28%이고, 이 값을 이후 실험의 기준으로 삼았습니다.
- **코드:** [`fixed_train.ipynb`](./fixed_train.ipynb)

| 구분 | 문제 코드 | 생기는 일 | 수정 |
|:---|:---|:---|:---|
| 전처리 | `T.Normalize(MEAN, MEAN)` | 표준편차 자리에 평균을 넣어 입력 값의 범위가 달라짐 | `T.Normalize(MEAN, STD)` |
| 전처리 | 테스트 데이터에 정규화 없음 | 학습할 때와 범위가 다른 입력으로 평가 | 같은 정규화 적용 |
| 모델 | 마지막 `conv_bn_relu(64, 128)` | 앞 층의 출력은 128채널이라 오류 발생 | `conv_bn_relu(128, 128)` |
| 모델 | `nn.Linear(128 * 8 * 8, 256)` | 풀링을 세 번 하면 4×4가 되어 오류 발생 | `nn.Linear(128 * 4 * 4, 256)` |
| 학습 | epoch 루프 밖의 `model.train()` | 2번째 epoch부터 BatchNorm과 Dropout이 평가 모드로 동작 | epoch마다 호출 |
| 학습 | 배치 루프 밖의 `optimizer.zero_grad()` | 이전 배치의 기울기가 계속 쌓임 | 배치마다 호출 |
| 기록 | `running_loss += loss * images.size(0)` | 기록용 합계가 autograd 그래프를 계속 붙잡음 | `loss.item()` 사용 |
| 평가 | `return correct / len(loader)` | 배치 수로 나눠 정확도가 1을 넘을 수 있음 | `correct / total` |

### 2. 모델을 키우지 않고 정확도 높이기

- **문제:** Conv2d 15개로 처음 만든 모델은 test accuracy가 39.74%로 SimpleCNN보다 낮았습니다. Train accuracy도 29.53%에 그쳐, 과적합이 아니라 학습이 부족한 상태로 봤습니다.
- **해결:** 먼저 Dropout이 학습을 제한하는지 확인하고, 이후에도 직전 결과를 근거로 다음 실험을 정했습니다.
- **결과:** 파라미터는 1,419,652개에서 882,308개로 **37.9% 줄고**, test accuracy는 39.74%에서 61.47%로 올랐습니다.
- **기록:** [`results/`](./results)

| 실험 | 확인한 것 | 변경 | 파라미터 수 | Test accuracy |
|:---|:---|:---|---:|---:|
| 처음 모델 | | 채널 32/64/128, MLP 분류기, Dropout 0.5 | 1,419,652 | 39.74% |
| 1 | Dropout이 학습을 제한하는지 | Dropout 0.5 → 0.2 | 1,419,652 | 52.22% |
| 2 | 채널을 늘린 효과 | 채널 48/96/192 | 2,766,228 | 38.80% |
| 3 | 실험 2에서 초기화의 영향 | Kaiming 초기화 | 2,766,228 | 1.00% |
| 4 | 분류기를 바꾼 효과 | 실험 1로 돌아가 MLP를 GAP + Linear로 교체 | 882,308 | 60.19% |
| 5 | BN과 ReLU 배치의 효과 | Pre-activation 구조 | 882,308 | **61.47%** |

실험 2와 3에서는 정확도가 오히려 떨어졌습니다. 실험 3의 loss는 100개 클래스를 모두 같은 확률로 예측할 때의 값인 ln(100) ≈ 4.6052에서 멈춰, 학습이 거의 되지 않았습니다. 그래서 채널을 더 늘리지 않고 실험 1로 돌아가 분류기를 바꿨습니다.

맨 위의 비교표에는 실험 5의 구조를 같은 설정으로 다시 학습한 61.37%를 사용했습니다.

### 3. Skip connection의 효과만 따로 확인하기

- **문제:** 최종 모델은 SimpleCNN보다 15.09%p 높지만 깊이, 분류기, Dropout도 달라서 어느 것의 효과인지 알 수 없습니다.
- **해결:** 최종 모델의 residual block 6개에서 입력을 더하는 연산만 뺀 모델을 만들었습니다. 같은 난수 상태에서 두 모델을 만들고, 학습 전에 모든 초깃값이 일치하는지 코드로 검사합니다.
- **결과:** 층 구성, 파라미터 수, 초깃값, 학습 조건이 같은데도 test accuracy가 8.15%p, train accuracy가 11.52%p 차이 났습니다. 학습 데이터에서도 차이가 크므로, skip connection이 **학습 자체를 도운 것**으로 해석했습니다.
- **코드:** [`skip_train.ipynb`](./skip_train.ipynb)

```python
identity = x
out = self.conv1(self.relu1(self.bn1(x)))
out = self.conv2(self.relu2(self.bn2(out)))
if self.use_skip:
    return out + identity   # 비교 모델에서는 이 덧셈만 빠짐
return out
```

## 최종 모델 구조

```mermaid
flowchart LR
    A["입력<br/>3×32×32"] --> B["Conv<br/>32채널"]
    B --> C["Residual block ×2<br/>32채널"]
    C --> D["MaxPool, Conv<br/>64채널"]
    D --> E["Residual block ×2<br/>64채널"]
    E --> F["MaxPool, Conv<br/>128채널"]
    F --> G["Residual block ×2<br/>128채널"]
    G --> H["MaxPool, GAP<br/>Linear"]
    H --> I["100개 클래스"]
```

Residual block 하나는 BN, ReLU, Conv를 두 번 거친 결과에 입력을 그대로 더합니다.

**Skip connection이 학습을 돕는 이유:** 블록은 출력 전체를 새로 만들 필요 없이 입력에 더할 변화량만 학습하면 됩니다. 역전파할 때도 기울기가 Conv를 거치지 않고 덧셈을 따라 앞쪽 층으로 전달되는 길이 생깁니다.

**Pre-activation을 쓴 이유:** 덧셈 뒤에 ReLU를 두면 더한 값의 음수 부분이 0이 됩니다. BN과 ReLU를 Conv 앞으로 옮기면 블록 안에서 입력이 바뀌지 않고 그대로 전달됩니다.

## 한계와 다음 단계

- **Seed 하나로만 학습했습니다.** 최종 모델을 같은 설정으로 다시 학습했을 때도 61.47%와 61.37%로 달랐습니다. 실험 4와 5의 차이(1.28%p)처럼 작은 차이는 여러 seed로 반복해야 확인할 수 있습니다.
- **Test accuracy를 보고 구조를 골랐습니다.** 최종 정확도가 처음 보는 데이터에서의 성능보다 높게 나왔을 수 있습니다. 다음에는 학습 데이터 일부를 validation set으로 떼어 구조를 고르고, test set은 마지막에 한 번만 사용하려고 합니다.
- **기울기를 측정하지 않았습니다.** Skip이 없는 모델의 성능이 낮은 원인을 기울기 소실이라고 확정할 수 없습니다. 층별 기울기 크기를 기록하면 확인할 수 있습니다.

## 실행 방법

Google Colab의 GPU 런타임에서 실행합니다. CIFAR-100은 자동으로 내려받습니다.

1. 노트북을 Colab에서 열고 런타임 유형을 GPU로 바꿉니다.
2. 첫 번째 코드 셀의 `WORK_DIR`을 결과를 저장할 Google Drive 경로로 바꿉니다.
3. 위에서부터 차례로 실행합니다. `skip_train.ipynb`에서 `TRAIN_WITH_SKIP = False`로 바꾸면 skip을 제거한 모델을 학습합니다.

<details>
<summary>학습 조건</summary>

모든 모델에 같은 조건을 적용했습니다.

| 항목 | 값 |
|:---|:---|
| Epoch, batch size | 15, 128 |
| Optimizer | SGD (momentum 0.9, weight decay 5e-4) |
| Learning rate | 0.05에서 시작해 6 epoch마다 0.1배 |
| Augmentation | RandomCrop(32, padding=4), RandomHorizontalFlip |
| Seed | 0 |

Train accuracy는 augmentation과 Dropout이 적용된 학습 도중에, test accuracy는 epoch가 끝난 뒤 평가 모드에서 측정했습니다. 그래서 SimpleCNN처럼 test가 더 높을 수 있습니다.

</details>

## 폴더 구조

```text
cifar100-skip-connection/
├── fixed_train.ipynb    # 버그를 고친 SimpleCNN
├── skip_train.ipynb     # 최종 모델과 skip 제거 모델
├── images/              # 학습 곡선
└── results/             # 실험별 epoch 기록(history.csv)과 설정(results.json)
```
