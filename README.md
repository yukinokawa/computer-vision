# Computer Vision

컴퓨터비전 프로젝트, CIFAR-100 이미지 분류에서 skip connection의 효과를 PyTorch로 비교

| 프로젝트 | 내용 | 핵심 개념 | 시기 |
|:---|:---|:---|:---|
| [CIFAR-100 Skip Connection](./cifar100-skip-connection) | 학습 코드의 버그를 고치고 CNN을 개선한 뒤, skip connection만 제거한 모델과 비교 | residual block, pre-activation, GAP, ablation | 2026년 11월 |

## 프로젝트 소개

### CIFAR-100 Skip Connection

학습 코드의 버그 8개를 고친 뒤, 다섯 차례 실험으로 Conv2d 15개짜리 CNN을 만들었습니다. 그다음 층 구성, 파라미터 수, 초깃값을 같게 두고 skip connection만 제거한 모델을 학습해 그 효과를 확인했습니다.

![세 모델의 train/test loss와 accuracy. 15 epoch 동안 skip이 있는 모델의 loss가 가장 낮고 accuracy가 가장 높음](./cifar100-skip-connection/images/learning_curves.png)

| 모델 | 파라미터 수 | Test accuracy |
|:---|---:|---:|
| SimpleCNN (버그 수정 후) | 837,700 | 46.28% |
| 최종 모델에서 skip 제거 | 882,308 | 53.22% |
| 최종 모델 | 882,308 | **61.37%** |

버그의 원인, 실험별 변경 사항, 결과의 한계는 [프로젝트 README](./cifar100-skip-connection/README.md)에 있습니다.
