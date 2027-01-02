# Fast Motion Deblurring

> 흔들린 사진 한 장만으로 카메라가 어느 방향으로 흔들렸는지 알아낼 수 있을까?

Cho와 Lee의 논문 [Fast Motion Deblurring](https://doi.org/10.1145/1618452.1618491)(2009)의 핵심 알고리즘을 C++와 OpenCV로 구현했습니다. 흐린 영상 한 장에서 흔들린 궤적인 blur kernel을 추정하고, 그 커널로 영상을 복원합니다.

| 흐린 영상 | 정답 커널 | 추정한 커널 | 복원 결과 |
|:---:|:---:|:---:|:---:|
| <img src="./images/rocket-blurred.png" width="290" alt="대각선으로 흔들려 철탑과 로켓이 번진 발사대 사진"> | <img src="./images/kernel-truth.png" width="110" alt="왼쪽 위에서 오른쪽 아래로 이어지는 대각선"> | <img src="./images/rocket-kernel.png" width="110" alt="정답과 같은 방향의 대각선. 주변에 약한 값이 조금 남아 있음"> | <img src="./images/rocket-restored.png" width="290" alt="철탑의 구조와 로켓의 윤곽이 다시 보이는 복원 결과. 하늘에 옅은 줄무늬가 있음"> |

선명한 사진을 정답 커널로 흐리게 만든 뒤, 흐린 영상만 보고 커널을 추정해 복원한 결과입니다.

## 핵심 결과

실제로 흔들린 사진은 정답 커널을 알 수 없습니다. 그래서 선명한 사진 4장에 15×15 대각선 커널을 적용하고, 추정한 커널과 복원 결과를 정답과 비교했습니다.

- **흔들린 방향을 찾았습니다.** 정답이 45°일 때 추정한 커널의 방향은 네 장에서 44.0°~48.3°였습니다.
- **복원 품질은 정규화 강도 α에 크게 좌우됩니다.** 기본값 0.1에서는 네 장 모두 흐린 영상보다 PSNR이 낮았습니다. 0.7로 높이면 세 장이 흐린 영상보다 0.3~0.8 dB 높아지고, Cat은 비슷했습니다.
- **줄무늬(ringing)는 남습니다.** 정답 커널로 복원해도 생기므로, 커널 추정만 정확해져서는 없어지지 않습니다.

| PSNR (dB) | 흐린 영상 | 추정한 커널, α=0.1 | 추정한 커널, α=0.7 | 정답 커널, α=0.7 |
|:---|---:|---:|---:|---:|
| Coffee | 23.77 | 20.40 | **24.58** | 26.32 |
| Rocket | 26.66 | 23.88 | **27.27** | 28.95 |
| Cat | 26.81 | 21.42 | **26.94** | 28.85 |
| Cameraman | 22.95 | 20.79 | **23.27** | 26.41 |

## 프로젝트 정보

| 항목 | 내용 |
|:---|:---|
| 기간, 인원 | 2026년 4월~6월, 1명 (미디어융합연구) |
| 테크 | C++, OpenCV, Xcode |
| 역할 | 논문 알고리즘 구현, 파라미터 조절 GUI 제작, 합성 실험과 결과 분석 |
| AI 활용 | 알고리즘과 GUI 코드 작성, 이 문서의 수치 측정에 AI의 도움을 받음 |

## 동작 원리

카메라가 흔들린 영상 $B$는 선명한 영상 $L$에 커널 $K$를 convolution하고 노이즈 $N$을 더한 것으로 봅니다.

$$
B = K \ast L + N
$$

아는 값은 $B$ 하나인데 $K$와 $L$을 모두 구해야 하므로 답이 여러 개 나올 수 있습니다. 이 알고리즘은 믿을 만한 edge만 골라 $K$를 추정하고, 그 $K$로 $L$을 갱신하는 과정을 반복합니다.

```mermaid
flowchart LR
    A["흐린 영상"] --> B["Grayscale 변환<br/>image pyramid 생성"]
    B --> C["Prediction<br/>강한 edge 선택"]
    subgraph loop["작은 해상도부터, 해상도마다 최대 7회"]
        C --> D["Kernel estimation<br/>CG + FFT"]
        D --> E["Deconvolution<br/>영상 갱신"]
        E --> C
    end
    E --> F["채널별 복원"]
```

### 1. Prediction

`predict_gradient`가 커널 추정에 쓸 edge만 남깁니다.

1. Bilateral filter로 노이즈와 작은 texture를 줄입니다.
2. Shock filter $I - \mathrm{sign}(\Delta I) \lVert \nabla I \rVert dt$로 번진 edge를 날카롭게 만듭니다.
3. Gradient를 방향에 따라 4개 구간으로 나누고, 구간마다 큰 값부터 $2m$개를 남기는 threshold를 적용합니다. $m$은 커널 한 변의 길이입니다.

한 방향의 edge만 남으면 그 방향과 나란한 흔들림을 알 수 없어서, 방향마다 일정한 수를 남깁니다. 반복할 때마다 threshold에 0.9를 곱해 더 많은 edge를 사용합니다.

### 2. Kernel estimation

`estimate_kernel`이 아래 식을 가장 작게 만드는 $K$를 구합니다.

$$
f(K) = \sum_i \omega_i \lVert K \ast P_i - B_i \rVert^2 + \beta \lVert K \rVert^2
$$

| 항 | 의미 |
|:---|:---|
| $P_i$ | Prediction에서 고른 gradient와 그 미분 (1차 2개, 2차 3개) |
| $B_i$ | 흐린 영상에서 구한 같은 종류의 미분 |
| $\omega_i$ | 미분 차수에 따른 가중치 (1차 25, 2차 12.5) |
| $\beta \lVert K \rVert^2$ | 커널 값이 지나치게 커지는 것을 막는 항 (기본값 5) |

밝기 대신 미분을 쓰면 평평한 영역의 값이 0에 가까워져 edge에 정보가 집중됩니다. 해는 conjugate gradient(CG)로 구합니다. 큰 행렬을 만들지 않고, 반복마다 FFT 두 번으로 행렬과 벡터의 곱을 계산합니다.

`postProcessK`는 추정한 커널에서 음수와 작은 값을 지우고, 최댓값과 이어진 부분만 남긴 뒤 합을 1로 맞춥니다.

### 3. Deconvolution

`deconv`가 아래 식을 가장 작게 만드는 $L$을 주파수 영역의 나눗셈으로 한 번에 구합니다.

$$
f(L) = \sum_j \omega_j \lVert K \ast \partial_j L - \partial_j B \rVert^2 + \alpha \lVert \nabla L \rVert^2
$$

커널의 주파수 응답이 0에 가까운 곳에서는 작은 오차도 나눗셈을 거치며 크게 증폭됩니다. $\alpha$는 이 증폭을 누르는 정규화 강도입니다.

### 4. Coarse-to-fine

영상을 절반으로 줄이면 흔들린 길이도 절반이 됩니다. `deblurring`은 가장 작은 영상에서 짧은 커널부터 추정하고, 그 결과를 키워 다음 해상도의 시작값으로 사용합니다. 마지막에는 추정한 커널 하나로 B, G, R 채널을 각각 복원합니다.

## 논문과 다른 점

| 항목 | 논문 | 이 구현 |
|:---|:---|:---|
| 최종 복원 | Shan et al.(2008)의 방법 | 중간 단계와 같은 FFT 기반 복원 |
| 커널의 작은 값 제거 | 최댓값의 1/20보다 작은 값 | 최댓값의 1/50보다 작은 값 |
| 커널 후처리 | 합을 1로 정규화 | 최댓값과 이어진 부분만 남기고 중심을 맞춘 뒤 정규화 |

## 결과 분석

### α가 너무 작으면 줄무늬가 커집니다

| 흐린 영상 | α=0.1 | α=0.7 |
|:---:|:---:|:---:|
| ![대각선으로 흔들린 커피잔](./images/coffee-blurred.png) | ![윤곽은 선명하지만 전체에 줄무늬가 진한 커피잔](./images/coffee-alpha010.png) | ![윤곽이 선명하고 줄무늬가 줄어든 커피잔](./images/coffee-alpha070.png) |

α=0.1은 edge를 가장 날카롭게 만들지만 줄무늬도 함께 키웁니다. 눈으로는 선명해 보여도 PSNR은 20.40 dB로 흐린 영상(23.77 dB)보다 낮습니다. SSIM까지 보면 α=0.7에서도 네 장 중 Coffee와 Cat만 흐린 영상보다 높았습니다.

### 줄무늬의 주된 원인은 영상의 경계입니다

α=0.1에서는 정답 커널로 복원해도 20.22~23.39 dB로, 네 장 모두 흐린 영상보다 낮았습니다. 커널 추정이 아니라 복원 단계에도 문제가 있다는 뜻입니다.

FFT는 영상의 오른쪽 끝과 왼쪽 끝이 이어진다고 가정합니다. 지금은 오른쪽과 아래쪽만 반사 padding으로 채우므로 반대쪽 경계와 밝기가 맞지 않고, 이 차이가 줄무늬로 퍼집니다. 경계가 이어지도록 만든 흐린 영상을 같은 식으로 복원하자 PSNR이 32.94~35.48 dB까지 올랐습니다.

<details>
<summary>측정 방법</summary>

- `samples/`의 사진마다 `T`를 눌렀을 때와 같은 과정으로 측정했습니다. 커널 크기는 15×15, α를 뺀 나머지 파라미터는 기본값입니다.
- 커널의 위치가 밀리면 복원 영상도 같은 만큼 밀립니다. 그래서 상하좌우 7픽셀 안에서 PSNR이 가장 높은 위치에 맞춘 뒤 비교했습니다. 경계 20픽셀은 뺐습니다.
- 커널의 방향은 α=0.7에서 최댓값의 30%를 넘고 최댓값과 이어진 부분의 주축으로 계산했습니다.
- 경계 실험은 `deconv`의 식을 Python으로 옮겨 정답 커널과 α=0.1로 계산했습니다.
- Ubuntu 24.04의 OpenCV 4.6.0에서 측정했습니다. OpenCV 5.1.0에서는 PSNR이 최대 약 0.7 dB 달랐습니다.

</details>

## 실행 방법

CMake와 OpenCV가 필요합니다.

```bash
# macOS
brew install cmake opencv

# Ubuntu
sudo apt install build-essential cmake libopencv-dev
```

```bash
git clone https://github.com/yukinokawa/computer-vision.git
cd computer-vision/fast-motion-deblurring
cmake -B build
cmake --build build
./build/deblur samples/rocket.png
```

macOS에서는 경로 없이 실행하면 파일 선택 창이 열립니다. Ubuntu 24.04에서 OpenCV 4.6.0과 5.1.0으로 빌드하고 실행했습니다. 개발은 macOS와 Xcode, OpenCV 4.13.0에서 했습니다.

![커피잔 사진, 추정한 대각선 커널, 복원 결과와 파라미터 슬라이더 6개가 있는 프로그램 화면](./images/gui.png)

| 입력 | 동작 |
|:---|:---|
| `R` | 불러온 영상을 그대로 복원 |
| `T` | 불러온 선명한 영상을 15×15 대각선 커널로 흐리게 만든 뒤 복원, `~/Desktop/synthetic_output`에 저장 |
| `S` | 마지막 결과를 `~/Desktop/deblur_output`에 저장 |
| `Q`, `Esc` | 종료 |

| 슬라이더 | 역할 | 기본값 |
|:---|:---|---:|
| `max_K` | 커널의 최대 크기. 흔들린 길이보다 커야 함 | 27 |
| `max_iter` | 해상도마다 반복하는 횟수 | 7 |
| `sigma_r0` | Bilateral filter가 섞는 밝기 차이의 범위 | 0.5 |
| `dt0` | Shock filter의 세기 | 1.0 |
| `alpha` | 영상 복원의 정규화 강도 | 0.1 |
| `beta` | 커널 추정의 정규화 강도 | 5.0 |

슬라이더의 눈금은 실제 값과 다르므로 화면 아래쪽에 표시되는 값을 보고 맞춥니다. 위의 결과는 `samples/`의 사진을 열고 `alpha`를 0.7로 바꾼 뒤 `T`를 누르면 얻을 수 있습니다. `T`는 `max_K`와 상관없이 커널 크기를 15로 고정합니다.

## 한계

- **영상 전체가 똑같이 흔들렸다고 가정합니다.** 카메라가 회전했거나 피사체만 움직인 사진은 커널 하나로 설명할 수 없습니다.
- **영상의 경계와 강한 edge 주변에 줄무늬가 생깁니다.** 경계가 이어지도록 padding을 바꾸고, 논문처럼 최종 복원에 ringing을 줄이는 방법을 써야 합니다.
- **파라미터를 직접 맞춰야 합니다.** 흔들린 길이와 노이즈에 따라 알맞은 값이 다릅니다.
- **커널 한 종류로만 측정했습니다.** 길이와 방향이 다르거나 곡선인 커널에서는 확인하지 않았습니다.

## 폴더 구조

```text
fast-motion-deblurring/
├── CMakeLists.txt
├── src/
│   └── main.cpp    # 알고리즘과 GUI
├── samples/        # 실험에 쓴 선명한 사진 4장
└── images/         # 실험 결과와 프로그램 화면
```

## 참고 자료 및 출처

- S. Cho and S. Lee, "Fast Motion Deblurring", ACM Transactions on Graphics 28(5), 2009
- Q. Shan, J. Jia, and A. Agarwala, "High-quality Motion Deblurring from a Single Image", ACM Transactions on Graphics 27(3), 2008
- `samples/`의 사진은 [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html)에 포함된 공개 사진입니다. Coffee(Rachel Michetti), Cat(Stefan van der Walt), Cameraman(Lav Varshney)은 CC0이고, Rocket(SpaceX)은 public domain입니다.
