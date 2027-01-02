#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <cstdlib>

using namespace cv;
using namespace std;
namespace fs = std::filesystem;


// 구조체 정의
struct Result {
    Mat latent; // 잠재 이미지
    Mat kernel; // 추정된 블러 커널
};


// 파라미터 구조체
struct DeblurParams {
    int max_K = 27;                 // 최대 커널 크기
    int min_K = 3;                  // 최소 커널 크기

    int max_iter = 7;               // 스케일당 반복 횟수

    int keep_r = 2;                 // gradient thresholding
    int bilateral_d = 5;            // bilateral filter kernel size
    float sigma_r0 = 0.5f;          // 초기 range sigma
    float sigma_space = 2.0f;       // bilateral spatial sigma
    float dt0 = 1.0f;               // shock filter time step
    float decay = 0.9f;             // annealing 계수

    int cg_max = 30;                // conjugate gradient 최대 반복 수
    float beta_tikhonov = 5.0f;     // kernel estimation regularization
    float cg_tol = 1e-3f;           // CG 종료 조건

    float alpha = 0.1f;             // latent deconvolution regularization
    float kernel_tol = 1e-4f;       // 커널 수렴 기준

    float w0 = 50.0f;
    float w1 = 25.0f;
    float w2 = 12.5f;


    void sanitize() {
        min_K = std::max(3, min_K);
        max_K = std::max(max_K, min_K);

        if (min_K % 2 == 0)
            min_K++;
        if (max_K % 2 == 0)
            max_K++;

        bilateral_d = std::max(1, bilateral_d);
        if (bilateral_d % 2 == 0)
            bilateral_d++;

        keep_r = std::max(1, keep_r);
        max_iter = std::max(1, max_iter);
        cg_max = std::max(1, cg_max);

        sigma_r0 = std::max(sigma_r0, 1e-3f);
        sigma_space = std::max(sigma_space, 1e-3f);
        dt0 = std::max(dt0, 1e-3f);
        decay = std::clamp(decay, 0.1f, 0.99f);

        alpha = std::max(alpha, 1e-6f);
        beta_tikhonov = std::max(beta_tikhonov, 0.0f);
        cg_tol = std::max(cg_tol, 1e-8f);
        kernel_tol = std::max(kernel_tol, 1e-8f);

        w0 = std::max(w0, 0.0f);
        w1 = std::max(w1, 0.0f);
        w2 = std::max(w2, 0.0f);
    }

    static DeblurParams makeDefault() {
        DeblurParams params;
        params.sanitize();
        return params;
    }
};


// FFT 빠른 속도 작동 - 2,3,5,7의 거듭제곱
static bool isSmooth(int x) {
    if (x <= 0) return false;
    for (int p : {2, 3, 5, 7})
        while (x % p == 0)
            x /= p;
    return x == 1;
}


// FFT 크기를 스무스하게 맞추기
static int smoothing(int x) {
    if (x <= 1) return 1;
    while (!isSmooth(x))
        ++x;
    return x;
}


// PSF 커널 -> DFT -> OTF
// Power Spectrum: |OTF|^2
static Mat absOTF2(const Mat& otfComplex) {
    CV_Assert(otfComplex.type() == CV_32FC2);
    
    Mat tmp;
    vector<Mat> plane;
    mulSpectrums(otfComplex, otfComplex, tmp, 0, true); // 켤레복소수 곱 = 크기 제곱
    split(tmp, plane);
    
    return plane[0]; // 실수부만 반환
}


// Circular Shift (PSF 중심 이동)
// FFT 커널 중심 : 이미지 가운데 -> (0,0)
static void circleShift(const Mat& src, Mat& dst, int dx, int dy) {
    CV_Assert(src.dims == 2);

    int w = src.cols, h = src.rows;
    dx = ((dx % w) + w) % w; // 0 ~ w-1 범위로 정규화
    dy = ((dy % h) + h) % h; // 0 ~ h-1 범위로 정규화
    if (dx == 0 && dy == 0) {
        src.copyTo(dst);
        return;
    }

    Mat tmp;
    if (dx != 0) { // 가로로 밀기
        Mat right = src.colRange(w - dx, w);
        Mat left = src.colRange(0, w - dx);
        hconcat(right, left, tmp);   // horizontal concatenate
    } else {
        tmp = src;
    }

    if (dy != 0) { // 세로로 밀기
        Mat bottom = tmp.rowRange(h - dy, h);
        Mat top = tmp.rowRange(0, h - dy);
        vconcat(bottom, top, dst);   // vertical concatenate
    } else {
        tmp.copyTo(dst);
    }
}


// PSF -> Fourier -> OTF
// 공간 영역 커널 -> FFT -> 주파수 영역 커널 변환
static void PSFtoOTF(const Mat& psf, Mat& otf, Size dftSize) {
    Mat pad = Mat::zeros(dftSize, psf.type());

    // psf를 패딩 이미지 좌상단 (0,0)에 복사
    psf.copyTo(pad(Rect(0, 0, psf.cols, psf.rows)));

    // 커널의 중심
    int cx = psf.cols / 2;
    int cy = psf.rows / 2;
    
    // 커널 중심이 (0,0)에 오도록 Circular Shift
    Mat shift;
    circleShift(pad, shift, -cx, -cy);

    // 3. DFT
    dft(shift, otf, DFT_COMPLEX_OUTPUT); //OTF는 복소수 결과 CV_32FC2
}


// B 또는 L을 DFT 사이즈로 reflect padding (latent 복원용)
static Mat ref_Pad(const Mat& src, Size dftSize) {
    CV_Assert(src.type() == CV_32F);
    CV_Assert(dftSize.width >= src.cols && dftSize.height >= src.rows);

    int bottom_rows = dftSize.height - src.rows; // 아래 확장
    int border_cols = dftSize.width - src.cols; // 오른쪽 확장

    Mat pad;
    copyMakeBorder(src, pad, 0, bottom_rows, 0, border_cols, BORDER_REFLECT101);
    return pad;
}

// DFT size로 reflect 패딩하고 FFT
static Mat pad_DFT(const Mat& src, Size dftSize) {
    Mat tmp = ref_Pad(src, dftSize);
    
    Mat F;
    dft(tmp, F, DFT_COMPLEX_OUTPUT); // CV_32FC2
    return F; // FFT 결과
}


// 커널 추정 위해 zero padding
static Mat zero_padk(const Mat& src, Size dftSize) {
    int bot_row = dftSize.height - src.rows;
    int bor_col = dftSize.width - src.cols;
    Mat pad;
    copyMakeBorder(src, pad, 0, bot_row, 0, bor_col, BORDER_CONSTANT, Scalar(0));
    return pad; // 오른 아래 빈 공간 0 패딩
}

static Mat padK_DFT(const Mat& src, Size dftSize) {
    Mat tmp = zero_padk(src, dftSize); // DFT 크기의 실수 이미지 (제로 패딩)
    Mat F;
    dft(tmp, F, DFT_COMPLEX_OUTPUT);
    return F; // 복소수
}


// 클램핑 (값 0 ~ 3 범위 제한)
static inline int clamping(int val, int low, int high) {
    if (val < low)
        return low;
    else if (val > high)
        return high;
    else
        return val;
}


// x방향 미분 (차분)
static Mat deriv_x(const Mat& a) {
    Mat dx = Mat::zeros(a.size(), CV_32F);
    int w = a.cols, h = a.rows;
    
    a(Rect(1, 0, w - 1, h)).copyTo(dx(Rect(0, 0, w - 1, h)));
    dx(Rect(0, 0, w - 1, h)) -= a(Rect(0, 0, w - 1, h));
    return dx;
}

static Mat deriv_y(const Mat& a) {
    Mat dy = Mat::zeros(a.size(), CV_32F);
    int w = a.cols, h = a.rows;
    a(Rect(0, 1, w, h - 1)).copyTo(dy(Rect(0, 0, w, h - 1)));
    dy(Rect(0, 0, w, h - 1)) -= a(Rect(0, 0, w, h - 1));
    return dy;
}

static Mat Dxx(const Mat& a) { return deriv_x(deriv_x(a)); } // ∂xx
static Mat Dyy(const Mat& a) { return deriv_y(deriv_y(a)); } // ∂yy
static Mat Dxy(const Mat& a) { return deriv_y(deriv_x(a)); } // ∂xy


// 쇼크 필터
static Mat shockfiltering(const Mat& latent, float dt) {
    Mat gx = deriv_x(latent); // 1차 미분
    Mat gy = deriv_y(latent);
    Mat magn;
    magnitude(gx, gy, magn); // 그래디언트 크기

    Mat laplac = Dxx(latent) + Dyy(latent); // 라플라시안

    Mat sign_laplac; // 라플라시안의 부호
    divide(laplac, abs(laplac) + 1e-6f, sign_laplac);

    return latent - sign_laplac.mul(magn) * dt; // 에지 샤프닝
}


// gradient thresholding
// 커널의 크기 m, 방향 별로 엣지 남기기 파라미터 keep_r
static array<float, 4> tau_bin(const Mat& gx, const Mat& gy, int m, int keep_r) {
    Mat magn, angle;
    magnitude(gx, gy, magn); // 크기
    phase(gx, gy, angle, true); // 방향각

    array<vector<float>, 4> bins{}; // 4개의 bin 생성 및 초기화

    const int K = keep_r * m; // 각 bin에서 에지를 최소 K개 남기기
    for (int y = 0; y < magn.rows; ++y) {
        const float* ptr_mag = magn.ptr<float>(y);
        const float* ptr_ang = angle.ptr<float>(y);

        for (int x = 0; x < magn.cols; ++x) {
            float a = ptr_ang[x];
            if (a >= 180.0f)
                a -= 180.0f; // 반대 방향 합치기
            
            int bin = (int)floor((a + 22.5f) / 45.0f) % 4; // 4개 bin으로 quantization
            bin = clamping(bin, 0, 3);
            
            float v = ptr_mag[x];
            if (v > 0)
                bins[bin].push_back(v);
        }
    }
    
    array<float, 4> tau{}; // 임계값 구하기
    for (int b = 0; b < 4; ++b) {
        auto& v = bins[b];
        if ((int)v.size() < K) {
            tau[b] = .0f; // 샘플이 k개 이하면 tau == 0
            continue;
        }
        // k번째 자리에 내림차순 정렬 기준 k번째 값 오도록
        nth_element(v.begin(), v.begin() + (K - 1), v.end(), greater<float>());
        tau[b] = v[K - 1]; // 임계값 셋팅
    }
    return tau;
}


// Prediction Step, gradient map 만들기
static void predict_gradient(const Mat& latent, Mat& Px, Mat& Py, int m, const DeblurParams& params, float sigma_r, float dt, const array<float, 4>* tau_init, array<float, 4>* tau_out, int iter) {
    // 1) Bilateral Filtering
    Mat smooth;
    bilateralFilter(latent, smooth, params.bilateral_d, sigma_r, params.sigma_space, BORDER_REFLECT101);

    // 2) Shock Filter
    Mat L0 = shockfiltering(smooth, dt);

    // Gradient 계산
    Mat gx = deriv_x(L0);
    Mat gy = deriv_y(L0);

    // 3) gradient threshold
    array<float, 4> tau0; // 기본 임계값
    if (!tau_init) { //초기 임계값 없으면
        tau0 = tau_bin(gx, gy, m, params.keep_r); // tau 계산
        if (tau_out)
            *tau_out = tau0; // 출력값
    } else {
        tau0 = *tau_init;
    }

    float decay = pow(params.decay, (float)iter); // 어닐링, 점점 임계값이 낮아져서 더 많은 에지 허용
    array<float, 4> current_tau{};
    for (int b = 0; b < 4; ++b)
        current_tau[b] = tau0[b] * decay;

    Mat magn, angle;
    magnitude(gx, gy, magn);
    phase(gx, gy, angle, true);
    Px = Mat::zeros(latent.size(), CV_32F);
    Py = Mat::zeros(latent.size(), CV_32F);

    for (int y = 0; y < latent.rows; ++y) {
        const float* ptr_gx = gx.ptr<float>(y);
        const float* ptr_gy = gy.ptr<float>(y);
        const float* ptr_mag = magn.ptr<float>(y);
        const float* ptr_ang = angle.ptr<float>(y);
        float* ptr_Px = Px.ptr<float>(y);
        float* ptr_Py = Py.ptr<float>(y);

        for (int x = 0; x < latent.cols; ++x) {
            float a = ptr_ang[x];
            if (a >= 180.0f) // 방향 합치기
                a -= 180.0f;
            int bin = (int)floor((a + 22.5f) / 45.0f) % 4; // 4개 bin 나누기
            bin = clamping(bin, 0, 3);

            //thresholding
            if (ptr_mag[x] > current_tau[bin]) {
                ptr_Px[x] = ptr_gx[x];
                ptr_Py[x] = ptr_gy[x];
            }
        }
    }
}


// latent 복원
static Mat deconv(const Mat& B, const Mat& K, const DeblurParams& params) {
    CV_Assert(B.type() == CV_32F && K.type() == CV_32F);

    // 가중치
    const float w0 = params.w0;   // q=0
    const float w1 = params.w1;   // q=1
    const float w2 = params.w2;   // q=2

    // linear convolution을 FFT로 하기 위한 최소 크기
    Size dftSize(
        smoothing(B.cols + K.cols - 1),
        smoothing(B.rows + K.rows - 1)
    );

    Mat F_B = pad_DFT(B, dftSize); // B를 패딩하고 DFT한 결과 (복소수)
    Mat F_K;
    PSFtoOTF(K, F_K, dftSize); // PSF를 패딩, shift 후 DFT한 결과 OTF

    // 미분 필터
    Mat D0 = (Mat_<float>(1, 1) << 1.0f); // 원본
    Mat Dx = (Mat_<float>(1, 2) << -1.0f, 1.0f); // 그래디언트
    Mat Dy = (Mat_<float>(2, 1) << -1.0f, 1.0f);
    Mat Dxx = (Mat_<float>(1, 3) << 1.0f, -2.0f, 1.0f); // 이계도함수
    Mat Dyy = (Mat_<float>(3, 1) << 1.0f, -2.0f, 1.0f);
    Mat Dxy = (Mat_<float>(2, 2) << 1.0f, -1.0f, -1.0f, 1.0f);

    // 미분필터와 가중치 구조체
    struct components { Mat D; float w; };
    vector<components> components = {
        {D0,  w0}, {Dx,  w1}, {Dy,  w1},
        {Dxx, w2}, {Dxy, w2}, {Dyy, w2}
    };

    // Precompute F_D* & sum parts
    Mat sum_w_absD2 = Mat::zeros(dftSize, CV_32F);
    Mat sum_w_conjD_mul_DB = Mat::zeros(dftSize, CV_32FC2);

    for (auto& t : components) {
        Mat F_D;
        PSFtoOTF(t.D, F_D, dftSize);
        sum_w_absD2 += absOTF2(F_D) * t.w; // 분모 denominator 누적

        // F_DB = F_B * F_D
        Mat F_DB;
        mulSpectrums(F_B, F_D, F_DB, 0, false);

        // conj(F_D) * (F_D*F_B)
        Mat conjD_mul_DB;
        mulSpectrums(F_DB, F_D, conjD_mul_DB, 0, true);

        sum_w_conjD_mul_DB += conjD_mul_DB * t.w;
    }

    Mat F_Dx, F_Dy; // alpha항 (그래디언트 정규화)
    PSFtoOTF(Dx, F_Dx, dftSize);
    PSFtoOTF(Dy, F_Dy, dftSize);
    
    // 분자 = conj(F_K) * sum_w_conjD_mul_DB
    Mat numerator;
    mulSpectrums(sum_w_conjD_mul_DB, F_K, numerator, 0, true);

    // 분모 = |F_K|^2 * sum_w|FD|^2 + alpha*(|FDx|^2+|FDy|^2)
    Mat denominator = absOTF2(F_K).mul(sum_w_absD2) + params.alpha * (absOTF2(F_Dx) + absOTF2(F_Dy)) + 1e-6f;

    vector<Mat> planes;
    split(numerator, planes); // 복소수 나눗셈
    planes[0] /= denominator; // 실수부
    planes[1] /= denominator; // 허수부
    Mat F_L;
    merge(planes, F_L);

    // inverse DFT로 복원
    Mat L_pad;
    idft(F_L, L_pad, DFT_REAL_OUTPUT | DFT_SCALE);

    // 원본 사이즈로 크롭
    Mat L = L_pad(Rect(0, 0, B.cols, B.rows)).clone();
    return L;
}


static float dotMat(const Mat& a, const Mat& b) {
    CV_Assert(a.size() == b.size() && a.type() == CV_32F && b.type() == CV_32F);
    return (float)sum(a.mul(b))[0];
}


// 커널 추정
static Mat estimate_kernel(const Mat& B, const Mat& Px, const Mat& Py, const Mat& k_init, int m, const DeblurParams& params) {
    
    // 5개의 map 구성
    Mat Bx = deriv_x(B); // 1차 미분
    Mat By = deriv_y(B);
    Mat Bxx = Dxx(B); // 2차 미분
    Mat Byy = Dyy(B);
    Mat Bxy = Dxy(B);

    Mat Pxx = deriv_x(Px); // ∂x Px
    Mat Pyy = deriv_y(Py);                 // ∂y Py
    Mat Pxy = 0.5f * (deriv_x(Py) + deriv_y(Px)); // (∂xPy + ∂yPx)/2
    
    const float w1 = params.w1; // 하이퍼 파라미터, 가중치
    const float w2 = params.w2;

    vector<Mat> P = { Px,  Py,  Pxx, Pyy, Pxy }; // gradient map
    vector<Mat> Q = { Bx,  By,  Bxx, Byy, Bxy };
    vector<float> w = { w1, w1, w2,  w2,  w2 };

    // FFT 크기 설정
    Size dftSize(
        smoothing(B.cols + m - 1),
        smoothing(B.rows + m - 1)
    );

    // Precompute F_Pi, F_Qi
    // 각 map을 패딩 후 DFT, CV_32FC2
    vector<Mat> F_P(5), F_Q(5);
    for (int i = 0; i < 5; ++i) {
        F_P[i] = padK_DFT(P[i], dftSize);
        F_Q[i] = padK_DFT(Q[i], dftSize);
    }

    // 분모 = Σ w_i * |FP_i|^2  (REAL power spectrum)
    Mat denom = Mat::zeros(dftSize, CV_32F);
    // 분자 = Σ w_i * (FQ_i * conj(FP_i)) (COMPLEX)
    Mat numer = Mat::zeros(dftSize, CV_32FC2);

    for (int i = 0; i < 5; ++i) {
        CV_Assert(F_P[i].type() == CV_32FC2);
        CV_Assert(F_Q[i].type() == CV_32FC2);

        // 실수 스펙트럼 += w_i * |FP_i|^2
        denom += absOTF2(F_P[i]) * w[i];

        // 우변은 complex cross-spectrum
        Mat cross;
        mulSpectrums(F_Q[i], F_P[i], cross, 0, true); // FQ * conj(FP)
        numer += cross * w[i];
    }


    int cx = m / 2, cy = m / 2;
    auto cropKernelBlock = [&](const Mat& fullReal) -> Mat {
        Mat shift;
        circleShift(fullReal, shift, +cx, +cy);   // PSFtoOTF의 -cx,-cy를 되돌림
        return shift(Rect(0, 0, m, m)).clone();
        };

    auto apply_M = [&](const Mat& K) -> Mat {
        CV_Assert(K.rows == m && K.cols == m && K.type() == CV_32F);

        Mat F_K;
        PSFtoOTF(K, F_K, dftSize); // complex: CV_32FC2
        CV_Assert(F_K.type() == CV_32FC2);
        CV_Assert(denom.type() == CV_32F);

        vector<Mat> fk;
        split(F_K, fk); // fk[0] = 실수부(CV_32F), fk[1] = 허수부(CV_32F)
        CV_Assert(fk.size() == 2);
        CV_Assert(fk[0].type() == CV_32F);
        CV_Assert(fk[1].type() == CV_32F);
        CV_Assert(fk[0].size() == denom.size());
        CV_Assert(fk[1].size() == denom.size());
        
        fk[0] = fk[0].mul(denom);
        fk[1] = fk[1].mul(denom);

        Mat prod;
        merge(fk, prod); // CV_32FC2

        Mat y_pad;
        idft(prod, y_pad, DFT_REAL_OUTPUT | DFT_SCALE); // 공간 도메인으로

        Mat y = cropKernelBlock(y_pad); // dftsize -> m x m 크롭
        y += params.beta_tikhonov * K;
        return y;
    };

    Mat b_pad;
    idft(numer, b_pad, DFT_REAL_OUTPUT | DFT_SCALE);
    Mat b = cropKernelBlock(b_pad);

    // CG solve: (ATA + beta I)x = b
    Mat x = k_init.clone(); // 초기커널을 k_init으로 초기화
    x.convertTo(x, CV_32F);

    Mat residual = b - apply_M(x); // residual 잔차
    Mat p = residual.clone(); // 탐색방향 p 초기화
    float rr = dotMat(residual, residual); // residual 제곱 NORM
    float b_norm = std::max(1e-8f, (float)norm(b, NORM_L2)); // 상대오차 기준 분모

    // CG 반복
    for (int it = 0; it < params.cg_max; ++it) {
        Mat Ap = apply_M(p);
        float pAp = dotMat(p, Ap);
        if (pAp <= 1e-12f)
            break;

        float a = rr / pAp; // alpha: p 방향으로 얼마나 갈 지 step size

        // 갱신
        x = x + a * p;
        Mat new_r = residual - a * Ap;

        float new_rr = dotMat(new_r, new_r);
        if (sqrt(new_rr) / b_norm < params.cg_tol) { // 종료 조건
            residual = new_r;
            break;
        }

        float beta_cg = new_rr / std::max(1e-12f, rr); // 얼마나 섞을 지 비율
        p = new_r + beta_cg * p; // 지그재그 방지, 켤레 직교 방향
        residual = new_r;
        rr = new_rr;
    }
    return x;
}


// 커널을 peak를 중심으로 재정렬
static void recenterK_Peak(Mat& K) {CV_Assert(K.type() == CV_32F);
    Point maxLoc;
    double maxVal;
    minMaxLoc(K, nullptr, &maxVal, nullptr, &maxLoc); // 커널 K 에서 최댓값, 좌표 계산

    int cx = K.cols / 2; // 목표 커널 중심 좌표
    int cy = K.rows / 2;
    int tx = cx - maxLoc.x; // 이동량
    int ty = cy - maxLoc.y;

    Mat shift;
    circleShift(K, shift, tx, ty);
    K = shift;
}


static void postProcessK(Mat& K) {
    CV_Assert(K.type() == CV_32F);

    // 1. 커널 음수 제거
    cv::max(K, .0f, K);

    // 2. threshold, 약한 커널 응답 제거
    double k_max = 0.0;
    minMaxLoc(K, nullptr, &k_max); // peak의 크기
    if (k_max <= 1e-12) { // 블러가 없으면
        K.setTo(0);
        K.at<float>(K.rows / 2, K.cols / 2) = 1.0f; // 델타 커널
        return;
    }
    threshold(K, K, (float)(k_max / 50.0), .0f, THRESH_TOZERO);

    // 3) connected component: keep only the component containing the peak
    Mat bin; // 이진 바이너리
    compare(K, .0f, bin, CMP_GT); // CV_8U, 커널 k가 양수면 bin=255 & 아니면 bin=0

    if (countNonZero(bin) == 0) { // 커널 전부 텅 비었으면
        K.setTo(0);
        K.at<float>(K.rows / 2, K.cols / 2) = 1.0f; // 델타 커널
        return;
    }

    Mat labels; // connected component labeling
    int nLabels = connectedComponents(bin, labels, 8, CV_32S);
    // 라벨 총 갯수 반환 (배경은 label = 0 -> nlabels 1개)
    // 상하좌우+대각선 붙어있으면 한 덩어리 라벨링

    Point maxLoc;
    double maxVal;
    minMaxLoc(K, nullptr, &maxVal, nullptr, &maxLoc); // 커널에서 peak 위치 찾기

    int id = labels.at<int>(maxLoc); // peak가 속한 라벨 번호 읽기

    // 덩어리 없이 배경만 존재(라벨 1개)하거나, peak가 배경(id == 0)으로 찍힌 이상 케이스면 fallback
    if (nLabels <= 1 || id == 0) {
        K.setTo(0);
        K.at<float>(K.rows / 2, K.cols / 2) = 1.0f; // 델타 커널 복구
        return;
    }

    // peak가 속한 덩어리가 아닌 픽셀 0으로 셋팅
    K.setTo(0, labels != id);

    // 4) normalize
    double s = sum(K)[0];
    if (s <= 1e-12) { // s가 너무 작으면 수치 폭발하므로, 블러 없다고 가정
        K.setTo(0);
        K.at<float>(K.rows / 2, K.cols / 2) = 1.0f; // 델타 커널로 복구
        return;
    }
    K /= (float)s; // 커널의 합 1로 정규화

    // 5) circle shift로 재배열
    recenterK_Peak(K);

    // 6) shift 후 다시 정규화
    double s2 = sum(K)[0];
    if (s2 > 1e-12)
        K /= (float)s2;
}


// Coarse-to-Fine
static Result deblurring(const Mat& B, const DeblurParams& params) {
    CV_Assert(B.type() == CV_32F);

    // 1. 이미지 피라미드 생성 (Downsampling)
    vector<Mat> pyr;
    Mat t = B.clone();
    while (t.cols > params.max_K + 20 && t.rows > params.max_K + 20) {
        pyr.push_back(t);
        pyrDown(t, t);
    }
    pyr.push_back(t);
    reverse(pyr.begin(), pyr.end()); // 작은 이미지부터 시작
    
    /*
    for each scale:
        prediction step -> kernel estimation -> latent deconvolution
        resize latent and kernel for next scale
     */

    // 초기화
    Mat latent = pyr[0].clone();
    Mat kernel;
    
    // 2. Coarse-to-Fine 루프
    for (int i = 0; i < (int)pyr.size(); ++i) {
        Mat blur = pyr[i];

        // Upsample (이전 단계의 결과를 현재 크기로 확대)
        if (i > 0) {
            resize(latent, latent, blur.size());

            float ratio = (float)blur.cols / (float)pyr[i - 1].cols;
            int new_k = max(params.min_K, (int)(kernel.rows * ratio)); // 최소 3x3
            if (new_k % 2 == 0) // 커널 크기 홀수로
                new_k++;
            new_k = min(new_k, params.max_K); // upper bound 최종 커널 크기

            resize(kernel, kernel, Size(new_k, new_k), 0, 0, INTER_LINEAR); // 커널 업샘플링
            postProcessK(kernel);
        } else {
            int init_k = params.min_K;
            if (init_k % 2 == 0)
                init_k++;

            kernel = Mat::zeros(init_k, init_k, CV_32F);
            kernel.at<float>(init_k / 2, init_k / 2) = 1.0f; // 첫 스케일, 델타 커널로 초기화
        }

        cout << "[Scale " << i << "] Processing... (" << blur.cols << "x" << blur.rows << ")" << endl;
        const int max_iter = params.max_iter; // 반복 횟수 파라미터 튜닝
        float sigma_r0 = params.sigma_r0;
        float dt0 = params.dt0;

        // threshold init (스케일 당 1회)
        array<float, 4> tau_init{}; // 방향 4개에 대한 임계값
        bool tau_ready = false;
        
        // 3. 스케일 내부 반복
        for (int iter = 0; iter < max_iter; ++iter) {
            float sigma_r = sigma_r0 * pow(params.decay, (float)iter);
            float dt = dt0 * pow(params.decay, (float)iter);

            // A) Prediction Step
            Mat Px, Py;
            if (!tau_ready) { // 첫 iteration
                predict_gradient(latent, Px, Py, kernel.rows, params, sigma_r, dt, nullptr, &tau_init, 0);
                tau_ready = true;
            } else { // 이후 iter
                predict_gradient(latent, Px, Py, kernel.rows, params, sigma_r, dt, &tau_init, nullptr, iter);
            }
            // B) Kernel Estimation Step
            Mat K_prev = kernel.clone();
            Mat K_init = kernel.clone();

            kernel = estimate_kernel(blur, Px, Py, K_init, kernel.rows, params);
            postProcessK(kernel); // 커널 보정

            // C) Latent estimation (정규화 강도 alpha=0.1)
            // supplementary 흐름: K 추정 후 반드시 L을 한 번 갱신
            latent = deconv(blur, kernel, params);
            cv::max(latent, .0f, latent);
            cv::min(latent, 1.0f, latent); // 0과 1 사이로 클램핑

            // D) Kernel convergence check
            float denom = std::max(1e-8f, (float)norm(K_prev, NORM_L2));
            float relative_delta = (float)norm(kernel - K_prev, NORM_L2) / denom;

            if (relative_delta < params.kernel_tol) {
                break;
            }
        }
    }
    // 최종 커널 크기로 맞춤
    if (kernel.rows != params.max_K) {
        resize(kernel, kernel, Size(params.max_K, params.max_K), 0, 0, INTER_LINEAR);
        postProcessK(kernel);
        
        // 반환되는 latent와 final kernel을 일치시킴
        latent = deconv(B, kernel, params);
        cv::max(latent, .0f, latent);
        cv::min(latent, 1.0f, latent);
    }
    return { latent, kernel };
}


// 시각화 함수
static Mat visual_K(const Mat& K, int scale) {
    Mat K_vis;
    normalize(K, K_vis, 0, 255, NORM_MINMAX, CV_8U); // 정규화
    resize(K_vis, K_vis, Size(), scale, scale, INTER_NEAREST); // 확대
    return K_vis;
}


// 인위적 커널 정규화
static Mat normalizeKernel(const Mat& input) {
    Mat K;
    input.convertTo(K, CV_32F);
    cv::max(K, .0f, K);

    double s = sum(K)[0];
    if (s <= 1e-12) {
        K.setTo(0);
        K.at<float>(K.rows / 2, K.cols / 2) = 1.0f;
        return K;
    }

    K /= static_cast<float>(s);
    return K;
}

// 인위적 motion blur kernel 생성
static Mat makeMotionKernel(int ksize, int length, float angleDeg) {
    if (ksize % 2 == 0) ksize++;
    length = std::clamp(length, 1, ksize);
    Mat K = Mat::zeros(ksize, ksize, CV_32F);

    float rad = angleDeg * static_cast<float>(CV_PI) / 180.0f;
    float dx = cos(rad) * (length - 1) * .5f;
    float dy = sin(rad) * (length - 1) * .5f;

    Point2f center((ksize - 1) * .5f, (ksize - 1) * .5f);
    Point p1(cvRound(center.x - dx), cvRound(center.y - dy));
    Point p2(cvRound(center.x + dx), cvRound(center.y + dy));
    line(K, p1, p2, Scalar(1.0f), 1, LINE_AA);

    return normalizeKernel(K);
}

// custom kernel
static Mat makeCustomKernel() {
    Mat K = Mat::zeros(15, 15, CV_32F);

    for (int i = 2; i <= 12; ++i) {
        K.at<float>(i, i) = 1.0f;
    }

    return normalizeKernel(K);
}

static Mat centerPadKernel(const Mat& smallK, int ksize) {
    CV_Assert(smallK.type() == CV_32F);
    CV_Assert(ksize >= smallK.rows && ksize >= smallK.cols);

    if (ksize % 2 == 0) ksize++;
    Mat K = Mat::zeros(ksize, ksize, CV_32F);

    int x = (ksize - smallK.cols) / 2;
    int y = (ksize - smallK.rows) / 2;

    smallK.copyTo(K(Rect(x, y, smallK.cols, smallK.rows)));

    return normalizeKernel(K);
}

// 원본 이미지에 인위적 blur 적용
static Mat applyArtificialBlur(const Mat& src, const Mat& K) {
    Mat srcFloat;
    src.convertTo(srcFloat, CV_32F, 1.0 / 255.0);
    Mat blur;
    filter2D(srcFloat, blur, -1, K, Point(-1, -1), 0, BORDER_REFLECT101);

    cv::max(blur, 0.0f, blur);
    cv::min(blur, 1.0f, blur);

    Mat blurred;
    blur.convertTo(blurred, CV_8U, 255.0);
    return blurred;
}

struct PipelineOutput {
    Mat final_8u;
    Mat kernel_vis;
    double kernel_time_sec = 0.0;
    double total_time_sec = 0.0;
};

struct SliderState {
    int max_k = 12;
    int max_iter = 6;
    int sigma_r0 = 50;
    int dt0 = 100;
    int alpha = 100;
    int beta_tikhonov = 50;
};

struct AppState {
    DeblurParams params = DeblurParams::makeDefault();
    SliderState sliders;
    Mat src;
    string current_path;
    PipelineOutput output;
    bool dirty = true;
    bool has_result = false;
    bool suppress_slider_callback = false;
    string status = "Ready";
    string error_message;
    long long last_change_ms = 0;
};

static constexpr const char* kWindowMain = "Deblur";
static constexpr int kKernelSliderMax = 30;          // 3 ~ 63 (odd)
static constexpr int kMaxIterSliderMax = 14;         // 1 ~ 15
static constexpr int kSigmaR0SliderMax = 200;        // 0.00 ~ 2.00
static constexpr int kDt0SliderMax = 300;            // 0.00 ~ 3.00
static constexpr int kAlphaSliderMax = 1000;         // 0.000 ~ 1.000
static constexpr int kBetaSliderMax = 300;           // 0.0 ~ 30.0
static constexpr int kKernelVisualScale = 15;

static Rect sourcePanelRect() {
    return Rect(18, 60, 320, 260);
}

static long long nowMs() {
    return chrono::duration_cast<chrono::milliseconds>(
        chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static string trimText(const string& text) {
    size_t begin = 0;
    while (begin < text.size() && isspace(static_cast<unsigned char>(text[begin])))
        ++begin;

    size_t end = text.size();
    while (end > begin && isspace(static_cast<unsigned char>(text[end - 1])))
        --end;

    return text.substr(begin, end - begin);
}

static string formatFloat(float value, int precision) {
    ostringstream oss;
    oss << fixed << setprecision(precision) << value;
    return oss.str();
}

static vector<string> collectInputImages(int argc, char** argv) {
    vector<string> images;

    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            if (fs::exists(argv[i]))
                images.emplace_back(argv[i]);
        }
    }

    return images;
}

static string chooseImagePathWithDialog() {
#ifdef __APPLE__
    const char* command =
        "osascript "
        "-e 'try' "
        "-e 'POSIX path of (choose file with prompt \"Select an image\" of type {\"public.image\"})' "
        "-e 'on error number -128' "
        "-e 'return \"\"' "
        "-e 'end try'";

    FILE* pipe = popen(command, "r");
    if (!pipe)
        return "";

    char buffer[512];
    string output;
    while (fgets(buffer, sizeof(buffer), pipe))
        output += buffer;
    pclose(pipe);
    return trimText(output);
#else
    return "";
#endif
}

static Mat fitPreview(const Mat& src, int maxWidth, int maxHeight) {
    if (src.empty())
        return Mat();

    double scaleX = static_cast<double>(maxWidth) / static_cast<double>(src.cols);
    double scaleY = static_cast<double>(maxHeight) / static_cast<double>(src.rows);
    double scale = std::min(1.0, std::min(scaleX, scaleY));

    if (scale >= 0.999)
        return src.clone();

    Mat resized;
    resize(src, resized, Size(), scale, scale, INTER_AREA);
    return resized;
}

static Mat ensureBgr(const Mat& src) {
    if (src.empty())
        return Mat();

    if (src.channels() == 3)
        return src;

    Mat bgr;
    cvtColor(src, bgr, COLOR_GRAY2BGR);
    return bgr;
}

static void drawImagePanel(Mat& canvas, const Rect& rect, const Mat& src, const string& emptyMessage) {
    rectangle(canvas, rect, Scalar(180, 180, 180), 1, LINE_AA);

    if (src.empty()) {
        rectangle(canvas, rect, Scalar(248, 248, 248), FILLED);
        rectangle(canvas, rect, Scalar(180, 180, 180), 1, LINE_AA);
        putText(canvas, emptyMessage, Point(rect.x + 18, rect.y + rect.height / 2), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(100, 100, 100), 1, LINE_AA);
        return;
    }

    Mat preview = fitPreview(ensureBgr(src), rect.width, rect.height);
    rectangle(canvas, rect, Scalar(248, 248, 248), FILLED);
    int x = rect.x + (rect.width - preview.cols) / 2;
    int y = rect.y + (rect.height - preview.rows) / 2;
    preview.copyTo(canvas(Rect(x, y, preview.cols, preview.rows)));
    rectangle(canvas, rect, Scalar(180, 180, 180), 1, LINE_AA);
}

static int oddFromSlider(int value) {
    return 3 + 2 * std::clamp(value, 0, kKernelSliderMax);
}

static int sliderFromOdd(int value) {
    value = std::max(3, value);
    if (value % 2 == 0)
        value--;
    return std::clamp((value - 3) / 2, 0, kKernelSliderMax);
}

static void syncParamsFromSliders(AppState& app) {
    app.params.min_K = 3;
    app.params.max_K = oddFromSlider(app.sliders.max_k);
    app.params.max_iter = app.sliders.max_iter + 1;
    app.params.sigma_r0 = app.sliders.sigma_r0 / 100.0f;
    app.params.dt0 = app.sliders.dt0 / 100.0f;
    app.params.alpha = app.sliders.alpha / 1000.0f;
    app.params.beta_tikhonov = app.sliders.beta_tikhonov / 10.0f;
    app.params.sanitize();
}

static void syncSlidersFromParams(AppState& app) {
    app.suppress_slider_callback = true;

    app.sliders.max_k = sliderFromOdd(app.params.max_K);
    app.sliders.max_iter = std::clamp(app.params.max_iter - 1, 0, kMaxIterSliderMax);
    app.sliders.sigma_r0 = std::clamp(cvRound(app.params.sigma_r0 * 100.0f), 0, kSigmaR0SliderMax);
    app.sliders.dt0 = std::clamp(cvRound(app.params.dt0 * 100.0f), 0, kDt0SliderMax);
    app.sliders.alpha = std::clamp(cvRound(app.params.alpha * 1000.0f), 0, kAlphaSliderMax);
    app.sliders.beta_tikhonov = std::clamp(cvRound(app.params.beta_tikhonov * 10.0f), 0, kBetaSliderMax);

    setTrackbarPos("max_K", kWindowMain, app.sliders.max_k);
    setTrackbarPos("max_iter", kWindowMain, app.sliders.max_iter);
    setTrackbarPos("sigma_r0 x100", kWindowMain, app.sliders.sigma_r0);
    setTrackbarPos("dt0 x100", kWindowMain, app.sliders.dt0);
    setTrackbarPos("alpha x1000", kWindowMain, app.sliders.alpha);
    setTrackbarPos("beta x10", kWindowMain, app.sliders.beta_tikhonov);

    app.suppress_slider_callback = false;
}

static void renderMainWindow(const AppState& app) {
    Mat canvas(370, 1080, CV_8UC3, Scalar(245, 245, 245));

    string imageName = app.current_path.empty() ? "(none)" : fs::path(app.current_path).filename().string();
    string status = app.error_message.empty() ? app.status : ("Error: " + app.error_message);
    string info = "Image: " + imageName + "   Status: " + status;

    putText(canvas, info, Point(18, 28),
            FONT_HERSHEY_SIMPLEX, 0.55, Scalar(35, 35, 35), 1, LINE_AA);

    drawImagePanel(canvas, sourcePanelRect(), app.src, "Click here to open image");

    drawImagePanel(
        canvas,
        Rect(364, 90, 180, 180),
        app.has_result ? app.output.kernel_vis : Mat(),
        "Run first"
    );

    drawImagePanel(
        canvas,
        Rect(570, 60, 492, 260),
        app.has_result ? app.output.final_8u : Mat(),
        "Press R to run"
    );

    string footerLeft =
        "K=" + to_string(app.params.max_K) +
        "  iter=" + to_string(app.params.max_iter) +
        "  sigma=" + formatFloat(app.params.sigma_r0, 2) +
        "  dt=" + formatFloat(app.params.dt0, 2) +
        "  alpha=" + formatFloat(app.params.alpha, 3) +
        "  beta=" + formatFloat(app.params.beta_tikhonov, 1);

    putText(canvas, footerLeft, Point(18, 344),
            FONT_HERSHEY_SIMPLEX, 0.48, Scalar(60, 60, 60), 1, LINE_AA);

    if (app.has_result) {
        string footerRight =
            "kernel " + formatFloat(static_cast<float>(app.output.kernel_time_sec), 3) + "s"
            "   total " + formatFloat(static_cast<float>(app.output.total_time_sec), 3) + "s";

        putText(canvas, footerRight, Point(700, 344),
                FONT_HERSHEY_SIMPLEX, 0.48, Scalar(60, 60, 60), 1, LINE_AA);
    }

    imshow(kWindowMain, canvas);
}

static void markDirty(AppState& app, const string& reason) {
    app.dirty = true;
    app.status = reason;
    app.error_message.clear();
    app.last_change_ms = nowMs();
    renderMainWindow(app);
}

static void onTrackbarChanged(int, void* userdata) {
    auto* app = static_cast<AppState*>(userdata);
    if (!app || app->suppress_slider_callback)
        return;

    syncParamsFromSliders(*app);
    syncSlidersFromParams(*app);
    markDirty(*app, "Parameters changed");
}

static void createTrackbars(AppState& app) {
    namedWindow(kWindowMain, WINDOW_AUTOSIZE);

    createTrackbar("max_K", kWindowMain, &app.sliders.max_k, kKernelSliderMax, onTrackbarChanged, &app);
    createTrackbar("max_iter", kWindowMain, &app.sliders.max_iter, kMaxIterSliderMax, onTrackbarChanged, &app);
    createTrackbar("sigma_r0 x100", kWindowMain, &app.sliders.sigma_r0, kSigmaR0SliderMax, onTrackbarChanged, &app);
    createTrackbar("dt0 x100", kWindowMain, &app.sliders.dt0, kDt0SliderMax, onTrackbarChanged, &app);
    createTrackbar("alpha x1000", kWindowMain, &app.sliders.alpha, kAlphaSliderMax, onTrackbarChanged, &app);
    createTrackbar("beta x10", kWindowMain, &app.sliders.beta_tikhonov, kBetaSliderMax, onTrackbarChanged, &app);
}

static PipelineOutput processImage(const Mat& src, const DeblurParams& inputParams) {
    DeblurParams params = inputParams;
    params.sanitize();

    int64 total_start = getTickCount();

    Mat srcFloat;
    src.convertTo(srcFloat, CV_32F, 1.0 / 255.0);

    vector<Mat> bgr;
    split(srcFloat, bgr);

    Mat gray8u;
    cvtColor(src, gray8u, COLOR_BGR2GRAY);
    Mat gray;
    gray8u.convertTo(gray, CV_32F, 1.0 / 255.0);

    int64 kernel_start = getTickCount();
    Result blind = deblurring(gray, params);
    int64 kernel_end = getTickCount();

    vector<Mat> out(3);
    for (int c = 0; c < 3; ++c) {
        out[c] = deconv(bgr[c], blind.kernel, params);
        cv::max(out[c], .0f, out[c]);
        cv::min(out[c], 1.0f, out[c]);
    }

    Mat final_float;
    merge(out, final_float);

    Mat final_8u;
    final_float.convertTo(final_8u, CV_8U, 255.0);

    int64 total_end = getTickCount();

    PipelineOutput output;
    output.final_8u = final_8u;
    output.kernel_vis = visual_K(blind.kernel, kKernelVisualScale);
    output.kernel_time_sec = (kernel_end - kernel_start) / getTickFrequency();
    output.total_time_sec = (total_end - total_start) / getTickFrequency();
    return output;
}




// custom kernel 실행
static PipelineOutput processSyntheticExperiment(const Mat& cleanSrc, const DeblurParams& inputParams) {
    DeblurParams params = inputParams;
    params.sanitize();

    // T 키 실험에서는 custom kernel 사용
    Mat customK = makeCustomKernel();

    // custom kernel 실험에서는 커널 크기를 customK와 일치시킴
    params.max_K = customK.rows;
    params.min_K = 3;
    params.sanitize();

    Mat gtKernel = customK.clone();

    // 원본 이미지에 custom blur 적용
    Mat blurred = applyArtificialBlur(cleanSrc, gtKernel);

    // 복원
    PipelineOutput output = processImage(blurred, params);

    const char* home = std::getenv("HOME");
    fs::path saveDir = home
        ? fs::path(home) / "Desktop" / "synthetic_output"
        : fs::current_path() / "synthetic_output";

    fs::create_directories(saveDir);

    bool ok1 = imwrite((saveDir / "custom_blurred.png").string(), blurred);
    bool ok2 = imwrite((saveDir / "custom_ground_truth_kernel.png").string(), visual_K(gtKernel, kKernelVisualScale));
    bool ok3 = imwrite((saveDir / "custom_deblur_result.png").string(), output.final_8u);
    bool ok4 = imwrite((saveDir / "custom_estimated_kernel.png").string(), output.kernel_vis);

    cout << "Custom synthetic experiment saved:" << endl;
    cout << "Save directory: " << saveDir.string() << endl;
    cout << " - custom_blurred.png: " << (ok1 ? "OK" : "FAIL") << endl;
    cout << " - custom_ground_truth_kernel.png: " << (ok2 ? "OK" : "FAIL") << endl;
    cout << " - custom_deblur_result.png: " << (ok3 ? "OK" : "FAIL") << endl;
    cout << " - custom_estimated_kernel.png: " << (ok4 ? "OK" : "FAIL") << endl;

    return output;
}


static bool loadImage(AppState& app, const string& path) {
    if (path.empty())
        return false;

    Mat loaded = imread(path);
    if (loaded.empty()) {
        app.current_path = path;
        app.src.release();
        app.has_result = false;
        app.status = "Image load failed";
        app.error_message = "Failed to load: " + path;
        renderMainWindow(app);
        return false;
    }

    app.current_path = path;
    app.src = loaded;
    app.has_result = false;
    app.error_message.clear();
    markDirty(app, "Image loaded");
    return true;
}

static void onMouse(int event, int x, int y, int, void* userdata) {
    if (event != EVENT_LBUTTONDOWN)
        return;

    auto* app = static_cast<AppState*>(userdata);
    if (!app)
        return;

    if (!sourcePanelRect().contains(Point(x, y)))
        return;

    string picked = chooseImagePathWithDialog();
    if (!picked.empty())
        loadImage(*app, picked);
}

static bool processCurrentImage(AppState& app) {
    if (app.src.empty()) {
        app.dirty = false;
        app.status = "No source image";
        app.error_message = "Click the source image panel to open an image";
        renderMainWindow(app);
        return false;
    }

    app.status = "Processing...";
    app.error_message.clear();
    renderMainWindow(app);
    waitKey(1);

    try {
        app.output = processImage(app.src, app.params);
        app.has_result = true;
        app.dirty = false;
        app.status = "Processed";
        renderMainWindow(app);
        return true;
    } catch (const cv::Exception& e) {
        app.dirty = false;
        app.has_result = false;
        app.status = "OpenCV error";
        app.error_message = e.what();
        renderMainWindow(app);
        return false;
    } catch (const std::exception& e) {
        app.dirty = false;
        app.has_result = false;
        app.status = "Runtime error";
        app.error_message = e.what();
        renderMainWindow(app);
        return false;
    }
}

int main(int argc, char** argv) {
    std::cout.setf(std::ios::unitbuf);

    AppState app;
    app.params = DeblurParams::makeDefault();
    vector<string> inputImages = collectInputImages(argc, argv);
    app.last_change_ms = nowMs();

    createTrackbars(app);
    setMouseCallback(kWindowMain, onMouse, &app);
    syncSlidersFromParams(app);
    renderMainWindow(app);

    if (inputImages.empty()) {
        string picked = chooseImagePathWithDialog();
        if (!picked.empty())
            inputImages.push_back(picked);
    }

    bool loaded = false;
    for (const string& path : inputImages) {
        if (loadImage(app, path)) {
            loaded = true;
            break;
        }
    }

    if (!loaded) {
        app.dirty = false;
        app.status = "No image selected";
        app.error_message = "Click the source image panel to open an image";
        renderMainWindow(app);
        cout << "No image selected. Click the source image panel to open an image." << endl;
    }

    while (true) {
        int key = waitKey(30);
        if (key < 0)
            continue;

        key &= 0xff;

        if (key == 27 || key == 'q' || key == 'Q')
            break;

        if (key == 'r' || key == 'R') {
            processCurrentImage(app);
        }

        if (key == 't' || key == 'T') {
            if (app.src.empty()) {
                app.status = "No source image";
                app.error_message = "Open a clean image first";
                renderMainWindow(app);
                continue;
            }

            app.status = "Synthetic experiment...";
            app.error_message.clear();
            renderMainWindow(app);
            waitKey(1);

            try {
                app.output = processSyntheticExperiment(app.src, app.params);
                app.has_result = true;
                app.dirty = false;
                app.status = "Synthetic experiment done";
                renderMainWindow(app);
            } catch (const cv::Exception& e) {
                app.has_result = false;
                app.status = "OpenCV error";
                app.error_message = e.what();
                renderMainWindow(app);
            } catch (const std::exception& e) {
                app.has_result = false;
                app.status = "Runtime error";
                app.error_message = e.what();
                renderMainWindow(app);
            }
        }

        if (key == 's' || key == 'S') {
            if (app.has_result) {
                const char* home = std::getenv("HOME");
                fs::path saveDir = home
                    ? fs::path(home) / "Desktop" / "deblur_output"
                    : fs::current_path() / "deblur_output";

                fs::create_directories(saveDir);

                bool ok1 = imwrite((saveDir / "deblur_result.png").string(), app.output.final_8u);
                bool ok2 = imwrite((saveDir / "estimated_kernel.png").string(), app.output.kernel_vis);

                cout << "Saved result:" << endl;
                cout << "Save directory: " << saveDir.string() << endl;
                cout << " - deblur_result.png: " << (ok1 ? "OK" : "FAIL") << endl;
                cout << " - estimated_kernel.png: " << (ok2 ? "OK" : "FAIL") << endl;
            }
        }
    }

    destroyAllWindows();
    return 0;
}



