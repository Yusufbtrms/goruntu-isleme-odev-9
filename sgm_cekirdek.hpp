// sgm_cekirdek.hpp -- Odev 9: OpenCV'siz cekirdek (SGM, blok eslestirme, seyrek eslestirme, olcum).
//
// Bu dosya yalnizca standart kutuphane kullanir; resim okuma/yazma ve kenar bulma odev9_sgm.cpp icindedir.
//
// SGM (Semi-Global Matching, Hirschmuller 2005) ozeti:
//   1) Maliyet hacmi C(x,y,d): sol resimde (x,y) ile sag resimde (x-d,y) arasindaki benzemezlik (burada kucuk pencerede
//      ortalama mutlak fark, 0..255).
//   2) Her yonde r (8 yon) yol maliyeti:
//        Lr(p,d) = C(p,d) + min( Lr(p-r,d),
//                                Lr(p-r,d-1) + P1,
//                                Lr(p-r,d+1) + P1,
//                                min_k Lr(p-r,k) + P2 ) - min_k Lr(p-r,k)
//      P1: komsu pikselde farkin 1 degismesi cezasi (egimli yuzeyler), P2: daha buyuk ziplama cezasi (nesne siniri).
//      Sonuncu terim sadece sayilarin buyumesini engeller.
//   3) S(p,d) = toplam_r Lr(p,d); fark = argmin_d S(p,d) (kazanan hepsini alir), istege bagli alt-piksel (parabol).
//   4) Sol-sag tutarlilik: sag resim icin de fark bulunur; ikisi uyusmuyorsa piksel gecersiz (-1) yapilir.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace sgm {

struct Gray {
    int w = 0, h = 0;
    std::vector<uint8_t> a;
    Gray() = default;
    Gray(int W, int H) : w(W), h(H), a(static_cast<size_t>(W) * H, 0) {}
    uint8_t at(int x, int y) const { return a[static_cast<size_t>(y) * w + x]; }
};

struct Disp {  // fark haritasi; gecersiz = -1
    int w = 0, h = 0;
    std::vector<float> a;
    Disp() = default;
    Disp(int W, int H, float v = -1.0f) : w(W), h(H), a(static_cast<size_t>(W) * H, v) {}
    float at(int x, int y) const { return a[static_cast<size_t>(y) * w + x]; }
};

using Mask = std::vector<uint8_t>;  // w*h, 0/1 (bos = hepsi)

// ---- yatay cevirme (--ref 3 icin) ----
inline Disp flipDisp(const Disp& d) {
    Disp o(d.w, d.h);
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x) o.a[static_cast<size_t>(y) * d.w + x] = d.at(d.w - 1 - x, y);
    return o;
}
inline Mask flipMask(const Mask& m, int w, int h) {
    Mask o(m.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) o[static_cast<size_t>(y) * w + x] = m[static_cast<size_t>(y) * w + (w - 1 - x)];
    return o;
}

// ------------------------------------------------------------------------------------------------
// 1) Maliyet hacmi: C[(y*w+x)*D + d] = (cw x cw) penceresinde ortalama |L(x,y) - R(x-d,y)|; x-d < 0 ise 255
// ------------------------------------------------------------------------------------------------
inline void buildCost(const Gray& L, const Gray& R, int D, int cw, std::vector<float>& C) {
    const int w = L.w, h = L.h, r = cw / 2;
    C.assign(static_cast<size_t>(w) * h * D, 255.0f);
    std::vector<float> ad(static_cast<size_t>(w) * h), tmp(static_cast<size_t>(w) * h);
    std::vector<double> pre(std::max(w, h) + 1);
    for (int d = 0; d < D; ++d) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                ad[static_cast<size_t>(y) * w + x] = x >= d ? static_cast<float>(std::abs(static_cast<int>(L.at(x, y)) - static_cast<int>(R.at(x - d, y)))) : 255.0f;
        // yatay toplam (pencere resim disina tasarsa kirpilir)
        for (int y = 0; y < h; ++y) {
            pre[0] = 0;
            for (int x = 0; x < w; ++x) pre[x + 1] = pre[x] + ad[static_cast<size_t>(y) * w + x];
            for (int x = 0; x < w; ++x) {
                const int x0 = std::max(0, x - r), x1 = std::min(w - 1, x + r);
                tmp[static_cast<size_t>(y) * w + x] = static_cast<float>(pre[x1 + 1] - pre[x0]);
            }
        }
        // dikey toplam ve ortalama
        for (int x = 0; x < w; ++x) {
            pre[0] = 0;
            for (int y = 0; y < h; ++y) pre[y + 1] = pre[y] + tmp[static_cast<size_t>(y) * w + x];
            for (int y = 0; y < h; ++y) {
                const int y0 = std::max(0, y - r), y1 = std::min(h - 1, y + r);
                const int x0 = std::max(0, x - r), x1 = std::min(w - 1, x + r);
                const double cnt = static_cast<double>(y1 - y0 + 1) * (x1 - x0 + 1);
                C[(static_cast<size_t>(y) * w + x) * D + d] = static_cast<float>((pre[y1 + 1] - pre[y0]) / cnt);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 2) Yon boyunca maliyet toplama (ndirs = 1, 2, 4 veya 8 yon; sirasiyla sag, sol, asagi, yukari, 4 capraz)
// ------------------------------------------------------------------------------------------------
inline void aggregate(const std::vector<float>& C, int w, int h, int D, float P1, float P2, int ndirs, std::vector<float>& S) {
    static const int DX[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    static const int DY[8] = {0, 0, 1, -1, 1, 1, -1, -1};
    S.assign(C.size(), 0.0f);
    std::vector<float> Lr(C.size());
    ndirs = std::max(1, std::min(8, ndirs));
    for (int k = 0; k < ndirs; ++k) {
        const int dx = DX[k], dy = DY[k];
        const int y0 = dy >= 0 ? 0 : h - 1, y1 = dy >= 0 ? h : -1, ys = dy >= 0 ? 1 : -1;  // onceki piksel her zaman once islenir
        const int x0 = dx >= 0 ? 0 : w - 1, x1 = dx >= 0 ? w : -1, xs = dx >= 0 ? 1 : -1;
        for (int y = y0; y != y1; y += ys)
            for (int x = x0; x != x1; x += xs) {
                const size_t i = (static_cast<size_t>(y) * w + x) * D;
                const int px = x - dx, py = y - dy;
                if (px < 0 || px >= w || py < 0 || py >= h) {
                    for (int d = 0; d < D; ++d) Lr[i + d] = C[i + d];  // yolun basi
                } else {
                    const size_t j = (static_cast<size_t>(py) * w + px) * D;
                    float mn = Lr[j];
                    for (int d = 1; d < D; ++d) mn = std::min(mn, Lr[j + d]);
                    for (int d = 0; d < D; ++d) {
                        float best = std::min(Lr[j + d], mn + P2);
                        if (d > 0) best = std::min(best, Lr[j + d - 1] + P1);
                        if (d < D - 1) best = std::min(best, Lr[j + d + 1] + P1);
                        Lr[i + d] = C[i + d] + best - mn;
                    }
                }
                for (int d = 0; d < D; ++d) S[i + d] += Lr[i + d];
            }
    }
}

// ------------------------------------------------------------------------------------------------
// 3-4) Karar: sol referansli fark + sag referansli fark, sol-sag tutarlilik, alt-piksel
// ------------------------------------------------------------------------------------------------
inline Disp decide(const std::vector<float>& S, int w, int h, int D, bool lrCheck, int lrTol, bool subpixel) {
    Disp dl(w, h), dr(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * D;
            int bd = 0;
            for (int d = 1; d < D; ++d)
                if (S[i + d] < S[i + bd]) bd = d;
            float v = static_cast<float>(bd);
            if (subpixel && bd > 0 && bd < D - 1) {
                const float c0 = S[i + bd - 1], c1 = S[i + bd], c2 = S[i + bd + 1];
                const float den = c0 - 2.0f * c1 + c2;
                if (den > 1e-6f) v += std::max(-0.5f, std::min(0.5f, (c0 - c2) / (2.0f * den)));
            }
            dl.a[static_cast<size_t>(y) * w + x] = v;
        }
    if (!lrCheck) return dl;
    for (int y = 0; y < h; ++y)  // sag resimdeki (xr,y) pikseli: sol resimde xr+d ile eslesir
        for (int xr = 0; xr < w; ++xr) {
            int bd = -1;
            float bc = 1e30f;
            for (int d = 0; d < D && xr + d < w; ++d) {
                const float c = S[(static_cast<size_t>(y) * w + (xr + d)) * D + d];
                if (c < bc) {
                    bc = c;
                    bd = d;
                }
            }
            dr.a[static_cast<size_t>(y) * w + xr] = static_cast<float>(bd);
        }
    Disp out = dl;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int d = static_cast<int>(std::lround(dl.at(x, y)));
            const int xr = x - d;
            if (xr < 0 || std::fabs(dr.at(xr, y) - static_cast<float>(d)) > static_cast<float>(lrTol)) out.a[static_cast<size_t>(y) * w + x] = -1.0f;
        }
    return out;
}

// ------------------------------------------------------------------------------------------------
// Kendi blok eslestirme / seyrek eslestirme: ayni imzali maliyet fonksiyonlari, fonksiyon gostericisi
// ------------------------------------------------------------------------------------------------
using CostFn = double (*)(const Gray& L, const Gray& R, int x, int y, int d, int half);

inline double costSAD(const Gray& L, const Gray& R, int x, int y, int d, int half) {
    int s = 0;
    for (int j = -half; j <= half; ++j)
        for (int i = -half; i <= half; ++i) s += std::abs(static_cast<int>(L.at(x + i, y + j)) - static_cast<int>(R.at(x - d + i, y + j)));
    return static_cast<double>(s);
}

inline double costZNCC(const Gray& L, const Gray& R, int x, int y, int d, int half) {  // maliyet = 1 - ZNCC
    long long sl = 0, sr = 0, sll = 0, srr = 0, slr = 0;
    for (int j = -half; j <= half; ++j)
        for (int i = -half; i <= half; ++i) {
            const int a = L.at(x + i, y + j), b = R.at(x - d + i, y + j);
            sl += a;
            sr += b;
            sll += a * a;
            srr += b * b;
            slr += a * b;
        }
    const double n = static_cast<double>((2 * half + 1) * (2 * half + 1));
    const double ml = sl / n, mr = sr / n;
    const double vl = sll - n * ml * ml, vr = srr - n * mr * mr;
    const double den = std::sqrt(std::max(0.0, vl) * std::max(0.0, vr));
    if (den < 1e-6) return 1.0;
    return 1.0 - (slr - n * ml * mr) / den;
}

// mask bos ise tum pikseller, doluysa yalnizca mask != 0 pikselleri eslestirilir (seyrek). uniq > 0: en iyi maliyet ikinci iyinin
// (en iyiden 1'den fazla uzak farkta) 1/(1+uniq) katindan kucuk olmali; olmazsa piksel gecersiz (belirsiz eslesme).
inline Disp blockMatch(const Gray& L, const Gray& R, const Mask& mask, int maxD, int half, CostFn fn, double uniq, long long* nComputed = nullptr) {
    Disp out(L.w, L.h);
    long long cnt = 0;
    std::vector<double> c(maxD);
    for (int y = half; y < L.h - half; ++y)
        for (int x = half; x < L.w - half; ++x) {
            if (!mask.empty() && !mask[static_cast<size_t>(y) * L.w + x]) continue;
            const int dmax = std::min(maxD - 1, x - half);
            if (dmax < 0) continue;
            int bd = 0;
            for (int d = 0; d <= dmax; ++d) {
                c[d] = fn(L, R, x, y, d, half);
                if (c[d] < c[bd]) bd = d;
            }
            ++cnt;
            if (uniq > 0.0) {
                double second = 1e300;
                for (int d = 0; d <= dmax; ++d)
                    if (std::abs(d - bd) > 1) second = std::min(second, c[d]);
                if (second < 1e299 && second < c[bd] * (1.0 + uniq)) continue;  // belirsiz
            }
            out.a[static_cast<size_t>(y) * L.w + x] = static_cast<float>(bd);
        }
    if (nComputed) *nComputed = cnt;
    return out;
}

// ------------------------------------------------------------------------------------------------
// Olcum: gercek fark gt (> 0 olan pikseller), isteye bagli mask icinde
// ------------------------------------------------------------------------------------------------
struct Metric {
    long long nRef = 0, nValid = 0, nBad = 0;  // nRef: degerlendirilen gercek piksel, nValid: fark uretilen, nBad: |hata| > 1
    double rmse = 0.0;
    double validPct() const { return nRef ? 100.0 * nValid / nRef : 0.0; }
    double badPct() const { return nValid ? 100.0 * nBad / nValid : 0.0; }
};
inline Metric evaluate(const Disp& d, const Disp& gt, const Mask& mask) {
    Metric m;
    double se = 0.0;
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x) {
            const size_t i = static_cast<size_t>(y) * d.w + x;
            if (!mask.empty() && !mask[i]) continue;
            const float g = gt.a[i];
            if (g <= 0.0f) continue;
            ++m.nRef;
            const float v = d.a[i];
            if (v < 0.0f) continue;
            ++m.nValid;
            const double e = std::fabs(static_cast<double>(v) - g);
            if (e > 1.0) ++m.nBad;
            se += e * e;
        }
    m.rmse = m.nValid ? std::sqrt(se / m.nValid) : 0.0;
    return m;
}

}  // namespace sgm
