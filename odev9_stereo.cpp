// Ödev 9: Tsukuba stereo çifti (1. ve 3. resim) ile fark haritası (disparity map).
//
// Bölüm 1: OpenCV StereoBM ve StereoSGBM ile fark haritası.
// Bölüm 2: Kendi blok eşleştirme fonksiyonumuz (StereoBM kullanmadan).
// Bölüm 3: Blok benzerliği için üç ölçü: SAD, SSD, ZNCC. Üçü de aynı parametre sayısı ve türleriyle yazılmış fonksiyonlardır ve
//          fonksiyon göstericisi (BlockCostFn) ile çağrılır. Hepsi "küçük maliyet = iyi eşleşme" olacak biçimdedir
//          (ZNCC için maliyet = 1 - ZNCC).
//
// Fark haritası, sol resimdeki bir pikselin sağ resimde ne kadar sola kaydığıdır (d = xSol - xSag). Yakın nesnelerde fark büyüktür.
//   - Sol resim = 1. resim (col1), sağ resim = 3. resim (col3) (varsayılan). "--ref 3" verilirse resimler yatay çevrilip rolleri
//     değiştirilir ve sonuç tekrar çevrilerek 3. resmin geometrisinde (referans = 3. resim) verilir.
//
// Her yöntem için: geçerli piksel oranı, fark aralığı ve ortalaması, süre, SGBM sonucu ile uyum (|fark| <= 1), ve --gt verilirse
// gerçek fark haritasına göre kötü piksel oranı (|hata| > 1) ve RMSE. Ayrıca AYDINLATMA DAYANIKLILIĞI deneyi: sağ resme
// kazanç ve kayma uygulanır (1.3 * I + 20) ve üç ölçünün fark haritası ne kadar değişir ölçülür.
//
// Kullanım: ./stereo sol.ppm sag.ppm [--outdir cikti_stereo] [--maxdisp 64] [--block 9] [--bmblock 15] [--sgbmblock 5] [--ref 1|3]
//                    [--gt gercek.pgm --gtdiv S --gtmul M]
//   --gt: gerçek fark haritası (örn. Tsukuba truedisp.row3.col3.pgm); gerçek fark = piksel / S * M (S: ölçek çarpanı, M: taban çizgisi
//         oranı; ikisi de veri setinin açıklamasından). Program, SGBM / gerçek farkın ortanca oranını yazdırır (M için ipucu).
// Derleme:  g++ -O2 odev9_stereo.cpp -o stereo.exe -std=c++17 $(pkg-config --cflags --libs opencv5)

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/calib3d.hpp>)
#include <opencv2/calib3d.hpp>
#endif
#if __has_include(<opencv2/stereo.hpp>)
#include <opencv2/stereo.hpp>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fsys = std::filesystem;
using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------------------------
// Blok benzerlik olculeri (ayni parametre sayisi ve turleri; fonksiyon gostericisiyle cagrilir)
//   L, R: 8-bit gri sol ve sag resim; (x, y): sol resimde blok merkezi; d: fark; half: blok yari boyutu (blok = 2 half + 1)
//   Sag resimde blok merkezi (x - d, y). Cagiran, blogun resim icinde kalmasini garanti eder.
//   Donus: maliyet (kucuk = iyi eslesme)
// ---------------------------------------------------------------------------------------------
using BlockCostFn = double (*)(const cv::Mat& L, const cv::Mat& R, int x, int y, int d, int half);

static long long g_znccFlat = 0;  // ZNCC'de varyansi (neredeyse) sifir olan (dokusuz) blok sayisi

static double costSAD(const cv::Mat& L, const cv::Mat& R, int x, int y, int d, int half) {
    int s = 0;
    for (int j = -half; j <= half; ++j) {
        const uchar* pl = L.ptr<uchar>(y + j) + x - half;
        const uchar* pr = R.ptr<uchar>(y + j) + x - d - half;
        for (int i = 0; i <= 2 * half; ++i) s += std::abs(static_cast<int>(pl[i]) - static_cast<int>(pr[i]));
    }
    return static_cast<double>(s);
}

static double costSSD(const cv::Mat& L, const cv::Mat& R, int x, int y, int d, int half) {
    int s = 0;
    for (int j = -half; j <= half; ++j) {
        const uchar* pl = L.ptr<uchar>(y + j) + x - half;
        const uchar* pr = R.ptr<uchar>(y + j) + x - d - half;
        for (int i = 0; i <= 2 * half; ++i) {
            const int diff = static_cast<int>(pl[i]) - static_cast<int>(pr[i]);
            s += diff * diff;
        }
    }
    return static_cast<double>(s);
}

static double costZNCC(const cv::Mat& L, const cv::Mat& R, int x, int y, int d, int half) {
    int sl = 0, sr = 0, sll = 0, srr = 0, slr = 0;
    for (int j = -half; j <= half; ++j) {
        const uchar* pl = L.ptr<uchar>(y + j) + x - half;
        const uchar* pr = R.ptr<uchar>(y + j) + x - d - half;
        for (int i = 0; i <= 2 * half; ++i) {
            const int a = pl[i], b = pr[i];
            sl += a;
            sr += b;
            sll += a * a;
            srr += b * b;
            slr += a * b;
        }
    }
    const double n = static_cast<double>((2 * half + 1) * (2 * half + 1));
    const double ml = sl / n, mr = sr / n;
    const double vl = sll - n * ml * ml, vr = srr - n * mr * mr;
    const double den = std::sqrt(std::max(0.0, vl) * std::max(0.0, vr));
    if (den < 1e-6) {  // en az bir blok dokusuz (duz): ZNCC tanimsiz, 0 kabul edilir
        ++g_znccFlat;
        return 1.0;
    }
    const double z = (slr - n * ml * mr) / den;
    return 1.0 - z;
}

// ---------------------------------------------------------------------------------------------
// Kendi blok eslestirme fonksiyonumuz: her piksel icin 0 .. maxDisp-1 farklari denenir, maliyeti en kucuk olan fark secilir.
// Donus: CV_32F fark haritasi; gecersiz (blok resim disina tasiyor ya da gecerli fark yok) = -1.
// ---------------------------------------------------------------------------------------------
static long long g_evals = 0;

static cv::Mat blockMatch(const cv::Mat& L, const cv::Mat& R, int maxDisp, int block, BlockCostFn cost, double& ms) {
    const int half = block / 2;
    cv::Mat disp(L.size(), CV_32F, cv::Scalar(-1.0f));
    g_evals = 0;
    const auto t0 = Clock::now();
    for (int y = half; y < L.rows - half; ++y)
        for (int x = half; x < L.cols - half; ++x) {
            const int dmax = std::min(maxDisp - 1, x - half);
            if (dmax < 0) continue;
            double best = 1e300;
            int bd = -1;
            for (int d = 0; d <= dmax; ++d) {
                const double c = cost(L, R, x, y, d, half);
                if (c < best) {
                    best = c;
                    bd = d;
                }
            }
            g_evals += dmax + 1;
            disp.at<float>(y, x) = static_cast<float>(bd);
        }
    ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return disp;
}

// ---------------------------------------------------------------------------------------------
// Yardimcilar
// ---------------------------------------------------------------------------------------------
static cv::Mat toFloat(const cv::Mat& d16, double scale) {  // OpenCV CV_16S sabit nokta (x16) -> CV_32F; gecersiz < 0 -> -1
    cv::Mat f(d16.size(), CV_32F);
    for (int y = 0; y < d16.rows; ++y)
        for (int x = 0; x < d16.cols; ++x) {
            const float v = static_cast<float>(d16.at<short>(y, x) / scale);
            f.at<float>(y, x) = v < 0.0f ? -1.0f : v;
        }
    return f;
}

static cv::Mat colorize(const cv::Mat& d, double maxDisp, cv::Mat* gray8Out = nullptr) {
    cv::Mat g(d.size(), CV_8UC1, cv::Scalar(0)), color;
    for (int y = 0; y < d.rows; ++y)
        for (int x = 0; x < d.cols; ++x) {
            const float v = d.at<float>(y, x);
            g.at<uchar>(y, x) = v < 0.0f ? 0 : cv::saturate_cast<uchar>(255.0 * v / maxDisp);
        }
    cv::applyColorMap(g, color, cv::COLORMAP_JET);
    for (int y = 0; y < d.rows; ++y)
        for (int x = 0; x < d.cols; ++x)
            if (d.at<float>(y, x) < 0.0f) color.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 0);  // gecersiz: siyah
    if (gray8Out) *gray8Out = g;
    return color;
}

struct Stats {
    double validPct = 0, mean = 0, mn = 0, mx = 0;
};
static Stats statsOf(const cv::Mat& d) {
    Stats s;
    long long n = 0;
    double sum = 0, mn = 1e9, mx = -1e9;
    for (int y = 0; y < d.rows; ++y)
        for (int x = 0; x < d.cols; ++x) {
            const float v = d.at<float>(y, x);
            if (v < 0.0f) continue;
            ++n;
            sum += v;
            mn = std::min(mn, static_cast<double>(v));
            mx = std::max(mx, static_cast<double>(v));
        }
    s.validPct = 100.0 * n / static_cast<double>(d.total());
    s.mean = n ? sum / n : 0.0;
    s.mn = n ? mn : 0.0;
    s.mx = n ? mx : 0.0;
    return s;
}

// iki haritanin ikisinde de gecerli piksellerde |fark| <= tol olanlarin orani (%)
static double agreement(const cv::Mat& a, const cv::Mat& b, double tol, long long* nBoth = nullptr) {
    long long both = 0, ok = 0;
    for (int y = 0; y < a.rows; ++y)
        for (int x = 0; x < a.cols; ++x) {
            const float va = a.at<float>(y, x), vb = b.at<float>(y, x);
            if (va < 0.0f || vb < 0.0f) continue;
            ++both;
            if (std::fabs(va - vb) <= tol) ++ok;
        }
    if (nBoth) *nBoth = both;
    return both ? 100.0 * ok / both : 0.0;
}

struct Res {
    std::string name;
    cv::Mat d;  // CV_32F, referans geometrisinde, gecersiz = -1
    double ms = 0.0;
};

static cv::Mat flipH(const cv::Mat& m) {
    cv::Mat o;
    cv::flip(m, o, 1);
    return o;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Kullanim: ./stereo sol.ppm sag.ppm [--outdir cikti_stereo] [--maxdisp 64] [--block 9] [--bmblock 15] [--sgbmblock 5] [--ref 1|3] [--gt gercek.pgm --gtdiv S --gtmul M]\n";
        return 1;
    }
    const std::string leftPath = argv[1], rightPath = argv[2];
    std::string outDirStr = "cikti_stereo", gtPath;
    int maxDisp = 64, block = 9, bmBlock = 15, sgbmBlock = 5, ref = 1;
    double gtDiv = 1.0, gtMul = 1.0;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--outdir") outDirStr = next();
        else if (a == "--maxdisp") maxDisp = std::stoi(next());
        else if (a == "--block") block = std::stoi(next());
        else if (a == "--bmblock") bmBlock = std::stoi(next());
        else if (a == "--sgbmblock") sgbmBlock = std::stoi(next());
        else if (a == "--ref") ref = std::stoi(next());
        else if (a == "--gt") gtPath = next();
        else if (a == "--gtdiv") gtDiv = std::stod(next());
        else if (a == "--gtmul") gtMul = std::stod(next());
    }
    if (maxDisp % 16 != 0) {
        std::cerr << "Hata: --maxdisp 16'nin kati olmali (StereoBM/SGBM gerektirir)\n";
        return 1;
    }
    const fsys::path outDir = outDirStr;
    fsys::create_directories(outDir);

    cv::Mat imgA = cv::imread(leftPath, cv::IMREAD_GRAYSCALE), imgB = cv::imread(rightPath, cv::IMREAD_GRAYSCALE);
    if (imgA.empty() || imgB.empty() || imgA.size() != imgB.size()) {
        std::cerr << "Hata: resimler okunamadi ya da boyutlari farkli\n";
        return 1;
    }
    cv::Mat L = imgA, R = imgB;  // L: sol, R: sag (ref = 1)
    if (ref == 3) {              // referans 3. resim: resimler yatay cevrilip rolleri degistirilir
        L = flipH(imgB);
        R = flipH(imgA);
    }
    auto back = [&](const cv::Mat& d) { return ref == 3 ? flipH(d) : d; };  // sonucu referans geometrisine getir
    std::cout << "Resim: " << imgA.cols << "x" << imgA.rows << ", sol = " << (ref == 3 ? "3. resim (referans)" : "1. resim (referans)") << ", maxDisp " << maxDisp << ", kendi blok " << block << "x" << block << ", StereoBM blok " << bmBlock
              << ", StereoSGBM blok " << sgbmBlock << "\n";
    cv::imwrite((outDir / "referans.png").string(), back(L));

    // gercek fark haritasi (istege bagli)
    cv::Mat gt;
    if (!gtPath.empty()) {
        cv::Mat g8 = cv::imread(gtPath, cv::IMREAD_UNCHANGED);
        if (g8.empty() || g8.size() != imgA.size()) std::cout << "Uyari: gercek fark haritasi okunamadi ya da boyutu farkli, atlandi\n";
        else {
            g8.convertTo(gt, CV_32F, gtMul / gtDiv);
            double mn, mx;
            cv::minMaxLoc(gt, &mn, &mx);
            std::cout << "Gercek fark haritasi: " << gtPath << " (ham deger x " << gtMul / gtDiv << "; aralik " << mn << " - " << mx << ")\n";
        }
    }

    // ================= Bolum 1: OpenCV StereoBM ve StereoSGBM =================
    std::vector<Res> results;
    {
        cv::Ptr<cv::StereoBM> bm = cv::StereoBM::create(maxDisp, bmBlock);
        const int cn = 1;
        cv::Ptr<cv::StereoSGBM> sgbm = cv::StereoSGBM::create(0, maxDisp, sgbmBlock, 8 * cn * sgbmBlock * sgbmBlock, 32 * cn * sgbmBlock * sgbmBlock, 1, 63, 10, 100, 2, cv::StereoSGBM::MODE_SGBM_3WAY);
        for (int k = 0; k < 2; ++k) {
            cv::Mat d16;
            double best = 1e18;
            for (int rep = 0; rep < 5; ++rep) {  // en kucuk sure (5 calistirma)
                const auto t0 = Clock::now();
                if (k == 0) bm->compute(L, R, d16);
                else sgbm->compute(L, R, d16);
                best = std::min(best, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            Res r;
            r.name = k == 0 ? "OpenCV StereoBM" : "OpenCV StereoSGBM";
            r.d = back(toFloat(d16, 16.0));
            r.ms = best;
            results.push_back(r);
        }
    }
    const int sgbmIdx = 1;

    // ================= Bolum 2 ve 3: kendi blok eslestirme, SAD / SSD / ZNCC (fonksiyon gostericili) =================
    struct Cost {
        const char* name;
        BlockCostFn fn;
    };
    const Cost costs[] = {{"SAD", costSAD}, {"SSD", costSSD}, {"ZNCC", costZNCC}};
    std::vector<double> flatPct;
    for (const Cost& c : costs) {
        double ms = 0.0;
        g_znccFlat = 0;
        const cv::Mat d = blockMatch(L, R, maxDisp, block, c.fn, ms);
        Res r;
        r.name = std::string("Kendi blok esleme, ") + c.name;
        r.d = back(d);
        r.ms = ms;
        results.push_back(r);
        if (c.fn == costZNCC) flatPct.push_back(g_evals ? 100.0 * g_znccFlat / g_evals : 0.0);
    }

    // ---- ciktilar ve tablo ----
    std::cout << "\nFARK HARITALARI (referans geometrisinde; gecerli = fark hesaplanabilen piksel)\n";
    std::cout << "  " << std::left << std::setw(28) << "Yontem" << std::right << std::setw(11) << "gecerli %" << std::setw(11) << "min" << std::setw(8) << "max" << std::setw(9) << "ort." << std::setw(12) << "sure (ms)" << std::setw(16) << "SGBM ile uyum %";
    if (!gt.empty()) std::cout << std::setw(14) << "kotu piksel %" << std::setw(9) << "RMSE";
    std::cout << "\n";
    for (const Res& r : results) {
        const Stats s = statsOf(r.d);
        cv::Mat gray8;
        const cv::Mat color = colorize(r.d, maxDisp, &gray8);
        std::string base = r.name;
        for (char& ch : base)
            if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
        cv::imwrite((outDir / (base + "_renkli.png")).string(), color);
        cv::imwrite((outDir / (base + "_gri.png")).string(), gray8);
        std::cout << "  " << std::left << std::setw(28) << r.name << std::right << std::fixed << std::setprecision(1) << std::setw(11) << s.validPct << std::setw(11) << s.mn << std::setw(8) << s.mx << std::setw(9) << s.mean
                  << std::setw(12) << r.ms << std::setw(16) << agreement(r.d, results[sgbmIdx].d, 1.0);
        if (!gt.empty()) {
            long long n = 0, bad = 0;
            double se = 0;
            for (int y = 0; y < gt.rows; ++y)
                for (int x = 0; x < gt.cols; ++x) {
                    const float g = gt.at<float>(y, x), v = r.d.at<float>(y, x);
                    if (g <= 0.0f || v < 0.0f) continue;
                    ++n;
                    const double e = std::fabs(v - g);
                    if (e > 1.0) ++bad;
                    se += e * e;
                }
            std::cout << std::setw(14) << (n ? 100.0 * bad / n : 0.0) << std::setw(9) << std::setprecision(2) << (n ? std::sqrt(se / n) : 0.0);
        }
        std::cout << "\n";
    }
    std::cout << "  (SGBM ile uyum: iki haritanin ikisinde de gecerli pikselde |fark| <= 1 olanlarin orani; StereoSGBM referans alinmistir, gercek degildir)\n";
    if (!gt.empty()) {
        std::vector<double> ratios;
        for (int y = 0; y < gt.rows; ++y)
            for (int x = 0; x < gt.cols; ++x) {
                const float g = gt.at<float>(y, x), v = results[sgbmIdx].d.at<float>(y, x);
                if (g > 1.0f && v > 1.0f) ratios.push_back(v / g);
            }
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            std::cout << "  Gercek fark haritasi ipucu: SGBM fark / gercek fark ortanca orani = " << std::setprecision(3) << ratios[ratios.size() / 2] << " (" << ratios.size() << " piksel). 1'e yakin degilse --gtmul/--gtdiv ayarini gozden gecir.\n";
        }
    }
    std::cout << "  ZNCC'de dokusuz (varyansi ~0) blok orani (tum maliyet hesaplari icinde): " << std::setprecision(2) << (flatPct.empty() ? 0.0 : flatPct[0]) << " %\n";

    // ================= Aydinlatma dayanikliligi: sag resme kazanc ve kayma =================
    std::cout << "\nAYDINLATMA DAYANIKLILIGI: sag resme 1.3 * I + 20 uygulanir (sol ayni); fark haritasi ne kadar degisir\n";
    std::cout << "  " << std::left << std::setw(28) << "Olcu" << std::right << std::setw(26) << "degisen piksel % (|fark| > 1)" << std::setw(20) << "gecerli % (once/sonra)" << "\n";
    cv::Mat R2;
    R.convertTo(R2, CV_8U, 1.3, 20.0);
    for (int k = 0; k < 3; ++k) {
        double ms = 0.0;
        const cv::Mat d2 = back(blockMatch(L, R2, maxDisp, block, costs[k].fn, ms));
        const cv::Mat& d1 = results[2 + k].d;
        long long both = 0;
        const double agree = agreement(d1, d2, 1.0, &both);
        std::cout << "  " << std::left << std::setw(28) << costs[k].name << std::right << std::fixed << std::setprecision(1) << std::setw(26) << 100.0 - agree << std::setw(10) << statsOf(d1).validPct << " / " << statsOf(d2).validPct << "\n";
        std::string base = std::string("dayaniklilik_") + costs[k].name;
        cv::imwrite((outDir / (base + "_renkli.png")).string(), colorize(d2, maxDisp));
    }
    std::cout << "\nKaydedilenler (" << outDir.string() << "): her yontem icin *_renkli.png (JET: mavi = kucuk fark = uzak, kirmizi = buyuk fark = yakin, siyah = gecersiz) ve *_gri.png, referans.png, dayaniklilik_*.png\n";
    return 0;
}
