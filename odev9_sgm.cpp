// Ödev 9 (devam): 4. Kendi SGM (Semi-Global Matching) gerçeklemesi ve smoothness (P1, P2) parametresinin etkisi.
//                 Ev ödevi: kenar tabanlı SEYREK (sparse) stereo ile YOĞUN (dense) yöntemlerin hız/doğruluk karşılaştırması.
//
// Çekirdek algoritmalar (SGM, blok eşleştirme, ölçüm) sgm_cekirdek.hpp içindedir; burada resim okuma/yazma, Canny kenarları,
// OpenCV StereoSGBM ile karşılaştırma ve tablolar vardır.
//
// Kullanım: ./sgm.exe sol.ppm sag.ppm [--outdir cikti_sgm] [--maxdisp 64] [--cw 5] [--p1 8] [--p2 32] [--dirs 8] [--ref 1|3]
//                     [--gt gercek.pgm --gtdiv 16 --gtmul 2] [--block 9] [--canny1 50 --canny2 150] [--uniq 0.1]
//   cw   : maliyet penceresi (cw x cw); p1, p2: SGM ceza terimleri (piksel başına ortalama mutlak fark biriminde)
//   block: seyrek/yoğun blok eşleştirme penceresi; uniq: seyrek eşleştirmede belirsizlik eşiği
// Derleme:  g++ -O2 odev9_sgm.cpp -o sgm.exe -std=c++17 $(pkg-config --cflags --libs opencv5)

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/calib3d.hpp>)
#include <opencv2/calib3d.hpp>
#endif

#include <chrono>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "sgm_cekirdek.hpp"

namespace fsys = std::filesystem;
using Clock = std::chrono::steady_clock;
static double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// ---- cv::Mat <-> cekirdek turleri ----
static sgm::Gray toGray(const cv::Mat& m) {
    sgm::Gray g(m.cols, m.rows);
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x) g.a[static_cast<size_t>(y) * m.cols + x] = m.at<uchar>(y, x);
    return g;
}
static sgm::Disp fromMat32(const cv::Mat& m) {
    sgm::Disp d(m.cols, m.rows);
    for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x) d.a[static_cast<size_t>(y) * m.cols + x] = m.at<float>(y, x);
    return d;
}
static cv::Mat colorize(const sgm::Disp& d, double maxDisp) {  // JET: mavi = kucuk fark (uzak), kirmizi = buyuk fark (yakin), siyah = gecersiz
    cv::Mat g(d.h, d.w, CV_8UC1, cv::Scalar(0)), color;
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x) {
            const float v = d.at(x, y);
            g.at<uchar>(y, x) = v < 0.0f ? 0 : static_cast<uchar>(std::max(0.0, std::min(255.0, 255.0 * v / maxDisp)));
        }
    cv::applyColorMap(g, color, cv::COLORMAP_JET);
    for (int y = 0; y < d.h; ++y)
        for (int x = 0; x < d.w; ++x)
            if (d.at(x, y) < 0.0f) color.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, 0);
    return color;
}

struct Row {  // tablo satiri
    std::string name;
    sgm::Disp d;  // referans geometrisinde
    double ms = 0.0;
    long long computed = 0;  // hesaplanan piksel sayisi
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Kullanim: ./sgm sol.ppm sag.ppm [--outdir cikti_sgm] [--maxdisp 64] [--cw 5] [--p1 8] [--p2 32] [--dirs 8] [--ref 1|3] [--gt gercek.pgm --gtdiv S --gtmul M] [--block 9] [--canny1 50 --canny2 150] [--uniq 0.1]\n";
        return 1;
    }
    std::string outDirStr = "cikti_sgm", gtPath;
    int maxDisp = 64, cw = 5, dirs = 8, ref = 1, block = 9;
    double p1 = 8.0, p2 = 32.0, gtDiv = 1.0, gtMul = 1.0, c1 = 50.0, c2 = 150.0, uniq = 0.1;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--outdir") outDirStr = next();
        else if (a == "--maxdisp") maxDisp = std::stoi(next());
        else if (a == "--cw") cw = std::stoi(next());
        else if (a == "--p1") p1 = std::stod(next());
        else if (a == "--p2") p2 = std::stod(next());
        else if (a == "--dirs") dirs = std::stoi(next());
        else if (a == "--ref") ref = std::stoi(next());
        else if (a == "--gt") gtPath = next();
        else if (a == "--gtdiv") gtDiv = std::stod(next());
        else if (a == "--gtmul") gtMul = std::stod(next());
        else if (a == "--block") block = std::stoi(next());
        else if (a == "--canny1") c1 = std::stod(next());
        else if (a == "--canny2") c2 = std::stod(next());
        else if (a == "--uniq") uniq = std::stod(next());
    }
    if (maxDisp % 16 != 0) {
        std::cerr << "Hata: --maxdisp 16'nin kati olmali (OpenCV StereoSGBM gerektirir)\n";
        return 1;
    }
    const fsys::path outDir = outDirStr;
    fsys::create_directories(outDir);

    cv::Mat imgA = cv::imread(argv[1], cv::IMREAD_GRAYSCALE), imgB = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
    if (imgA.empty() || imgB.empty() || imgA.size() != imgB.size()) {
        std::cerr << "Hata: resimler okunamadi ya da boyutlari farkli\n";
        return 1;
    }
    cv::Mat Lm, Rm;  // (imgA'yi paylasmasinlar: cv::flip paylasilan belleğin uzerine yazardi)
    if (ref == 3) {  // referans 3. resim: yatay cevirip rolleri degistir (Odev 9'un ilk bolumundeki gibi)
        cv::flip(imgB, Lm, 1);
        cv::flip(imgA, Rm, 1);
    } else {
        Lm = imgA.clone();
        Rm = imgB.clone();
    }
    const int w = Lm.cols, h = Lm.rows;
    const sgm::Gray L = toGray(Lm), R = toGray(Rm);
    auto back = [&](const sgm::Disp& d) { return ref == 3 ? sgm::flipDisp(d) : d; };  // referans geometrisine
    std::cout << "Resim: " << w << "x" << h << ", referans = " << (ref == 3 ? "3. resim" : "1. resim") << ", maxDisp " << maxDisp << ", maliyet penceresi " << cw << "x" << cw << ", varsayilan P1 = " << p1 << ", P2 = " << p2 << ", yon sayisi " << dirs << "\n";

    sgm::Disp gt;
    bool haveGt = false;
    if (!gtPath.empty()) {
        cv::Mat g8 = cv::imread(gtPath, cv::IMREAD_UNCHANGED), g32;
        if (g8.empty() || g8.size() != imgA.size()) std::cout << "Uyari: gercek fark haritasi okunamadi ya da boyutu farkli, atlandi\n";
        else {
            g8.convertTo(g32, CV_32F, gtMul / gtDiv);
            gt = fromMat32(g32);
            haveGt = true;
        }
    }
    auto metricOf = [&](const sgm::Disp& d, const sgm::Mask& m) { return haveGt ? sgm::evaluate(d, gt, m) : sgm::Metric(); };
    cv::imwrite((outDir / "referans.png").string(), ref == 3 ? [&] { cv::Mat o; cv::flip(Lm, o, 1); return o; }() : Lm);

    // =============== A) OpenCV StereoSGBM (karsilastirma icin) ===============
    sgm::Disp cvSgbm;
    double cvMs = 1e18;
    {
        cv::Ptr<cv::StereoSGBM> s = cv::StereoSGBM::create(0, maxDisp, 5, 8 * 25, 32 * 25, 1, 63, 10, 100, 2, cv::StereoSGBM::MODE_SGBM_3WAY);
        cv::Mat d16, f(h, w, CV_32F);
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = Clock::now();
            s->compute(Lm, Rm, d16);
            cvMs = std::min(cvMs, msSince(t0));
        }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const float v = d16.at<short>(y, x) / 16.0f;
                f.at<float>(y, x) = v < 0.0f ? -1.0f : v;
            }
        cvSgbm = back(fromMat32(f));
    }

    // =============== B) Kendi SGM: maliyet hacmi bir kez, sonra P1/P2 ve yon sayisi taramasi ===============
    std::vector<float> C, S;
    auto t0 = Clock::now();
    sgm::buildCost(L, R, maxDisp, cw, C);
    const double costMs = msSince(t0);
    std::cout << "Maliyet hacmi (" << w << "x" << h << "x" << maxDisp << ") olusturma suresi: " << std::fixed << std::setprecision(1) << costMs << " ms\n";

    auto runSgm = [&](double P1, double P2, int nd, const std::string& name) {
        Row r;
        r.name = name;
        const auto t = Clock::now();
        sgm::aggregate(C, w, h, maxDisp, static_cast<float>(P1), static_cast<float>(P2), nd, S);
        r.d = back(sgm::decide(S, w, h, maxDisp, true, 1, true));
        r.ms = costMs + msSince(t);  // toplam sure = maliyet hacmi + toplama + karar
        r.computed = static_cast<long long>(w) * h;
        return r;
    };

    const sgm::Mask all;  // bos = tum pikseller
    auto printHead = [&](const char* title, int nameW) {
        std::cout << "\n" << title << "\n  " << std::left << std::setw(nameW) << "Yontem" << std::right << std::setw(10) << "gecerli %" << std::setw(12) << "sure (ms)";
        if (haveGt) std::cout << std::setw(14) << "kotu piksel %" << std::setw(9) << "RMSE";
        std::cout << std::setw(14) << "OpenCV uyum %" << "\n";
    };
    auto agreeWithCv = [&](const sgm::Disp& d) {
        long long both = 0, ok = 0;
        for (size_t i = 0; i < d.a.size(); ++i)
            if (d.a[i] >= 0.0f && cvSgbm.a[i] >= 0.0f) {
                ++both;
                if (std::fabs(d.a[i] - cvSgbm.a[i]) <= 1.0f) ++ok;
            }
        return both ? 100.0 * ok / both : 0.0;
    };
    auto printRow = [&](const Row& r, int nameW) {
        long long valid = 0;
        for (float v : r.d.a) valid += v >= 0.0f ? 1 : 0;
        std::cout << "  " << std::left << std::setw(nameW) << r.name << std::right << std::fixed << std::setprecision(1) << std::setw(10) << 100.0 * valid / static_cast<double>(r.d.a.size()) << std::setw(12) << r.ms;
        if (haveGt) {
            const sgm::Metric m = metricOf(r.d, all);
            std::cout << std::setw(14) << m.badPct() << std::setw(9) << std::setprecision(2) << m.rmse;
        }
        std::cout << std::setw(14) << std::setprecision(1) << agreeWithCv(r.d) << "\n";
    };
    auto save = [&](const Row& r, const std::string& file) { cv::imwrite((outDir / file).string(), colorize(r.d, maxDisp)); };

    // B1) OpenCV ile kendi SGM'in karsilastirmasi
    Row own = runSgm(p1, p2, dirs, "Kendi SGM (P1=" + std::to_string(static_cast<int>(p1)) + ", P2=" + std::to_string(static_cast<int>(p2)) + ", " + std::to_string(dirs) + " yon)");
    Row cvRow;
    cvRow.name = "OpenCV StereoSGBM";
    cvRow.d = cvSgbm;
    cvRow.ms = cvMs;
    printHead("1) KENDI SGM ve OPENCV StereoSGBM (referans geometrisinde; kotu piksel = |hata| > 1, yalnizca gecerli pikseller)", 40);
    printRow(cvRow, 40);
    printRow(own, 40);
    save(own, "sgm_kendi_renkli.png");
    save(cvRow, "sgm_opencv_renkli.png");
    std::cout << "  (Kendi SGM'de sol-sag tutarlilik kontrolu ve alt-piksel acik; bos kalan pikseller kontrolu gecemeyenlerdir. Sure: maliyet hacmi + toplama + karar.)\n";

    // B2) smoothness (P1, P2) taramasi
    {
        const double sweep[][2] = {{0, 0}, {8, 8}, {8, 32}, {8, 128}, {40, 160}, {100, 400}};
        printHead("2) SMOOTHNESS PARAMETRESI TARAMASI (maliyet hacmi ayni, 8 yon; P1 = komsuda 1 farki cezasi, P2 = buyuk ziplama cezasi)", 40);
        for (const auto& s : sweep) {
            Row r = runSgm(s[0], s[1], 8, "P1 = " + std::to_string(static_cast<int>(s[0])) + ", P2 = " + std::to_string(static_cast<int>(s[1])));
            printRow(r, 40);
            save(r, "sgm_P1_" + std::to_string(static_cast<int>(s[0])) + "_P2_" + std::to_string(static_cast<int>(s[1])) + ".png");
        }
        printHead("3) YON SAYISI (P1, P2 sabit; 1 yon = sadece soldan saga yol)", 40);
        for (int nd : {1, 2, 4, 8}) {
            Row r = runSgm(p1, p2, nd, std::to_string(nd) + " yon");
            printRow(r, 40);
            save(r, "sgm_yon_" + std::to_string(nd) + ".png");
        }
    }

    // =============== C) Seyrek (kenar) stereo ve yogun yontemlerle karsilastirma ===============
    cv::Mat edges;
    cv::Canny(Lm, edges, c1, c2);
    sgm::Mask maskLm(static_cast<size_t>(w) * h, 0);  // Canny'nin ciktisi (islem geometrisinde)
    long long edgeN = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            if (edges.at<uchar>(y, x)) {
                maskLm[static_cast<size_t>(y) * w + x] = 1;
                ++edgeN;
            }
    const int half = block / 2;
    std::cout << "\n4) SEYREK (SPARSE) STEREO: Canny(" << c1 << ", " << c2 << ") kenar pikseli: " << edgeN << " (" << std::fixed << std::setprecision(1) << 100.0 * edgeN / (static_cast<double>(w) * h) << " % resim), blok " << block << "x" << block << ", belirsizlik esigi " << uniq << "\n";
    const sgm::Mask maskRef = ref == 3 ? sgm::flipMask(maskLm, w, h) : maskLm;  // degerlendirme referans geometrisinde
    cv::Mat edgeShow = edges;
    cv::imwrite((outDir / "kenarlar.png").string(), edgeShow);

    std::vector<Row> rows;
    auto sparseRun = [&](const std::string& name, const sgm::Mask& m, sgm::CostFn fn, double u) {
        Row r;
        r.name = name;
        double best = 1e18;
        sgm::Disp d;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t = Clock::now();
            d = sgm::blockMatch(L, R, m, maxDisp, half, fn, u, &r.computed);
            best = std::min(best, msSince(t));
        }
        r.d = back(d);
        r.ms = best;
        return r;
    };
    // yogun yontemler (kenar piksellerinde de olculur)
    Row ownCopy = own;
    rows.push_back(cvRow);
    rows.push_back(ownCopy);
    rows.push_back(sparseRun("Yogun blok esleme, SAD (kendi)", sgm::Mask(), sgm::costSAD, 0.0));
    rows.push_back(sparseRun("SEYREK blok esleme, SAD", maskLm, sgm::costSAD, 0.0));
    rows.push_back(sparseRun("SEYREK blok esleme, SAD + belirsizlik", maskLm, sgm::costSAD, uniq));
    rows.push_back(sparseRun("SEYREK blok esleme, ZNCC", maskLm, sgm::costZNCC, 0.0));
    rows.push_back(sparseRun("SEYREK blok esleme, ZNCC + belirsizlik", maskLm, sgm::costZNCC, uniq));
    std::cout << "  " << std::left << std::setw(40) << "Yontem" << std::right << std::setw(14) << "hesaplanan %" << std::setw(12) << "sure (ms)" << std::setw(18) << "ms / 1000 piksel";
    if (haveGt) std::cout << std::setw(16) << "kenarda gecerli" << std::setw(14) << "kotu piksel %" << std::setw(9) << "RMSE";
    std::cout << "\n";
    for (const Row& r : rows) {
        std::cout << "  " << std::left << std::setw(40) << r.name << std::right << std::fixed << std::setprecision(1) << std::setw(14) << 100.0 * r.computed / (static_cast<double>(w) * h) << std::setw(12) << r.ms << std::setw(18) << std::setprecision(3)
                  << (r.computed ? r.ms / (r.computed / 1000.0) : 0.0);
        if (haveGt) {
            const sgm::Metric m = metricOf(r.d, maskRef);
            std::cout << std::setw(16) << std::setprecision(1) << m.validPct() << std::setw(14) << m.badPct() << std::setw(9) << std::setprecision(2) << m.rmse;
        }
        std::cout << "\n";
        if (r.name.rfind("SEYREK", 0) == 0) {
            cv::Mat col = colorize(r.d, maxDisp), dil;
            cv::dilate(col, dil, cv::Mat::ones(3, 3, CV_8U));  // tek piksellik noktalar gorunsun diye
            std::string f = r.name;
            for (char& ch : f)
                if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
            cv::imwrite((outDir / (f + ".png")).string(), dil);
        }
    }
    std::cout << "  (Kenar piksellerinde olcum: ayni piksel kumesi icin tum yontemler karsilastirilir; 'kenarda gecerli' = kenarda gercek farki olan piksellerin kacinda fark uretildi.\n"
                 "   Seyrek yontem kenar disindaki piksellere fark uretmez; yogun yontem tum resme uretir. 'hesaplanan %' = maliyet dongusune giren piksel orani.)\n";
    std::cout << "\nKaydedilenler (" << outDir.string() << "): referans.png, kenarlar.png, sgm_*.png (JET: mavi uzak, kirmizi yakin, siyah gecersiz), SEYREK_*.png\n";
    return 0;
}
