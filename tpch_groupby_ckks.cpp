#include "openfhe.h"
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace lbcrypto;

struct AttributeSpec {
    std::size_t numCategories;
};

std::size_t ComputeBatchSize(std::size_t rows) {
    std::size_t batch = 1;
    while (batch < rows) {
        batch <<= 1;
    }
    return batch;
}

Ciphertext<DCRTPoly> EvalSumSlots(const CryptoContext<DCRTPoly>& cc,
                                  Ciphertext<DCRTPoly> ct, std::size_t nSlots) {
    for (std::size_t step = 1; step < nSlots; step <<= 1) {
        auto rotated = cc->EvalRotate(ct, static_cast<int32_t>(step));
        ct = cc->EvalAdd(ct, rotated);
    }
    return ct;
}

std::vector<Ciphertext<DCRTPoly>> DP_Gating(const CryptoContext<DCRTPoly>& cc,
                                            const Ciphertext<DCRTPoly>& ctS,
                                            const std::vector<Ciphertext<DCRTPoly>>& ctBits,
                                            int kBits, const Ciphertext<DCRTPoly>& ctZero) {
    if (kBits == 0) {
        return {ctS};
    }
    std::size_t numGroups = 1ull << kBits;
    std::vector<Ciphertext<DCRTPoly>> ctBuckets(numGroups);
    ctBuckets[0] = ctS;
    for (std::size_t b = 1; b < numGroups; ++b) {
        ctBuckets[b] = ctZero;
    }
    for (int bit = 0; bit < kBits; ++bit) {
        std::size_t offset = 1ull << bit;
        const auto& bitCt = ctBits[bit];
        for (std::size_t bucket = 0; bucket < offset; ++bucket) {
            auto takeOne = cc->EvalMult(ctBuckets[bucket], bitCt);
            auto takeZero = cc->EvalSub(ctBuckets[bucket], takeOne);
            ctBuckets[bucket] = takeZero;
            ctBuckets[bucket + offset] = cc->EvalAdd(ctBuckets[bucket + offset], takeOne);
        }
    }
    return ctBuckets;
}

Ciphertext<DCRTPoly> BuildChebyshevPredicate(const CryptoContext<DCRTPoly>& cc,
                                             const Ciphertext<DCRTPoly>& ctValues,
                                             double minVal, double maxVal, double threshold,
                                             uint32_t degree) {
    auto indicator = [threshold](double x) {
        return (x <= threshold) ? 1.0 : 0.0;
    };
    return cc->EvalChebyshevFunction(indicator, ctValues, minVal, maxVal, degree);
}

struct MeasureResults {
    std::vector<double> sumQty;
    std::vector<double> sumBasePrice;
    std::vector<double> sumDiscPrice;
    std::vector<double> sumCharge;
    std::vector<double> countOrder;
};

struct MeasurementError {
    double sumQty = 0.0;
    double sumBasePrice = 0.0;
    double sumDiscPrice = 0.0;
    double sumCharge = 0.0;
    double countOrder = 0.0;
};

struct BenchmarkResult {
    std::size_t rows;
    double elapsedMs;
    MeasureResults measures;
    MeasureResults plainMeasures;
    MeasurementError errors;
};

double MaxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
    double maxErr = 0.0;
    std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        maxErr = std::max(maxErr, std::fabs(a[i] - b[i]));
    }
    return maxErr;
}

MeasurementError ComputeMeasurementErrors(const MeasureResults& approx,
                                          const MeasureResults& plain) {
    MeasurementError err;
    err.sumQty = MaxAbsDiff(approx.sumQty, plain.sumQty);
    err.sumBasePrice = MaxAbsDiff(approx.sumBasePrice, plain.sumBasePrice);
    err.sumDiscPrice = MaxAbsDiff(approx.sumDiscPrice, plain.sumDiscPrice);
    err.sumCharge = MaxAbsDiff(approx.sumCharge, plain.sumCharge);
    err.countOrder = MaxAbsDiff(approx.countOrder, plain.countOrder);
    return err;
}

MeasureResults ComputePlainMeasures(const std::vector<double>& quantity,
                                    const std::vector<double>& extendedPrice,
                                    const std::vector<double>& discount,
                                    const std::vector<double>& tax,
                                    const std::vector<double>& shipDate,
                                    const std::vector<double>& returnFlag,
                                    const std::vector<double>& lineStatus,
                                    std::size_t rows, double thresholdDays) {
    MeasureResults res;
    constexpr std::size_t numGroups = 4;
    res.sumQty.assign(numGroups, 0.0);
    res.sumBasePrice.assign(numGroups, 0.0);
    res.sumDiscPrice.assign(numGroups, 0.0);
    res.sumCharge.assign(numGroups, 0.0);
    res.countOrder.assign(numGroups, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        if (shipDate[i] > thresholdDays) {
            continue;
        }
        int flagBit = returnFlag[i] > 0.5 ? 1 : 0;
        int statusBit = lineStatus[i] > 0.5 ? 1 : 0;
        std::size_t bucket = static_cast<std::size_t>(flagBit | (statusBit << 1));
        res.sumQty[bucket] += quantity[i];
        res.sumBasePrice[bucket] += extendedPrice[i];
        double discMult = (1.0 - discount[i]);
        res.sumDiscPrice[bucket] += extendedPrice[i] * discMult;
        res.sumCharge[bucket] += extendedPrice[i] * discMult * (1.0 + tax[i]);
        res.countOrder[bucket] += 1.0;
    }
    return res;
}

MeasureResults DecryptGroupSums(const CryptoContext<DCRTPoly>& cc, const PrivateKey<DCRTPoly>& sk,
                                const std::vector<std::vector<Ciphertext<DCRTPoly>>>& grouped,
                                std::size_t rows, std::size_t numGroups) {
    MeasureResults res;
    auto decryptSums = [&](const std::vector<Ciphertext<DCRTPoly>>& vec) {
        std::vector<double> output(numGroups, 0.0);
        for (std::size_t g = 0; g < numGroups; ++g) {
            Plaintext pt;
            cc->Decrypt(sk, vec[g], &pt);
            pt->SetLength(1);
            output[g] = pt->GetRealPackedValue()[0];
        }
        return output;
    };
    res.sumQty = decryptSums(grouped[0]);
    res.sumBasePrice = decryptSums(grouped[1]);
    res.sumDiscPrice = decryptSums(grouped[2]);
    res.sumCharge = decryptSums(grouped[3]);
    res.countOrder = decryptSums(grouped[4]);
    return res;
}

BenchmarkResult RunTpchGroupBy(std::size_t rows) {
    BenchmarkResult result;
    result.rows = rows;
    std::size_t numSlots = ComputeBatchSize(rows);

    std::mt19937_64 rng(1337);
    std::uniform_real_distribution<double> qtyDist(1.0, 50.0);
    std::uniform_real_distribution<double> priceDist(100.0, 1000.0);
    std::uniform_real_distribution<double> discDist(0.0, 0.1);
    std::uniform_real_distribution<double> taxDist(0.0, 0.1);
    std::uniform_real_distribution<double> shipDist(0.0, 365.0);
    std::bernoulli_distribution flagDist(0.5);

    std::vector<double> quantity(numSlots, 0.0);
    std::vector<double> extendedPrice(numSlots, 0.0);
    std::vector<double> discount(numSlots, 0.0);
    std::vector<double> tax(numSlots, 0.0);
    std::vector<double> shipDate(numSlots, 0.0);
    std::vector<double> returnFlag(numSlots, 0.0);
    std::vector<double> lineStatus(numSlots, 0.0);

    for (std::size_t i = 0; i < rows; ++i) {
        quantity[i] = qtyDist(rng);
        extendedPrice[i] = priceDist(rng);
        discount[i] = discDist(rng);
        tax[i] = taxDist(rng);
        shipDate[i] = shipDist(rng);
        returnFlag[i] = flagDist(rng) ? 1.0 : 0.0;
        lineStatus[i] = flagDist(rng) ? 1.0 : 0.0;
    }

    CCParams<CryptoContextCKKSRNS> params;
    params.SetMultiplicativeDepth(12);
    params.SetScalingModSize(60);
    params.SetBatchSize(numSlots);

    auto cc = GenCryptoContext(params);
    cc->Enable(PKESchemeFeature::PKE);
    cc->Enable(PKESchemeFeature::KEYSWITCH);
    cc->Enable(PKESchemeFeature::LEVELEDSHE);

    auto keyPair = cc->KeyGen();
    cc->EvalMultKeyGen(keyPair.secretKey);
    std::vector<int32_t> rotationIndices;
    for (std::size_t step = 1; step < rows; step <<= 1) {
        rotationIndices.push_back(static_cast<int32_t>(step));
        rotationIndices.push_back(-static_cast<int32_t>(step));
    }
    cc->EvalRotateKeyGen(keyPair.secretKey, rotationIndices);

    auto encryptColumn = [&](const std::vector<double>& data) {
        auto pt = cc->MakeCKKSPackedPlaintext(data);
        return cc->Encrypt(keyPair.publicKey, pt);
    };

    auto ctQuantity = encryptColumn(quantity);
    auto ctExtendedPrice = encryptColumn(extendedPrice);
    auto ctDiscount = encryptColumn(discount);
    auto ctTax = encryptColumn(tax);
    auto ctShipDate = encryptColumn(shipDate);
    auto ctReturnFlag = encryptColumn(returnFlag);
    auto ctLineStatus = encryptColumn(lineStatus);
    std::vector<double> onesVec(numSlots, 1.0);
    auto ctOnes = encryptColumn(onesVec);

    auto start = std::chrono::high_resolution_clock::now();

    double thresholdDays = 365.0 - 93.0;
    result.plainMeasures = ComputePlainMeasures(quantity, extendedPrice, discount, tax, shipDate,
                                                returnFlag, lineStatus, rows, thresholdDays);

    auto ctPredicate = BuildChebyshevPredicate(cc, ctShipDate, 0.0, 365.0, thresholdDays, 15);

    auto ctMaskQty = cc->EvalMult(ctQuantity, ctPredicate);
    auto ctMaskExtPrice = cc->EvalMult(ctExtendedPrice, ctPredicate);
    auto ctOneMinusDiscount = cc->EvalSub(ctOnes, ctDiscount);
    auto ctDiscPrice = cc->EvalMult(ctExtendedPrice, ctOneMinusDiscount);
    ctDiscPrice = cc->EvalMult(ctDiscPrice, ctPredicate);
    auto ctOnePlusTax = cc->EvalAdd(ctTax, ctOnes);
    auto ctCharge = cc->EvalMult(ctExtendedPrice, ctOneMinusDiscount);
    ctCharge = cc->EvalMult(ctCharge, ctOnePlusTax);
    ctCharge = cc->EvalMult(ctCharge, ctPredicate);
    auto ctCount = ctPredicate;

    std::vector<std::vector<double>> bitVectors(2, std::vector<double>(numSlots, 0.0));
    for (std::size_t i = 0; i < rows; ++i) {
        bitVectors[0][i] = returnFlag[i];
        bitVectors[1][i] = lineStatus[i];
    }
    auto ctBit0 = encryptColumn(bitVectors[0]);
    auto ctBit1 = encryptColumn(bitVectors[1]);
    std::vector<Ciphertext<DCRTPoly>> ctBits = {ctBit0, ctBit1};

    std::vector<double> zeros(numSlots, 0.0);
    auto ctZero = encryptColumn(zeros);

    auto groupQty = DP_Gating(cc, ctMaskQty, ctBits, 2, ctZero);
    auto groupBasePrice = DP_Gating(cc, ctMaskExtPrice, ctBits, 2, ctZero);
    auto groupDiscPrice = DP_Gating(cc, ctDiscPrice, ctBits, 2, ctZero);
    auto groupCharge = DP_Gating(cc, ctCharge, ctBits, 2, ctZero);
    auto groupCount = DP_Gating(cc, ctCount, ctBits, 2, ctZero);

    for (auto* vec : {&groupQty, &groupBasePrice, &groupDiscPrice, &groupCharge, &groupCount}) {
        for (auto& ct : *vec) {
            ct = EvalSumSlots(cc, ct, rows);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    result.elapsedMs =
        static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());

    std::vector<std::vector<Ciphertext<DCRTPoly>>> grouped = {groupQty, groupBasePrice,
                                                              groupDiscPrice, groupCharge, groupCount};
    result.measures = DecryptGroupSums(cc, keyPair.secretKey, grouped, rows, 4);
    result.errors = ComputeMeasurementErrors(result.measures, result.plainMeasures);

    return result;
}

int main() {
    std::vector<std::size_t> rowCounts = {1024, 2048, 4096, 8192};
    for (auto rows : rowCounts) {
        auto res = RunTpchGroupBy(rows);
        std::cout << "Rows=" << res.rows << ", time_ms=" << res.elapsedMs << std::endl;
        for (std::size_t g = 0; g < res.measures.sumQty.size(); ++g) {
            std::cout << "  Group " << g << ": sum_qty=" << res.measures.sumQty[g]
                      << ", sum_base_price=" << res.measures.sumBasePrice[g]
                      << ", sum_disc_price=" << res.measures.sumDiscPrice[g]
                      << ", sum_charge=" << res.measures.sumCharge[g]
                      << ", count=" << res.measures.countOrder[g] << std::endl;
        }
        std::cout << "  Max errors: "
                  << "sum_qty=" << res.errors.sumQty << ", "
                  << "sum_base_price=" << res.errors.sumBasePrice << ", "
                  << "sum_disc_price=" << res.errors.sumDiscPrice << ", "
                  << "sum_charge=" << res.errors.sumCharge << ", "
                  << "count=" << res.errors.countOrder << std::endl;
    }
    return 0;
}
