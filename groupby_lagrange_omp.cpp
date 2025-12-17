#include "openfhe.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lbcrypto;

struct AttributeSpec {
    std::size_t numCategories;
};

using MatrixD = Eigen::MatrixXd;

// Compute the CKKS batch size (power of two) that can store numRows slots.
std::size_t ComputeBatchSize(std::size_t numRows) {
    std::size_t batch = 1;
    while (batch < numRows) {
        batch <<= 1;
    }
    return std::max<std::size_t>(batch, 8);
}

std::vector<std::vector<int>> EnumerateDomainTuples(const std::vector<AttributeSpec>& attrs) {
    const std::size_t n = attrs.size();
    std::size_t M = 1;
    for (const auto& attr : attrs) {
        M *= attr.numCategories;
    }
    std::vector<std::vector<int>> tuples(M, std::vector<int>(n, 0));
    for (std::size_t t = 0; t < M; ++t) {
        std::size_t value = t;
        for (std::size_t i = 0; i < n; ++i) {
            auto k = attrs[i].numCategories;
            tuples[t][i] = static_cast<int>(value % k);
            value /= k;
        }
    }
    return tuples;
}

std::vector<std::vector<int>> EnumerateExponentTuples(const std::vector<AttributeSpec>& attrs) {
    return EnumerateDomainTuples(attrs);
}

MatrixD BuildBasisMatrix(const std::vector<AttributeSpec>& attrs,
                         const std::vector<std::vector<int>>& domainTuples,
                         const std::vector<std::vector<int>>& exponentTuples) {
    const std::size_t M = domainTuples.size();
    MatrixD B(M, M);
    for (std::size_t t = 0; t < M; ++t) {
        for (std::size_t j = 0; j < M; ++j) {
            double value = 1.0;
            for (std::size_t i = 0; i < attrs.size(); ++i) {
                const int x = domainTuples[t][i];
                const int e = exponentTuples[j][i];
                if (e == 0) {
                    continue;
                }
                value *= std::pow(static_cast<double>(x), e);
            }
            B(static_cast<Eigen::Index>(t), static_cast<Eigen::Index>(j)) = value;
        }
    }
    return B;
}

MatrixD InvertBasisMatrix(const MatrixD& B) {
    return B.inverse();
}

std::vector<std::vector<double>> ExtractAlphaColumns(const MatrixD& Binv) {
    const std::size_t M = static_cast<std::size_t>(Binv.cols());
    std::vector<std::vector<double>> alphas(M, std::vector<double>(M, 0.0));
    for (std::size_t t = 0; t < M; ++t) {
        for (std::size_t j = 0; j < M; ++j) {
            alphas[t][j] = Binv(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(t));
        }
    }
    return alphas;
}

Ciphertext<DCRTPoly> FastPower(CryptoContext<DCRTPoly> cc, const Ciphertext<DCRTPoly>& base, int exp,
                               const Ciphertext<DCRTPoly>& ctOne) {
    if (exp == 0) {
        return ctOne;
    }
    if (exp == 1) {
        return base;
    }
    if (exp == 2) {
        auto sq = cc->EvalMult(base, base);
        return cc->Relinearize(sq);
    }
    if ((exp & 1) == 0) {
        auto half = FastPower(cc, base, exp / 2, ctOne);
        auto prod = cc->EvalMult(half, half);
        return cc->Relinearize(prod);
    }
    auto minusOne = FastPower(cc, base, exp - 1, ctOne);
    auto prod = cc->EvalMult(base, minusOne);
    return cc->Relinearize(prod);
}

Ciphertext<DCRTPoly> MultiplyCiphertextsBalanced(
    CryptoContext<DCRTPoly> cc, const std::vector<Ciphertext<DCRTPoly>>& factors,
    const Ciphertext<DCRTPoly>& ctOne);

Ciphertext<DCRTPoly> SquareCiphertext(CryptoContext<DCRTPoly> cc, const Ciphertext<DCRTPoly>& ct) {
    auto sq = cc->EvalMult(ct, ct);
    return cc->Relinearize(sq);
}

std::vector<std::vector<Ciphertext<DCRTPoly>>> PrecomputeAttributePowers(
    CryptoContext<DCRTPoly> cc, const std::vector<AttributeSpec>& attrs,
    const std::vector<Ciphertext<DCRTPoly>>& ctAttrs, const Ciphertext<DCRTPoly>& ctOne) {
    const std::size_t n = attrs.size();
    std::vector<std::vector<Ciphertext<DCRTPoly>>> attrPows(n);
#pragma omp parallel for schedule(dynamic)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        std::size_t maxExp = attrs[i].numCategories;
        attrPows[i].resize(maxExp);
        attrPows[i][0] = ctOne;
        if (maxExp <= 1) {
            continue;
        }
        attrPows[i][1] = ctAttrs[i];
        std::size_t highestExp = attrs[i].numCategories - 1;
        std::vector<Ciphertext<DCRTPoly>> pow2;
        pow2.push_back(ctAttrs[i]);
        std::size_t currentExp = 1;
        while ((currentExp << 1) <= highestExp) {
            pow2.push_back(SquareCiphertext(cc, pow2.back()));
            currentExp <<= 1;
        }
        for (std::size_t e = 2; e <= highestExp; ++e) {
            std::vector<Ciphertext<DCRTPoly>> factors;
            std::size_t mask = e;
            std::size_t bit = 0;
            while (mask > 0) {
                if (mask & 1) {
                    factors.push_back(pow2[bit]);
                }
                mask >>= 1;
                ++bit;
            }
            attrPows[i][e] = MultiplyCiphertextsBalanced(cc, factors, ctOne);
        }
    }
    return attrPows;
}

Ciphertext<DCRTPoly> MultiplyCiphertextsBalanced(CryptoContext<DCRTPoly> cc,
                                                 const std::vector<Ciphertext<DCRTPoly>>& factors,
                                                 const Ciphertext<DCRTPoly>& ctOne) {
    if (factors.empty()) {
        return ctOne;
    }
    if (factors.size() == 1) {
        return factors.front();
    }
    std::vector<Ciphertext<DCRTPoly>> current = factors;
    while (current.size() > 1) {
        std::vector<Ciphertext<DCRTPoly>> next;
        next.reserve((current.size() + 1) / 2);
        for (std::size_t i = 0; i < current.size(); i += 2) {
            if (i + 1 < current.size()) {
                auto prod = cc->EvalMult(current[i], current[i + 1]);
                prod = cc->Relinearize(prod);
                next.push_back(prod);
            } else {
                next.push_back(current[i]);
            }
        }
        current = std::move(next);
    }
    return current.front();
}

std::vector<Ciphertext<DCRTPoly>> BuildBasisCiphertexts(
    CryptoContext<DCRTPoly> cc, const std::vector<AttributeSpec>& attrs,
    const std::vector<std::vector<int>>& exponentTuples,
    const std::vector<std::vector<Ciphertext<DCRTPoly>>>& attrPows,
    const Ciphertext<DCRTPoly>& ctOne) {
    const std::size_t M = exponentTuples.size();
    std::vector<Ciphertext<DCRTPoly>> basis(M);
#pragma omp parallel for schedule(static)
    for (std::int64_t j = 0; j < static_cast<std::int64_t>(M); ++j) {
        std::vector<Ciphertext<DCRTPoly>> factors;
        factors.reserve(attrs.size());
        for (std::size_t i = 0; i < attrs.size(); ++i) {
            int e = exponentTuples[j][i];
            if (e == 0) {
                continue;
            }
            factors.push_back(attrPows[i][static_cast<std::size_t>(e)]);
        }
        auto ct = MultiplyCiphertextsBalanced(cc, factors, ctOne);
        basis[j] = ct;
    }
    return basis;
}

Ciphertext<DCRTPoly> BuildIndicatorForGroup(CryptoContext<DCRTPoly> cc,
                                            const std::vector<Ciphertext<DCRTPoly>>& ctBasis,
                                            const std::vector<double>& alpha_t) {
    Ciphertext<DCRTPoly> accumulator;
    const double epsilon = 1e-12;
    for (std::size_t j = 0; j < ctBasis.size(); ++j) {
        double coeff = alpha_t[j];
        if (std::abs(coeff) < epsilon) {
            continue;
        }
        auto scaled = cc->EvalMult(ctBasis[j], coeff);
        if (!accumulator) {
            accumulator = scaled;
        } else {
            accumulator = cc->EvalAdd(accumulator, scaled);
        }
    }
    return accumulator;
}

std::vector<Ciphertext<DCRTPoly>> BuildAllIndicators(
    CryptoContext<DCRTPoly> cc, const std::vector<Ciphertext<DCRTPoly>>& ctBasis,
    const std::vector<std::vector<double>>& alphas) {
    const std::size_t M = alphas.size();
    std::vector<Ciphertext<DCRTPoly>> indicators(M);
#pragma omp parallel for schedule(dynamic)
    for (std::int64_t t = 0; t < static_cast<std::int64_t>(M); ++t) {
        indicators[t] = BuildIndicatorForGroup(cc, ctBasis, alphas[t]);
    }
    return indicators;
}

struct GroupByResult {
    std::vector<Ciphertext<DCRTPoly>> ctIndicators;
    std::vector<std::vector<int>> groupTuples;
};

GroupByResult ComputeLagrangeGroupByIndicators(
    CryptoContext<DCRTPoly> cc, const PublicKey<DCRTPoly>& publicKey,
    const std::vector<AttributeSpec>& attrs, const std::vector<Ciphertext<DCRTPoly>>& ctAttrs,
    std::size_t numSlots) {
    auto domainTuples = EnumerateDomainTuples(attrs);
    auto exponentTuples = EnumerateExponentTuples(attrs);

    MatrixD B = BuildBasisMatrix(attrs, domainTuples, exponentTuples);
    MatrixD Binv = InvertBasisMatrix(B);
    auto alphas = ExtractAlphaColumns(Binv);

    std::vector<double> ones(numSlots, 1.0);
    Plaintext ptOne = cc->MakeCKKSPackedPlaintext(ones);
    auto ctOne = cc->Encrypt(publicKey, ptOne);

    auto attrPows = PrecomputeAttributePowers(cc, attrs, ctAttrs, ctOne);
    auto ctBasis = BuildBasisCiphertexts(cc, attrs, exponentTuples, attrPows, ctOne);
    auto ctIndicators = BuildAllIndicators(cc, ctBasis, alphas);

    GroupByResult result;
    result.ctIndicators = std::move(ctIndicators);
    result.groupTuples = std::move(domainTuples);
    return result;
}

std::string FormatAttributeSpecs(const std::vector<AttributeSpec>& attrs) {
    std::stringstream ss;
    ss << "{";
    for (std::size_t i = 0; i < attrs.size(); ++i) {
        ss << attrs[i].numCategories;
        if (i + 1 < attrs.size()) {
            ss << ",";
        }
    }
    ss << "}";
    return ss.str();
}

void AppendResultToFile(const std::string& filename, const std::string& schemeName,
                        const std::vector<AttributeSpec>& attrs, double timeMs,
                        double maxErr) {
    std::ofstream out(filename, std::ios::app);
    out << std::fixed << std::setprecision(4);
    out << "scheme=" << schemeName << ", attrs=" << FormatAttributeSpecs(attrs)
        << ", time_ms=" << timeMs << ", max_error=" << maxErr << std::endl;
}

double ComputeIndicatorMaxError(CryptoContext<DCRTPoly> cc, const PrivateKey<DCRTPoly>& sk,
                                const GroupByResult& result,
                                const std::vector<std::vector<double>>& attrData,
                                std::size_t numRows) {
    double maxErr = 0.0;
    for (std::size_t t = 0; t < result.ctIndicators.size(); ++t) {
        Plaintext decrypted;
        cc->Decrypt(sk, result.ctIndicators[t], &decrypted);
        decrypted->SetLength(numRows);
        auto vals = decrypted->GetRealPackedValue();
        for (std::size_t row = 0; row < numRows && row < vals.size(); ++row) {
            bool match = true;
            for (std::size_t attrIdx = 0; attrIdx < result.groupTuples[t].size(); ++attrIdx) {
                int actual = static_cast<int>(std::llround(attrData[attrIdx][row]));
                if (actual != result.groupTuples[t][attrIdx]) {
                    match = false;
                    break;
                }
            }
            double expected = match ? 1.0 : 0.0;
            maxErr = std::max(maxErr, std::fabs(vals[row] - expected));
        }
    }
    return maxErr;
}

int main() {
    std::size_t numAttrs = 0;
    std::cout << "Enter number of attributes: ";
    if (!(std::cin >> numAttrs) || numAttrs == 0) {
        std::cerr << "Attribute count must be positive." << std::endl;
        return 1;
    }

    std::vector<AttributeSpec> attrs(numAttrs);
    for (std::size_t i = 0; i < numAttrs; ++i) {
        std::size_t categories = 0;
        std::cout << "  Categories for attribute " << i << ": ";
        if (!(std::cin >> categories) || categories == 0) {
            std::cerr << "Number of categories must be positive." << std::endl;
            return 1;
        }
        attrs[i].numCategories = categories;
    }

    std::size_t numRows = 0;
    std::cout << "Enter number of data rows: ";
    if (!(std::cin >> numRows) || numRows == 0) {
        std::cerr << "Row count must be positive." << std::endl;
        return 1;
    }

    const std::size_t numSlots = ComputeBatchSize(numRows);
    std::vector<std::vector<double>> attrData(numAttrs, std::vector<double>(numSlots, 0.0));
    std::mt19937_64 rng(1337);
    for (std::size_t row = 0; row < numRows; ++row) {
        for (std::size_t attrIdx = 0; attrIdx < numAttrs; ++attrIdx) {
            std::uniform_int_distribution<int> dist(
                0, static_cast<int>(attrs[attrIdx].numCategories) - 1);
            attrData[attrIdx][row] = static_cast<double>(dist(rng));
        }
    }

    CCParams<CryptoContextCKKSRNS> params;
    params.SetMultiplicativeDepth(6);
    params.SetScalingModSize(50);
    params.SetBatchSize(numSlots);

    auto cc = GenCryptoContext(params);
    cc->Enable(PKESchemeFeature::ENCRYPTION);
    cc->Enable(PKESchemeFeature::SHE);
    cc->Enable(PKESchemeFeature::LEVELEDSHE);

    auto keyPair = cc->KeyGen();
    if (!keyPair.good()) {
        std::cerr << "Key generation failed" << std::endl;
        return 1;
    }
    cc->EvalMultKeyGen(keyPair.secretKey);

    std::vector<Ciphertext<DCRTPoly>> ctAttrs(numAttrs);
#pragma omp parallel for schedule(dynamic)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(numAttrs); ++i) {
        Plaintext pt = cc->MakeCKKSPackedPlaintext(attrData[static_cast<std::size_t>(i)]);
        ctAttrs[static_cast<std::size_t>(i)] = cc->Encrypt(keyPair.publicKey, pt);
    }

    auto start = std::chrono::high_resolution_clock::now();
    auto result = ComputeLagrangeGroupByIndicators(cc, keyPair.publicKey, attrs, ctAttrs, numSlots);
    auto end = std::chrono::high_resolution_clock::now();
    double elapsedMs = static_cast<double>(
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
    double maxErr = ComputeIndicatorMaxError(cc, keyPair.secretKey, result, attrData, numRows);

    const std::string resultFile = "he_results.txt";
    AppendResultToFile(resultFile, "LagrangeIndicators_OMP", attrs, elapsedMs, maxErr);
    std::cout << "Results appended to " << resultFile << std::endl;
    return 0;
}
