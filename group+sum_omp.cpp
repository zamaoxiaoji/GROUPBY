#include "openfhe.h"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lbcrypto;
using namespace std;

// ----------------- 通用配置 -----------------

static const size_t N_SLOTS = 4096; // 记录数（= CKKS 有效槽数，建议为2的幂）

// 多维组索引 -> 线性索引（混合基数）
size_t LexIndex(const vector<size_t> &idx, const vector<size_t> &card) {
  size_t gIdx = 0;
  size_t mult = 1;
  size_t dim = idx.size();
  for (size_t t = 0; t < dim; ++t) {
    gIdx += idx[t] * mult;
    mult *= card[t];
  }
  return gIdx;
}

// 将线性组索引还原为混合基数坐标
void DecodeLexIndex(size_t value, const vector<size_t> &card,
                    vector<size_t> &idx) {
  size_t dim = card.size();
  for (size_t t = 0; t < dim; ++t) {
    size_t base = card[t];
    idx[t] = value % base;
    value /= base;
  }
}

// ----------------- 生成随机测试数据（通用 m_t） -----------------

// attrs[t][i] ∈ {0,...,card[t]-1}
void GenerateTestDataGeneral(vector<double> &S, vector<vector<int>> &attrs,
                             const vector<size_t> &card) {
  size_t numAttrs = card.size();
  mt19937_64 rng(42);
  uniform_real_distribution<double> distS(0.0, 1000.0);

  S.resize(N_SLOTS);
  attrs.assign(numAttrs, vector<int>(N_SLOTS));

  for (size_t i = 0; i < N_SLOTS; ++i) {
    S[i] = distS(rng);
    for (size_t t = 0; t < numAttrs; ++t) {
      uniform_int_distribution<int> distA(0, (int)card[t] - 1);
      attrs[t][i] = distA(rng);
    }
  }
}

// ----------------- 明文基线 -----------------

vector<double> PlainGroupSumsGeneral(const vector<double> &S,
                                     const vector<vector<int>> &attrs,
                                     const vector<size_t> &card) {
  size_t numAttrs = card.size();
  size_t totalGroups = 1;
  for (size_t t = 0; t < numAttrs; ++t)
    totalGroups *= card[t];

  vector<double> sums(totalGroups, 0.0);
  vector<size_t> idx(numAttrs);

  for (size_t i = 0; i < N_SLOTS; ++i) {
    for (size_t t = 0; t < numAttrs; ++t) {
      idx[t] = (size_t)attrs[t][i];
    }
    size_t gIdx = LexIndex(idx, card);
    sums[gIdx] += S[i];
  }
  return sums;
}

double ComputeMaxErrorGeneral(const vector<double> &plain,
                              const vector<double> &he) {
  double maxErr = 0.0;
  for (size_t i = 0; i < plain.size() && i < he.size(); ++i) {
    maxErr = max(maxErr, fabs(plain[i] - he[i]));
  }
  return maxErr;
}

// ----------------- slot 内求和（binary-tree 旋转+加法） -----------------

Ciphertext<DCRTPoly> EvalSumSlots(const CryptoContext<DCRTPoly> &cc,
                                  Ciphertext<DCRTPoly> ct, size_t nSlots) {
  for (size_t step = 1; step < nSlots; step <<= 1) {
    auto rotated = cc->EvalRotate(ct, (int32_t)step);
    ct = cc->EvalAdd(ct, rotated);
  }
  return ct;
}

// =======================================================================
//  方案 2（通用）：全属性 Lagrange 多值掩码
// =======================================================================

// 构造所有属性的拉格朗日基多项式系数
vector<vector<vector<double>>>
BuildAllLagrangeCoeffs(const vector<size_t> &card) {
  size_t numAttrs = card.size();
  vector<vector<vector<double>>> allCoeffs(numAttrs);

  for (size_t t = 0; t < numAttrs; ++t) {
    size_t m = card[t];
    vector<vector<double>> coeffs(m, vector<double>(m, 0.0));
    for (size_t j = 0; j < m; ++j) {
      vector<double> poly(1, 1.0); // 初始 = 1
      double denom = 1.0;

      for (size_t k = 0; k < m; ++k) {
        if (k == j)
          continue;
        vector<double> newPoly(poly.size() + 1, 0.0);
        for (size_t d = 0; d < poly.size(); ++d) {
          newPoly[d] += -double(k) * poly[d];
          newPoly[d + 1] += poly[d];
        }
        poly.swap(newPoly);
        denom *= double(j) - double(k);
      }

      for (size_t d = 0; d < poly.size(); ++d) {
        coeffs[j][d] = poly[d] / denom;
      }
    }
    allCoeffs[t] = coeffs;
  }
  return allCoeffs;
}

struct SchemeResult {
  vector<double> sums;
  double timeMs;
};

SchemeResult RunScheme2_Lagrange(const CryptoContext<DCRTPoly> &cc,
                                 const KeyPair<DCRTPoly> &keys,
                                 const vector<double> &S,
                                 const vector<vector<int>> &attrs,
                                 const vector<size_t> &card) {
  auto t0 = chrono::high_resolution_clock::now();

  size_t numAttrs = card.size();
  size_t totalGroups = 1;
  for (auto c : card)
    totalGroups *= c;

  auto ptS = cc->MakeCKKSPackedPlaintext(S);
  auto ctS = cc->Encrypt(keys.publicKey, ptS);

  // 各属性的数值密文 ctB[t]
  vector<Ciphertext<DCRTPoly>> ctB(numAttrs);
#pragma omp parallel for schedule(dynamic)
  for (int ti = 0; ti < static_cast<int>(numAttrs); ++ti) {
    size_t t = static_cast<size_t>(ti);
    vector<double> col(N_SLOTS);
    for (size_t i = 0; i < N_SLOTS; ++i) {
      col[i] = static_cast<double>(attrs[t][i]);
    }
    auto pt = cc->MakeCKKSPackedPlaintext(col);
    ctB[t] = cc->Encrypt(keys.publicKey, pt);
  }

  vector<double> ones(N_SLOTS, 1.0);
  auto ptOnes = cc->MakeCKKSPackedPlaintext(ones);
  auto ctOne = cc->Encrypt(keys.publicKey, ptOnes);

  auto allCoeffs = BuildAllLagrangeCoeffs(card);

  // ctL[t][j]
  vector<vector<Ciphertext<DCRTPoly>>> ctL(numAttrs);

#pragma omp parallel for schedule(dynamic)
  for (int ti = 0; ti < static_cast<int>(numAttrs); ++ti) {
    size_t t = static_cast<size_t>(ti);
    size_t m_t = card[t];
    size_t deg = m_t - 1;
    auto &coeffs = allCoeffs[t];

    vector<Ciphertext<DCRTPoly>> powers(deg + 1);
    powers[0] = ctOne;
    if (deg >= 1) {
      powers[1] = ctB[t];
      for (size_t d = 2; d <= deg; ++d) {
        powers[d] = cc->EvalMult(powers[d - 1], ctB[t]);
      }
    }

    ctL[t].resize(m_t);
    for (size_t j = 0; j < m_t; ++j) {
      Ciphertext<DCRTPoly> acc = nullptr;
      bool firstTerm = true;
      for (size_t d = 0; d <= deg; ++d) {
        double c = coeffs[j][d];
        if (fabs(c) < 1e-12)
          continue;
        auto term = cc->EvalMult(powers[d], c); // scalar * ciphertext
        if (firstTerm) {
          acc = term;
          firstTerm = false;
        } else {
          acc = cc->EvalAdd(acc, term);
        }
      }
      if (firstTerm) {
        acc = cc->EvalMult(ctOne, 0.0);
      }
      ctL[t][j] = acc;
    }
  }

  vector<double> sums(totalGroups, 0.0);
#pragma omp parallel for schedule(dynamic)
  for (long long g = 0; g < static_cast<long long>(totalGroups); ++g) {
    vector<size_t> idx(numAttrs);
    DecodeLexIndex(static_cast<size_t>(g), card, idx);

    Ciphertext<DCRTPoly> ctMask = ctL[0][idx[0]];
    for (size_t t = 1; t < numAttrs; ++t) {
      ctMask = cc->EvalMult(ctMask, ctL[t][idx[t]]);
    }
    auto ctTmp = cc->EvalMult(ctMask, ctS);
    auto ctSum = EvalSumSlots(cc, ctTmp, N_SLOTS);

    Plaintext ptRes;
    cc->Decrypt(keys.secretKey, ctSum, &ptRes);
    ptRes->SetLength(1);
    double val = ptRes->GetCKKSPackedValue()[0].real();
    sums[static_cast<size_t>(g)] = val;
  }

  auto t1 = chrono::high_resolution_clock::now();
  SchemeResult res;
  res.timeMs = static_cast<double>(
      chrono::duration_cast<chrono::milliseconds>(t1 - t0).count());
  res.sums = std::move(sums);
  return res;
}

// =======================================================================
//  DP bit-gating：通用工具（按位分流）
// =======================================================================

vector<Ciphertext<DCRTPoly>>
DP_Gating(const CryptoContext<DCRTPoly> &cc, const Ciphertext<DCRTPoly> &ctS,
          const vector<Ciphertext<DCRTPoly>> &ctBits, int kBits,
          const Ciphertext<DCRTPoly> &ctZero) {

  if (kBits == 0) {
    vector<Ciphertext<DCRTPoly>> res(1);
    res[0] = ctS;
    return res;
  }

  size_t numGroups = 1ull << kBits;
  vector<Ciphertext<DCRTPoly>> CtSum(numGroups);

  CtSum[0] = ctS;
  for (size_t b = 1; b < numGroups; ++b) {
    CtSum[b] = ctZero;
  }

  for (int d = 0; d < kBits; ++d) {
    size_t offset = 1ull << d;
    const auto &Ad = ctBits[d];

    for (size_t b = 0; b < offset; ++b) {
      auto Y1 = cc->EvalMult(CtSum[b], Ad); // bit=1
      auto Y0 = cc->EvalSub(CtSum[b], Y1);  // bit=0

      CtSum[b] = Y0;
      CtSum[b + offset] = cc->EvalAdd(CtSum[b + offset], Y1);
    }
  }

  return CtSum;
}

// =======================================================================
//  方案 3（通用）：多值 → bit 编码 + DP bit-gating
// =======================================================================

SchemeResult RunScheme3_BitGating(const CryptoContext<DCRTPoly> &cc,
                                  const KeyPair<DCRTPoly> &keys,
                                  const vector<double> &S,
                                  const vector<vector<int>> &attrs,
                                  const vector<size_t> &card) {
  auto t0 = chrono::high_resolution_clock::now();

  size_t numAttrs = card.size();
  size_t totalGroups = 1;
  for (auto c : card)
    totalGroups *= c;

  // 每个属性所需 bit 数
  vector<size_t> bitsPerAttr(numAttrs, 0);
  vector<size_t> bitOffset(numAttrs, 0);
  size_t totalBits = 0;
  for (size_t t = 0; t < numAttrs; ++t) {
    size_t m = card[t];
    size_t ell = 0;
    if (m > 1) {
      size_t v = 1;
      while (v < m) {
        v <<= 1;
        ++ell;
      }
    } else {
      ell = 0;
    }
    bitsPerAttr[t] = ell;
    bitOffset[t] = totalBits;
    totalBits += ell;
  }

  int kBits = (int)totalBits;

  // 构造 bit 明文 bits[globalBit][i]
  vector<vector<double>> bits(totalBits, vector<double>(N_SLOTS, 0.0));

  for (size_t i = 0; i < N_SLOTS; ++i) {
    for (size_t t = 0; t < numAttrs; ++t) {
      size_t ell = bitsPerAttr[t];
      if (ell == 0)
        continue;
      size_t val = (size_t)attrs[t][i];
      for (size_t bLocal = 0; bLocal < ell; ++bLocal) {
        if ((val >> bLocal) & 1ull) {
          size_t gBit = bitOffset[t] + bLocal;
          bits[gBit][i] = 1.0;
        }
      }
    }
  }

  auto ptS = cc->MakeCKKSPackedPlaintext(S);
  auto ctS = cc->Encrypt(keys.publicKey, ptS);

  vector<Ciphertext<DCRTPoly>> ctBits(totalBits);
#pragma omp parallel for schedule(dynamic)
  for (int bi = 0; bi < static_cast<int>(totalBits); ++bi) {
    size_t b = static_cast<size_t>(bi);
    auto ptBit = cc->MakeCKKSPackedPlaintext(bits[b]);
    ctBits[b] = cc->Encrypt(keys.publicKey, ptBit);
  }

  vector<double> zeros(N_SLOTS, 0.0);
  auto ptZero = cc->MakeCKKSPackedPlaintext(zeros);
  auto ctZero = cc->Encrypt(keys.publicKey, ptZero);

  auto CtSums = DP_Gating(cc, ctS, ctBits, kBits, ctZero);

  size_t numBitGroups = (kBits == 0 ? 1 : (1ull << kBits));
  vector<double> allSums(numBitGroups, 0.0);
#pragma omp parallel for schedule(dynamic)
  for (int bi = 0; bi < static_cast<int>(numBitGroups); ++bi) {
    size_t b = static_cast<size_t>(bi);
    auto ctSum = EvalSumSlots(cc, CtSums[b], N_SLOTS);
    Plaintext ptRes;
    cc->Decrypt(keys.secretKey, ctSum, &ptRes);
    ptRes->SetLength(1);
    allSums[b] = ptRes->GetCKKSPackedValue()[0].real();
  }

  // 如果 bit 数不大，打印调试信息
  if (kBits <= 6) {
    cout << "---- Debug: all 2^" << kBits
         << " bit-pattern groups in Scheme 3 ----" << endl;
    for (size_t b = 0; b < numBitGroups; ++b) {
      double plain_b = 0.0;
      for (size_t i = 0; i < N_SLOTS; ++i) {
        size_t code = 0;
        for (size_t t = 0; t < numAttrs; ++t) {
          size_t ell = bitsPerAttr[t];
          if (ell == 0)
            continue;
          size_t val = (size_t)attrs[t][i];
          for (size_t bLocal = 0; bLocal < ell; ++bLocal) {
            if ((val >> bLocal) & 1ull) {
              code |= (1ull << (bitOffset[t] + bLocal));
            }
          }
        }
        if (code == b) {
          plain_b += S[i];
        }
      }
      double he_b = allSums[b];
      cout << "b=" << b << "  plain=" << plain_b << "  HE=" << he_b
           << "  err=" << fabs(plain_b - he_b) << endl;
    }
    cout << "----------------------------------------------------------"
         << endl;
  }

  // 预先建立多维组 -> bitPattern 的映射
  vector<size_t> groupToBit(totalGroups, 0);
  vector<size_t> idx(numAttrs, 0);
  bool done = false;

  while (!done) {
    size_t bPattern = 0;
    for (size_t t = 0; t < numAttrs; ++t) {
      size_t ell = bitsPerAttr[t];
      if (ell == 0)
        continue;
      size_t val = idx[t];
      for (size_t bLocal = 0; bLocal < ell; ++bLocal) {
        if ((val >> bLocal) & 1ull) {
          bPattern |= (1ull << (bitOffset[t] + bLocal));
        }
      }
    }
    size_t gIdx = LexIndex(idx, card);
    groupToBit[gIdx] = bPattern;

    size_t pos = 0;
    while (pos < numAttrs) {
      idx[pos]++;
      if (idx[pos] < card[pos])
        break;
      idx[pos] = 0;
      ++pos;
    }
    if (pos == numAttrs)
      done = true;
  }

  vector<double> sums(totalGroups, 0.0);
  for (size_t gIdx = 0; gIdx < totalGroups; ++gIdx) {
    size_t b = groupToBit[gIdx];
    sums[gIdx] = allSums[b];
  }

  auto t1 = chrono::high_resolution_clock::now();
  SchemeResult res;
  res.timeMs = static_cast<double>(
      chrono::duration_cast<chrono::milliseconds>(t1 - t0).count());
  res.sums = std::move(sums);
  return res;
}

string FormatCardinalities(const vector<size_t> &card) {
  stringstream ss;
  ss << "{";
  for (size_t i = 0; i < card.size(); ++i) {
    ss << card[i];
    if (i + 1 < card.size())
      ss << ",";
  }
  ss << "}";
  return ss.str();
}

void AppendResultToFile(const string &filename, const string &schemeName,
                        const vector<size_t> &card, double timeMs,
                        double maxErr) {
  ofstream out(filename, ios::app);
  out << fixed << setprecision(4);
  out << "scheme=" << schemeName << ", attrs=" << FormatCardinalities(card)
      << ", time_ms=" << timeMs << ", max_error=" << maxErr << endl;
}
// =======================================================================
//  main：先跑通用 {4,4,4,4}，再跑二值 {2,...,2} 的 3 个方案
// =======================================================================

int main() {
  // -------- 通用多值场景：可以改成 {2,3,4}, {4,4,4,4} 等 --------
  vector<size_t> cardGeneral = {8, 8, 8, 8};
  size_t numAttrs = cardGeneral.size();
  size_t totalGroups = 1;
  for (auto c : cardGeneral)
    totalGroups *= c;

  // 1) 配置 CKKS
  CCParams<CryptoContextCKKSRNS> params;
  params.SetMultiplicativeDepth(12); // 适合当前参数；若 binary k 很大需要调大
  params.SetScalingModSize(50);
  params.SetBatchSize(N_SLOTS);
  params.SetSecurityLevel(HEStd_128_classic);

  CryptoContext<DCRTPoly> cc = GenCryptoContext(params);

  cc->Enable(PKE);
  cc->Enable(KEYSWITCH);
  cc->Enable(LEVELEDSHE);

  // 2) 密钥
  auto keys = cc->KeyGen();
  cc->EvalMultKeyGen(keys.secretKey);

  // 旋转 key：注意同时生成 ±1, ±2, ±4, ...
  unordered_set<int32_t> rotIdxSet;
  for (size_t step = 1; step < N_SLOTS; step <<= 1) {
    rotIdxSet.insert((int32_t)step);
    rotIdxSet.insert(-(int32_t)step);
  }
  vector<int32_t> rotIdx(rotIdxSet.begin(), rotIdxSet.end());
  cc->EvalRotateKeyGen(keys.secretKey, rotIdx);

  // 3) 通用场景测试数据 + baseline
  vector<double> S_gen;
  vector<vector<int>> attrs_gen;
  GenerateTestDataGeneral(S_gen, attrs_gen, cardGeneral);

  auto plainSums_gen = PlainGroupSumsGeneral(S_gen, attrs_gen, cardGeneral);

  // 4) 跑通用三种方案
  auto res2 = RunScheme2_Lagrange(cc, keys, S_gen, attrs_gen, cardGeneral);
  auto res3 = RunScheme3_BitGating(cc, keys, S_gen, attrs_gen, cardGeneral);

  double err2 = ComputeMaxErrorGeneral(plainSums_gen, res2.sums);
  double err3 = ComputeMaxErrorGeneral(plainSums_gen, res3.sums);

  const string resultFile = "he_results.txt";
  AppendResultToFile(resultFile, "Scheme2_Lagrange_OMP", cardGeneral,
                     res2.timeMs, err2);
  AppendResultToFile(resultFile, "Scheme3_BitGating_OMP", cardGeneral,
                     res3.timeMs, err3);

  cout << "Results appended to " << resultFile << endl;
  return 0;
}
