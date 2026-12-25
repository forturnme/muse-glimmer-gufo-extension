#include "draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#include "check.hpp"

using namespace gufo::models::muse_glimmer;
namespace sampling = gufo::sampling;

namespace {

// Two positions of three candidates. After candidate 0 comes 21, after
// candidate 2 comes 22.
const std::vector<std::int32_t> kCandidates{10, 11, 12, 20, 21, 22};
const std::vector<float> kScores{
    5, 4, 1, 5, 4, 1, 5, 4, 1,  // the first position, whatever came before
    0, 9, 0, 9, 0, 0, 0, 0, 9,
};

void TestGreedy() {
  const auto chain = WalkLattice(kCandidates, kScores, 2, 3,
                                 sampling::SamplerState({.temperature = 0.0F}));
  CHECK((chain.tokens == std::vector<std::int32_t>{10, 21}));
  CHECK(std::fabs(chain.confidence[0] - 0.7214F) < 1e-3F);
  CHECK(chain.confidence[1] > 0.99F);
}

/// A score that is NaN or infinite ends the chain before that position.
void TestNonFinite() {
  const auto walk = [](std::vector<float> scores) {
    return WalkLattice(kCandidates, scores, 2, 3,
                       sampling::SamplerState({.temperature = 0.0F}));
  };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto scores = kScores;
  scores[9] = nan;  // the second position's row after candidate 0
  const auto one = walk(scores);
  CHECK((one.tokens == std::vector<std::int32_t>{10}));
  CHECK(one.confidence.size() == 1 && std::isfinite(one.confidence[0]));
  scores = kScores;
  scores[10] = nan;  // not the first score of the row, nor the best
  CHECK(walk(scores).tokens.size() == 1);
  scores = kScores;
  scores[10] = inf;
  CHECK(walk(scores).tokens.size() == 1);
  scores = kScores;
  scores[0] = nan;
  CHECK(walk(scores).tokens.empty());
  scores = kScores;
  scores[1] = inf;
  CHECK(walk(scores).tokens.empty());
  scores = kScores;
  for (std::size_t i = 0; i < 3; ++i)
    scores[i] = -inf;
  CHECK(walk(scores).tokens.empty());
  scores = kScores;
  scores[2] = -inf;  // a candidate that cannot be drawn is fine
  scores[11] = -inf;
  CHECK(walk(scores).tokens.size() == 2);

  // Neither a NaN nor an infinity moves the calibration or its estimates.
  DraftCalibration calibration(false);
  const double before = calibration.Estimate(0.995F);
  for (int i = 0; i < 100; ++i) {
    calibration.Observe(nan, false);
    calibration.Observe(inf, false);
  }
  CHECK(calibration.Estimate(0.995F) == before);
  CHECK(calibration.Estimate(nan) == 0.0 && calibration.Estimate(inf) == 0.0);
  const std::vector<DraftChain> chains{
      {std::vector<std::int32_t>(3, 1), std::vector<float>(3, nan)}};
  CHECK(ChooseWidths(chains, calibration, 16).front() == 0);
}

/// A draft equals the token the sampler draws at its position when the target
/// has the drafter's distribution.
void TestCoupled() {
  std::vector<float> logits(32, -100.0F);
  logits[10] = 5;
  logits[11] = 4;
  logits[12] = 1;
  int other = 0;
  for (std::uint64_t seed = 1; seed <= 200; ++seed) {
    for (const float top_p : {1.0F, 0.95F}) {
      sampling::SamplingConfig config;
      config.temperature = 0.8F;
      config.top_p = top_p;
      config.top_k = 8;
      config.seed = seed;
      sampling::SamplerState sampler(config);
      const auto chain = WalkLattice(kCandidates, kScores, 2, 3, sampler);
      const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
      CHECK(chain.tokens[0] == token);
      other += token != 10 ? 1 : 0;
    }
  }
  CHECK(other > 40);
}

void TestWidths() {
  const DraftCalibration calibration(false);
  const auto chain = [](float confidence) {
    return DraftChain{std::vector<std::int32_t>(15, 1),
                      std::vector<float>(15, confidence)};
  };
  const std::vector<DraftChain> sure{chain(0.995F)};
  const std::vector<DraftChain> unsure{chain(0.05F)};
  const std::vector<DraftChain> both{chain(0.995F), chain(0.05F)};
  CHECK(ChooseWidths(sure, calibration, 16).front() >= 7);
  CHECK(ChooseWidths(sure, calibration, 4).front() == 3);
  CHECK(ChooseWidths(unsure, calibration, 16).front() <= 6);
  const auto widths = ChooseWidths(both, calibration, 16);
  CHECK(widths[0] > widths[1] && widths[0] + widths[1] <= 14);
  // Four sure chains are worth the step up to a forward of more than 16 rows,
  // four unsure ones are not.
  const auto rows = [&](float confidence) {
    const auto some =
        ChooseWidths(std::vector(4, chain(confidence)), calibration, 32);
    return std::accumulate(some.begin(), some.end(), some.size());
  };
  CHECK(rows(0.995F) > 28 && rows(0.05F) <= 16);
}

TreeSource Source(const TreeCalibration& calibration,
                  std::span<const float> scores = kScores) {
  return {.candidates = kCandidates,
          .scores = scores,
          .drafts = 2,
          .max_rows = 16,
          .temperature = 0.0F,
          .token = 7,
          .position = 100,
          .calibration = &calibration};
}

void TestTrees() {
  const TreeCalibration calibration;
  // The likeliest drafts come first: 10 and its successor, then 11 and its.
  const TreeSource source = Source(calibration);
  const auto one = GrowTrees(std::span(&source, 1), 3, 16).front();
  CHECK(one.rows() >= 5 && one.parents.size() == one.rows());
  CHECK(std::ranges::equal(std::span(one.tokens).first(5),
                           std::vector<std::int32_t>{7, 10, 21, 11, 20}));
  CHECK(std::ranges::equal(std::span(one.parents).first(5),
                           std::vector<std::uint8_t>{0, 0, 1, 0, 3}));
  CHECK(!one.IsChain());
  CHECK(std::fabs(one.confidence[1] - 0.7214F) < 1e-3F);
  CHECK(one.confidence[2] > 0.99F);

  // Limits: rows of a tree, of all, and drafts one after another.
  TreeSource narrow = source;
  narrow.max_rows = 3;
  const auto chain = GrowTrees(std::span(&narrow, 1), 3, 16).front();
  CHECK(chain.rows() == 3 && chain.IsChain());
  CHECK(GrowTrees(std::span(&source, 1), 3, 2).front().rows() == 2);
  narrow = source;
  narrow.drafts = 0;
  CHECK(GrowTrees(std::span(&narrow, 1), 3, 16).front().rows() == 1);
  narrow.drafts = 1;
  const auto star = GrowTrees(std::span(&narrow, 1), 3, 16).front();
  CHECK(star.rows() == 4);
  for (const auto parent : star.parents)
    CHECK(parent == 0);

  // Together, each tree is one of its own source, and the rows are shared.
  std::vector<float> flat(kScores.size(), 0.0F);
  const TreeSource two[] = {source, Source(calibration, flat)};
  const auto both = GrowTrees(two, 3, 7);
  CHECK(both.size() == 2 && both[0].rows() + both[1].rows() <= 7);
  CHECK(both[0].rows() >= 3 && both[1].rows() >= 3);
  CHECK(both[0].tokens[1] == 10 && both[0].tokens[2] == 21);

  // No row follows scores that are not finite.
  auto scores = kScores;
  scores[9] = std::numeric_limits<float>::quiet_NaN();
  const TreeSource broken = Source(calibration, scores);
  const auto rest = GrowTrees(std::span(&broken, 1), 3, 16).front();
  for (std::size_t i = 1; i < rest.rows(); ++i)
    CHECK(rest.parents[i] == 0 || rest.tokens[rest.parents[i]] != 10);
  scores.assign(scores.size(), std::numeric_limits<float>::infinity());
  const TreeSource none = Source(calibration, scores);
  CHECK(GrowTrees(std::span(&none, 1), 3, 16).front().rows() == 1);

  // A forward that other sessions fill to 16 rows is not made longer for
  // drafts that hardly add to it.
  TreeCalibration doubtful;
  for (int i = 0; i < 4000; ++i)
    doubtful.Observe(1.0F / 3.0F, i % 20 == 0);
  const TreeSource unsure = Source(doubtful, flat);
  CHECK(GrowTrees(std::span(&unsure, 1), 3, 16, 0, 0).front().rows() > 1);
  CHECK(GrowTrees(std::span(&unsure, 1), 3, 16, 15, 1).front().rows() == 1);

  // Outcomes are observed at each row that was reached.
  TreeCalibration learned;
  const std::vector<std::uint32_t> path{0, 3};
  for (int i = 0; i < 200; ++i)
    learned.Observe(one, path);
  CHECK(learned.Estimate(one.confidence[1]) < 0.1);
  CHECK(learned.Estimate(one.confidence[3]) > 0.9);
  CHECK(learned.Estimate(one.confidence[4]) < 0.1);
  double last = 0.0;
  for (const float c :
       {0.0F, 1e-3F, 0.01F, 0.1F, 0.3F, 0.499F, 0.5F, 0.8F, 1.0F}) {
    CHECK(calibration.Estimate(c) >= last);
    last = calibration.Estimate(c);
  }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  learned.Observe(nan, true);
  CHECK(learned.Estimate(nan) == 0.0);
}

void TestBackoff() {
  DraftBackoff backoff;
  for (int i = 0; i < 64; ++i) {  // pays
    CHECK(backoff.Draft());
    backoff.Observe(4, 1, 8);
  }
  for (int i = 0; i < 8; ++i)
    backoff.Observe(1, 1, 8);
  int skipped = 0;
  while (!backoff.Draft())
    ++skipped;
  CHECK(skipped == 8);

  DraftCalibration calibration(false);
  const double before = calibration.Estimate(0.97F);
  for (int i = 0; i < 100; ++i)
    calibration.Observe(0.97F, false);
  CHECK(calibration.Estimate(0.97F) < before / 2);
}

}  // namespace

int main() {
  TestGreedy();
  TestNonFinite();
  TestCoupled();
  TestWidths();
  TestTrees();
  TestBackoff();
  return 0;
}
