#ifndef GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <span>
#include <vector>

namespace gufo::models::muse_glimmer {

/// Drafted tokens and the probability the drafter gave each.
struct DraftChain {
  std::vector<std::int32_t> tokens;
  std::vector<float> confidence;
};

/// Walks a lattice (DraftReference::Block) of `drafts` positions with `top_k`
/// candidates. Greedy requests take the best candidate after each other.
/// Sampled ones draw from the drafter's distribution under the request's
/// temperature, top-p and min-p, with the uniforms the sampler will use for the
/// same positions: both then tend to pick the same token. The chain ends before
/// a position whose scores are not all finite.
[[nodiscard]] DraftChain WalkLattice(std::span<const std::int32_t> candidates,
                                     std::span<const float> scores,
                                     std::size_t drafts, std::size_t top_k,
                                     const sampling::SamplerState& sampler);

/// How often drafts of a given confidence are accepted, learned from outcomes
/// on top of a prior. A confidence that is not finite is never observed and
/// estimates 0.
class DraftCalibration {
public:
  explicit DraftCalibration(bool sampled);
  [[nodiscard]] double Estimate(float confidence) const;
  void Observe(float confidence, bool accepted);

private:
  static constexpr std::size_t kBins = 12;
  [[nodiscard]] static std::size_t Bin(float confidence);
  std::array<double, kBins> seen_{}, accepted_{};
};

/// Milliseconds of a forward by its rows and of a draft by its sessions.
struct DraftCosts {
  std::array<double, 33> forward_ms;
  std::array<double, 9> draft_ms;
};
extern const DraftCosts kInt4Costs;  ///< Meta's INT4 safetensors
extern const DraftCosts kGgufCosts;  ///< Unsloth's UD-IQ4_XS

/// How many drafts of each session to verify in one forward of at most
/// `max_rows` rows, the sessions' own tokens included: rows go to the drafts
/// most likely to be reached and accepted while those add more tokens per
/// millisecond than the forward yields without them. The times are fixed, so
/// the choice depends only on what was drafted before. The chains' drafting
/// time is spent already.
[[nodiscard]] std::vector<std::size_t> ChooseWidths(
    std::span<const DraftChain> chains, const DraftCalibration& calibration,
    std::size_t max_rows, const DraftCosts& costs = kInt4Costs);

/// Drafts that branch, by row. Row 0 is the request's own token, and every
/// other row follows its parent, a row before it.
struct DraftTree {
  std::vector<std::int32_t> tokens;
  std::vector<std::uint8_t> parents;
  std::vector<float> confidence;  ///< after the parent; 1 for row 0

  [[nodiscard]] std::size_t rows() const { return tokens.size(); }
  /// Whether each row follows the one before it.
  [[nodiscard]] bool IsChain() const;
};

/// DraftCalibration for trees, whose drafts are less likely ones too: the
/// bins below a half are half an octave wide.
class TreeCalibration {
public:
  TreeCalibration();
  [[nodiscard]] double Estimate(float confidence) const;
  void Observe(float confidence, bool accepted);
  /// Observes every draft after a row of `path`, the rows that were kept.
  void Observe(const DraftTree& tree, std::span<const std::uint32_t> path);

private:
  static constexpr std::size_t kBins = 40;
  [[nodiscard]] static std::size_t Bin(float confidence);
  std::array<double, kBins> seen_{}, accepted_{};
};

/// Milliseconds of a step that verifies trees. Those of a forward are measured
/// at three depths, between which they are interpolated.
struct TreeCosts {
  static constexpr std::size_t kDepths = 3;
  std::array<double, kDepths> depth;
  /// by all rows
  std::array<std::array<double, 33>, kDepths> forward_ms;
  /// what a tree adds to a chain, by its rows
  std::array<std::array<double, 17>, kDepths> tree_ms;
  std::array<double, 9> draft_ms;  ///< by sessions
  /// The host's time beside the forward: of a step, and of each row's logits.
  /// Sampling takes 0.07 ms for each token kept, which moves no maximum of
  /// tokens per millisecond.
  double host_ms, row_ms;

  [[nodiscard]] double Forward(double position, std::size_t rows) const;
  [[nodiscard]] double Tree(double position, std::size_t rows) const;
};
extern const TreeCosts kInt4TreeCosts;

/// A lattice (see WalkLattice) to grow a tree from.
struct TreeSource {
  std::span<const std::int32_t> candidates;
  std::span<const float> scores;
  std::size_t drafts;    ///< most drafts one after another
  std::size_t max_rows;  ///< most rows of the tree
  float temperature;     ///< 0 for a greedy request
  std::int32_t token;    ///< of row 0
  std::uint32_t position;
  const TreeCalibration* calibration;
};
/// Grows the sources' trees together, always by the draft most likely to be
/// reached and accepted, up to `max_rows` rows in all, and keeps the rows that
/// give the most tokens per millisecond. The forward also evaluates
/// `other_rows` rows of `other_sessions` that did not draft. No row follows
/// one whose scores are not all finite.
[[nodiscard]] std::vector<DraftTree> GrowTrees(
    std::span<const TreeSource> sources, std::size_t top_k,
    std::size_t max_rows, std::size_t other_rows = 0,
    std::size_t other_sessions = 0, const TreeCosts& costs = kInt4TreeCosts);

/// Stops drafting for a request whose drafts do not pay for themselves, and
/// tries again later.
class DraftBackoff {
public:
  /// Whether to draft in this step.
  [[nodiscard]] bool Draft();
  /// A step that drafted for `sessions` sessions and verified `rows` rows in
  /// all emitted `tokens` for this one.
  void Observe(std::size_t tokens, std::size_t sessions, std::size_t rows,
               const DraftCosts& costs = kInt4Costs);

private:
  double tokens_{0.0}, plain_{0.0};
  int cycles_{0}, skip_{0}, penalty_{0};
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_DRAFT_POLICY_HPP_
