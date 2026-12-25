#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_TREE_SHAPES_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_TREE_SHAPES_HPP_

#include <cstdint>
#include <random>
#include <vector>

namespace gufo::models::muse_glimmer::test {

/// Parents of `rows` rows: a chain, a star, a chain with a sibling at each
/// step, two chains row by row, then at random.
inline std::vector<std::uint8_t> TreeShape(std::uint32_t shape,
                                           std::uint32_t rows,
                                           std::mt19937& random) {
  std::vector<std::uint8_t> parents(rows);
  for (std::uint32_t r = 1; r < rows; ++r) {
    const std::uint32_t parent = shape == 0   ? r - 1
                                 : shape == 1 ? 0
                                 : shape == 2 ? (r - 1) / 2 * 2
                                 : shape == 3 ? (r < 3 ? 0 : r - 2)
                                              : random() % r;
    parents[r] = static_cast<std::uint8_t>(parent);
  }
  return parents;
}
inline constexpr std::uint32_t kTreeShapes = 7;

/// The rows from row 0 to `row`.
inline std::vector<std::uint32_t> TreePath(
    const std::vector<std::uint8_t>& parents, std::uint32_t row) {
  std::vector<std::uint32_t> path{row};
  while (path.front() != 0)
    path.insert(path.begin(), parents[path.front()]);
  return path;
}

}  // namespace gufo::models::muse_glimmer::test

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_TREE_SHAPES_HPP_
