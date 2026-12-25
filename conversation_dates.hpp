#ifndef GUFO_MODELS_MUSE_GLIMMER_CONVERSATION_DATES_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_CONVERSATION_DATES_HPP_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <gufo/ext/text.hpp>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>

namespace gufo::models::muse_glimmer {

/// The date each conversation began. The system message opens with the date, so
/// a new one would make a conversation that goes on past midnight be read again
/// from its first tokens. A conversation is known by its messages up to the
/// first one of the user, and a request without a reply in it begins one.
class ConversationDates {
public:
  /// `file`, if not empty, keeps the dates across restarts. It is only an aid:
  /// without it, or when it cannot be read or written, a conversation takes the
  /// date of its next request.
  explicit ConversationDates(std::filesystem::path file = {},
                             std::size_t limit = 4096);

  [[nodiscard]] std::string For(std::span<const ext::ChatMessage> messages,
                                const std::string& today);

private:
  void Remember(std::uint64_t key, const std::string& date);
  void Rewrite();

  std::filesystem::path file_;
  std::size_t limit_;
  std::size_t lines_{0};
  std::mutex mutex_;
  std::unordered_map<std::uint64_t, std::string> dates_;
  std::deque<std::uint64_t> order_;  ///< Oldest first.
};

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_CONVERSATION_DATES_HPP_
