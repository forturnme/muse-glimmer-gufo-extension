#include "conversation_dates.hpp"

#include <algorithm>
#include <fstream>
#include <ios>
#include <string_view>
#include <system_error>
#include <utility>

#include "chat_template.hpp"

namespace gufo::models::muse_glimmer {
namespace {

/// FNV-1a: the same in every process, unlike std::hash.
class Hash {
public:
  void Add(std::string_view bytes) {
    for (std::size_t size = bytes.size(), i = 0; i < 8; ++i, size >>= 8)
      Byte(static_cast<std::uint8_t>(size));
    for (const char c : bytes)
      Byte(static_cast<std::uint8_t>(c));
  }
  void Byte(std::uint8_t byte) {
    value_ = (value_ ^ byte) * 1099511628211ULL;
  }
  [[nodiscard]] std::uint64_t value() const { return value_; }

private:
  std::uint64_t value_{14695981039346656037ULL};
};

std::uint64_t Key(std::span<const ext::ChatMessage> messages) {
  Hash hash;
  for (const auto& message : messages) {
    hash.Byte(static_cast<std::uint8_t>(message.role));
    hash.Add(message.content);
    for (const auto& image : message.images) {
      if (image.bytes)
        hash.Add({reinterpret_cast<const char*>(image.bytes->data()),
                  image.bytes->size()});
    }
    if (message.role == ext::ChatRole::kUser)
      break;
  }
  return hash.value();
}

}  // namespace

ConversationDates::ConversationDates(std::filesystem::path file,
                                     std::size_t limit)
    : file_(std::move(file)), limit_(std::max<std::size_t>(limit, 1)) {
  if (file_.empty())
    return;
  std::ifstream in(file_);
  std::uint64_t key = 0;
  std::string date;
  while (in >> std::hex >> key >> date) {
    ++lines_;
    if (IsDate(date))
      Remember(key, date);
  }
}

std::string ConversationDates::For(std::span<const ext::ChatMessage> messages,
                                   const std::string& today) {
  const std::uint64_t key = Key(messages);
  const bool goes_on =
      std::ranges::any_of(messages, [](const ext::ChatMessage& message) {
        return message.role == ext::ChatRole::kAssistant;
      });
  const std::scoped_lock lock(mutex_);
  const auto known = dates_.find(key);
  if (known != dates_.end() && (goes_on || known->second == today))
    return known->second;
  Remember(key, today);
  if (!file_.empty()) {
    if (++lines_ > 2 * limit_) {
      Rewrite();
    } else {
      std::ofstream out(file_, std::ios::app);
      out << std::hex << key << ' ' << today << '\n';
    }
  }
  return today;
}

void ConversationDates::Remember(std::uint64_t key, const std::string& date) {
  const auto [at, added] = dates_.insert_or_assign(key, date);
  if (!added)
    std::erase(order_, key);
  order_.push_back(key);
  if (order_.size() > limit_) {
    dates_.erase(order_.front());
    order_.pop_front();
  }
}

void ConversationDates::Rewrite() {
  auto next = file_;
  next += ".tmp";
  {
    std::ofstream out(next, std::ios::trunc);
    for (const std::uint64_t key : order_)
      out << std::hex << key << ' ' << dates_.at(key) << '\n';
    if (!out.flush())
      return;
  }
  std::error_code error;
  std::filesystem::rename(next, file_, error);
  if (!error)
    lines_ = order_.size();
}

}  // namespace gufo::models::muse_glimmer
