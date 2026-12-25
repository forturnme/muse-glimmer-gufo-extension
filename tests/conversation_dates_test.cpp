#include "conversation_dates.hpp"

#include <unistd.h>

#include <filesystem>
#include <string>
#include <vector>

#include "check.hpp"

using gufo::ext::ChatMessage;
using gufo::ext::ChatRole;
using gufo::models::muse_glimmer::ConversationDates;

int main() {
  const std::string first = "2026-12-23";
  const std::string second = "2026-12-24";
  const std::vector<ChatMessage> begun{{ChatRole::kSystem, "Be brief."},
                                       {ChatRole::kUser, "Hello"}};
  auto going = begun;
  going.emplace_back(ChatRole::kAssistant, "Hi");
  going.emplace_back(ChatRole::kUser, "And now?");
  const std::vector<ChatMessage> other{{ChatRole::kSystem, "Be brief."},
                                       {ChatRole::kUser, "Bye"},
                                       {ChatRole::kAssistant, "Bye"},
                                       {ChatRole::kUser, "Wait"}};
  const auto file = std::filesystem::temp_directory_path() /
                    ("muse-dates-" + std::to_string(getpid()));
  std::filesystem::remove(file);
  {
    ConversationDates dates(file);
    CHECK(dates.For(begun, first) == first);
    CHECK(dates.For(going, second) == first);  // it goes on
    CHECK(dates.For(other, second) == second);  // not seen before
  }
  {
    ConversationDates dates(file);  // after a restart
    CHECK(dates.For(going, second) == first);
    CHECK(dates.For(begun, second) == second);  // a new one, the same words
    CHECK(dates.For(going, second) == second);
  }
  {
    // Forgets the oldest, and the file stays short.
    ConversationDates dates(file, 4);
    for (int i = 0; i < 100; ++i)
      (void)dates.For(std::vector<ChatMessage>{{ChatRole::kUser,
                                                std::to_string(i)}},
                      first);
    CHECK(std::filesystem::file_size(file) <= 9 * 28);
    CHECK(dates.For(going, first) == first);
  }
  {
    ConversationDates dates;  // no file
    CHECK(dates.For(begun, first) == first);
    CHECK(dates.For(going, second) == first);
  }
  {
    ConversationDates dates("/nonexistent/dates");  // cannot be written
    CHECK(dates.For(begun, first) == first);
    CHECK(dates.For(going, second) == first);
  }
  std::filesystem::remove(file);
  return 0;
}
