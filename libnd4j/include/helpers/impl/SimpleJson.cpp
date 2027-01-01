/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <helpers/SimpleJson.h>

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace sd {
namespace json {
namespace {

constexpr int kMaxJsonNestingDepth = 256;

class Parser {
 public:
  explicit Parser(const std::string& input) : input_(input) {}

  bool parse(JsonValue* out, std::string* error) {
    if (out == nullptr) return fail("output is null", error);
    skipWhitespace();
    if (!parseValue(out, 0, error)) return false;
    skipWhitespace();
    if (pos_ != input_.size()) return fail("unexpected trailing content", error);
    return true;
  }

 private:
  bool parseValue(JsonValue* out, int depth, std::string* error) {
    if (depth > kMaxJsonNestingDepth) return fail("JSON nesting depth exceeds limit", error);
    skipWhitespace();
    if (pos_ >= input_.size()) return fail("unexpected end of input", error);
    const char c = input_[pos_];
    if (c == '{') return parseObject(out, depth + 1, error);
    if (c == '[') return parseArray(out, depth + 1, error);
    if (c == '"') {
      out->kind = JsonKind::String;
      return parseString(&out->string, error);
    }
    if (c == 't') return parseLiteral("true", JsonKind::Boolean, true, out, error);
    if (c == 'f') return parseLiteral("false", JsonKind::Boolean, false, out, error);
    if (c == 'n') return parseLiteral("null", JsonKind::Null, false, out, error);
    if (c == '-' || (c >= '0' && c <= '9')) return parseNumber(out, error);
    return fail(std::string("unexpected character '") + c + "'", error);
  }

  bool parseObject(JsonValue* out, int depth, std::string* error) {
    out->kind = JsonKind::Object;
    out->object.clear();
    advance();  // '{'
    skipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == '}') {
      advance();
      return true;
    }
    while (pos_ < input_.size()) {
      skipWhitespace();
      if (pos_ >= input_.size() || input_[pos_] != '"') return fail("expected object key string", error);
      std::string key;
      if (!parseString(&key, error)) return false;
      skipWhitespace();
      if (pos_ >= input_.size() || input_[pos_] != ':') return fail("expected ':' after object key", error);
      advance();
      JsonValue value;
      if (!parseValue(&value, depth, error)) return false;
      out->object[std::move(key)] = std::move(value);
      skipWhitespace();
      if (pos_ >= input_.size()) return fail("unterminated object", error);
      if (input_[pos_] == '}') {
        advance();
        return true;
      }
      if (input_[pos_] != ',') return fail("expected ',' or '}' in object", error);
      advance();
    }
    return fail("unterminated object", error);
  }

  bool parseArray(JsonValue* out, int depth, std::string* error) {
    out->kind = JsonKind::Array;
    out->array.clear();
    advance();  // '['
    skipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == ']') {
      advance();
      return true;
    }
    while (pos_ < input_.size()) {
      JsonValue element;
      if (!parseValue(&element, depth, error)) return false;
      out->array.push_back(std::move(element));
      skipWhitespace();
      if (pos_ >= input_.size()) return fail("unterminated array", error);
      if (input_[pos_] == ']') {
        advance();
        return true;
      }
      if (input_[pos_] != ',') return fail("expected ',' or ']' in array", error);
      advance();
    }
    return fail("unterminated array", error);
  }

  static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool parseHex4(uint32_t* out, std::string* error) {
    if (pos_ + 4 > input_.size()) return fail("truncated \\uXXXX escape", error);
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = input_[pos_];
      advance();
      val <<= 4;
      if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + (c - 'a'));
      else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + (c - 'A'));
      else return fail("invalid hex digit in \\uXXXX escape", error);
    }
    *out = val;
    return true;
  }

  bool parseString(std::string* out, std::string* error) {
    out->clear();
    advance();  // '"'
    while (pos_ < input_.size()) {
      const unsigned char uc = static_cast<unsigned char>(input_[pos_]);
      const char c = input_[pos_];
      advance();
      if (c == '"') return true;
      if (uc < 0x20) return fail("unescaped control character in string", error);
      if (c == '\\') {
        if (pos_ >= input_.size()) return fail("unterminated escape sequence", error);
        const char esc = input_[pos_];
        advance();
        switch (esc) {
          case '"': out->push_back('"'); break;
          case '\\': out->push_back('\\'); break;
          case '/': out->push_back('/'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            if (!parseHex4(&cp, error)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              if (pos_ + 2 <= input_.size() && input_[pos_] == '\\' && input_[pos_ + 1] == 'u') {
                advance();
                advance();
                uint32_t low = 0;
                if (!parseHex4(&low, error)) return false;
                if (low < 0xDC00 || low > 0xDFFF) return fail("invalid UTF-16 low surrogate", error);
                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
              } else {
                return fail("unpaired UTF-16 high surrogate", error);
              }
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
              return fail("unexpected UTF-16 low surrogate", error);
            }
            appendUtf8(*out, cp);
            break;
          }
          default:
            return fail(std::string("invalid escape '\\") + esc + "'", error);
        }
      } else {
        out->push_back(c);
      }
    }
    return fail("unterminated string literal", error);
  }

  bool parseLiteral(const char* lit, JsonKind kind, bool boolVal, JsonValue* out, std::string* error) {
    const size_t start = pos_;
    for (const char* p = lit; *p != '\0'; ++p) {
      if (pos_ >= input_.size() || input_[pos_] != *p) {
        pos_ = start;
        return fail(std::string("expected '") + lit + "'", error);
      }
      advance();
    }
    out->kind = kind;
    out->boolean = boolVal;
    return true;
  }

  bool parseNumber(JsonValue* out, std::string* error) {
    const size_t start = pos_;
    if (input_[pos_] == '-') advance();
    if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_])))
      return fail("expected digit in number", error);
    if (input_[pos_] == '0') {
      advance();
    } else {
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) advance();
    }
    bool hasFracOrExp = false;
    if (pos_ < input_.size() && input_[pos_] == '.') {
      hasFracOrExp = true;
      advance();
      if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_])))
        return fail("expected digit after decimal point", error);
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) advance();
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      hasFracOrExp = true;
      advance();
      if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) advance();
      if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_])))
        return fail("expected exponent digit", error);
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) advance();
    }
    const std::string token = input_.substr(start, pos_ - start);
    char* endPtr = nullptr;
    const double d = std::strtod(token.c_str(), &endPtr);
    if (endPtr == nullptr || *endPtr != '\0' || !std::isfinite(d)) {
      return fail("number out of range: " + token, error);
    }
    out->kind = JsonKind::Number;
    out->number = d;
    out->isInteger = false;
    out->integer = 0;
    if (!hasFracOrExp) {
      char* intEnd = nullptr;
      errno = 0;
      const long long iv = std::strtoll(token.c_str(), &intEnd, 10);
      if (errno == 0 && intEnd != nullptr && *intEnd == '\0') {
        out->isInteger = true;
        out->integer = static_cast<int64_t>(iv);
      }
    }
    return true;
  }

  void skipWhitespace() {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        advance();
      } else {
        break;
      }
    }
  }

  void advance() {
    if (pos_ < input_.size()) {
      if (input_[pos_] == '\n') {
        ++line_;
        col_ = 1;
      } else {
        ++col_;
      }
      ++pos_;
    }
  }

  bool fail(const std::string& msg, std::string* error) const {
    if (error != nullptr) {
      *error = "JSON parse error at line " + std::to_string(line_) + ", col " + std::to_string(col_) + ": " + msg;
    }
    return false;
  }

  const std::string& input_;
  size_t pos_ = 0;
  int line_ = 1;
  int col_ = 1;
};

void writeEscapedString(std::ostringstream& out, const std::string& s) {
  out << '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
        } else {
          out << static_cast<char>(c);
        }
        break;
    }
  }
  out << '"';
}

void writeCanonical(std::ostringstream& out, const JsonValue& v) {
  switch (v.kind) {
    case JsonKind::Null:
      out << "null";
      break;
    case JsonKind::Boolean:
      out << (v.boolean ? "true" : "false");
      break;
    case JsonKind::Number:
      if (v.isInteger) {
        out << v.integer;
      } else {
        out << std::setprecision(17) << v.number;
      }
      break;
    case JsonKind::String:
      writeEscapedString(out, v.string);
      break;
    case JsonKind::Array:
      out << '[';
      for (size_t i = 0; i < v.array.size(); ++i) {
        if (i > 0) out << ',';
        writeCanonical(out, v.array[i]);
      }
      out << ']';
      break;
    case JsonKind::Object:
      out << '{';
      bool first = true;
      for (const auto& kv : v.object) {
        if (!first) out << ',';
        first = false;
        writeEscapedString(out, kv.first);
        out << ':';
        writeCanonical(out, kv.second);
      }
      out << '}';
      break;
  }
}

}  // namespace

bool parseJson(const std::string& input, JsonValue* out, std::string* error) {
  Parser parser(input);
  return parser.parse(out, error);
}

std::string canonicalJsonString(const JsonValue& value) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  writeCanonical(out, value);
  return out.str();
}

}  // namespace json
}  // namespace sd
