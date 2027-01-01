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

#ifndef LIBND4J_HELPERS_SIMPLE_JSON_H
#define LIBND4J_HELPERS_SIMPLE_JSON_H

#include <system/common.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace sd {
namespace json {

enum class JsonKind : uint8_t { Null = 0, Boolean, Number, String, Array, Object };

struct JsonValue {
  JsonKind kind = JsonKind::Null;
  bool boolean = false;
  double number = 0.0;
  int64_t integer = 0;
  bool isInteger = false;
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;

  bool isNull() const { return kind == JsonKind::Null; }
  bool isBool() const { return kind == JsonKind::Boolean; }
  bool isNumber() const { return kind == JsonKind::Number; }
  bool isString() const { return kind == JsonKind::String; }
  bool isArray() const { return kind == JsonKind::Array; }
  bool isObject() const { return kind == JsonKind::Object; }

  const JsonValue* find(const std::string& key) const {
    if (kind != JsonKind::Object) return nullptr;
    auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
  }

  bool has(const std::string& key) const { return find(key) != nullptr; }
};

// RFC-8259 compliant, zero-dependency JSON parser with line/column diagnostics.
SD_LIB_EXPORT bool parseJson(const std::string& input, JsonValue* out, std::string* error);

// Deterministic canonical JSON serialization (sorted object keys, lossless numbers),
// useful for content-addressed digesting.
SD_LIB_EXPORT std::string canonicalJsonString(const JsonValue& value);

}  // namespace json
}  // namespace sd

#endif  // LIBND4J_HELPERS_SIMPLE_JSON_H
