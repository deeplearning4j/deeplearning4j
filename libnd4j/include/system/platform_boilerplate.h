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

//
// @author raver119@gmail.com
//

#ifndef SD_PLATFORM_BOILERPLATE_H
#define SD_PLATFORM_BOILERPLATE_H
#include <ConstMessages.h>
#include <execution/Engine.h>
#include <system/BackendNamespace.h>
#include <ops/declarable/PlatformHelperLegacy.h>

#define CONCATP(A, B) A##_##B

#define DECLARE_PLATFORM_F(NAME, ENGINE, CNAME)                                 \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN                                  \
  class SD_LIB_EXPORT PLATFORM_##CNAME : public PlatformHelper {                \
   public:                                                                      \
    PLATFORM_##CNAME() : PlatformHelper(#NAME, samediff::Engine::ENGINE) {}     \
    bool isUsable(graph::Context &context) override;                            \
    sd::Status invokeHelper(graph::Context &context) override;                  \
  };                                                                            \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

#define DECLARE_PLATFORM(NAME, ENGINE) DECLARE_PLATFORM_F(NAME, ENGINE, NAME##_##ENGINE)

#define PLATFORM_IMPL_F(NAME, ENGINE, CNAME)                                    \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN                                  \
  struct SD_LIB_EXPORT __registratorPlatformHelper_##CNAME {                    \
    __registratorPlatformHelper_##CNAME() {                                     \
      auto helper = new PLATFORM_##CNAME();                                     \
      OpRegistrator::getInstance().registerHelper(helper);                      \
    }                                                                           \
  };                                                                            \
  static __registratorPlatformHelper_##CNAME platformHelper_##CNAME;            \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END                                    \
  sd::Status SD_BACKEND_PLATFORMS_CLASS(PLATFORM_##CNAME)::invokeHelper(        \
      sd::graph::Context &block)

#define PLATFORM_IMPL(NAME, ENGINE) PLATFORM_IMPL_F(NAME, ENGINE, NAME##_##ENGINE)

#define PLATFORM_CHECK_F(NAME, ENGINE, CNAME)                                   \
  bool SD_BACKEND_PLATFORMS_CLASS(PLATFORM_##CNAME)::isUsable(graph::Context &block)
#define PLATFORM_CHECK(NAME, ENGINE) PLATFORM_CHECK_F(NAME, ENGINE, NAME##_##ENGINE)

#define DECLARE_PLATFORM_LEGACY_F(FAMILY, OPNUM, ENGINE, CNAME)                                                       \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN                                                                       \
  class SD_LIB_EXPORT PLATFORM_LEGACY_##CNAME : public PlatformHelperLegacy {                                         \
   public:                                                                                                            \
    PLATFORM_LEGACY_##CNAME() : PlatformHelperLegacy(#CNAME, LegacyOpFamily::FAMILY, OPNUM, samediff::Engine::ENGINE) {} \
    bool isUsable(graph::Context &block) override;                                                                       \
    sd::Status invokeHelper(graph::Context &block) override;                                                             \
  };                                                                                                                  \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END

#define PLATFORM_LEGACY_IMPL_F(CNAME)                                                           \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN                                                  \
  struct SD_LIB_EXPORT __registratorPlatformHelper_##CNAME {                                    \
    __registratorPlatformHelper_##CNAME() {                                                     \
      auto helper = new PLATFORM_LEGACY_##CNAME();                                              \
      OpRegistrator::getInstance().registerHelperLegacy(helper);                                \
    }                                                                                           \
  };                                                                                            \
  static __registratorPlatformHelper_##CNAME platformHelper_##CNAME;                            \
  SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END                                                    \
  sd::Status SD_BACKEND_PLATFORMS_CLASS(PLATFORM_LEGACY_##CNAME)::invokeHelper(                 \
      sd::graph::Context &block)

#define PLATFORM_LEGACY_CHECK_F(CNAME)                                                        \
  bool SD_BACKEND_PLATFORMS_CLASS(PLATFORM_LEGACY_##CNAME)::isUsable(                        \
      sd::graph::Context &block)

#define DECLARE_PLATFORM_TRANSFORM_STRICT(OP_ENUM_ENTRY, ENGINE)                                         \
  DECLARE_PLATFORM_LEGACY_F(TRANSFORM_STRICT, transform::StrictOps::OP_ENUM_ENTRY, ENGINE, \
                            TRANSFORM_STRICT##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_STRICT_IMPL(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_IMPL_F(TRANSFORM_STRICT##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_STRICT_CHECK(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_CHECK_F(TRANSFORM_STRICT##_##OP_ENUM_ENTRY##_##ENGINE)

#define DECLARE_PLATFORM_TRANSFORM_SAME(OP_ENUM_ENTRY, ENGINE) \
  DECLARE_PLATFORM_LEGACY_F(TRANSFORM_SAME, transform::SameOps::OP_ENUM_ENTRY, ENGINE, \
                            TRANSFORM_SAME##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_SAME_IMPL(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_IMPL_F(TRANSFORM_SAME##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_SAME_CHECK(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_CHECK_F(TRANSFORM_SAME##_##OP_ENUM_ENTRY##_##ENGINE)

#define DECLARE_PLATFORM_TRANSFORM_FLOAT(OP_ENUM_ENTRY, ENGINE) \
  DECLARE_PLATFORM_LEGACY_F(TRANSFORM_FLOAT, transform::FloatOps::OP_ENUM_ENTRY, ENGINE, \
                            TRANSFORM_FLOAT##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_FLOAT_IMPL(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_IMPL_F(TRANSFORM_FLOAT##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_TRANSFORM_FLOAT_CHECK(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_CHECK_F(TRANSFORM_FLOAT##_##OP_ENUM_ENTRY##_##ENGINE)

// Full reduce3 to a scalar (CPU execReduce3Scalar). The helper's Context carries
// x as input 0, y as input 1 and the scalar z as output 0; admission
// (OpRegistrator::tryInvokeHelperLegacyReduce3) guarantees packed x/y of the same
// shape, order and FLOAT32/DOUBLE dtype, a same-dtype length-1 z, host buffers
// and no overlap.
#define DECLARE_PLATFORM_REDUCE3(OP_ENUM_ENTRY, ENGINE) \
  DECLARE_PLATFORM_LEGACY_F(REDUCE3, sd::reduce3::Ops::OP_ENUM_ENTRY, ENGINE, REDUCE3##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_REDUCE3_IMPL(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_IMPL_F(REDUCE3##_##OP_ENUM_ENTRY##_##ENGINE)
#define PLATFORM_REDUCE3_CHECK(OP_ENUM_ENTRY, ENGINE) \
  PLATFORM_LEGACY_CHECK_F(REDUCE3##_##OP_ENUM_ENTRY##_##ENGINE)

#endif  // SD_PLATFORM_BOILERPLATE_H
