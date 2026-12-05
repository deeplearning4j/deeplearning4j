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

// The family hook registry: one #include per family that provides the
// FamilyStageDispatch.h hooks (familyStages / familyLaneTypes /
// admitFamilyStage / emitFamilyStage) for its FamilyTag<RowProgramKind::X>.
//
// FamilyStageDispatch.h includes this file once. Every TU that reaches
// RowDispatch.h (each lane, the census, RowDispatchStages.cpp) therefore sees
// the same overload set. A family absent from this list answers the default
// hooks: missingCentralProgramReason, and the op runs NATIVE.
//
// The hook headers live under graph/kernelspec/ and are named
// <Family>StageHooks.h. They are included here at namespace scope, after
// every RowDispatch.h type and the row_dispatch helpers up to admitStage.
// A hook header must NOT include RowDispatch.h itself. The family's shared
// templates (e.g. OrderTemplates.h) stay free of RowDispatch types, because
// native helpers include them too.
//
// Keep the list sorted by family name, one line per family. ProgramAdmission.h
// comes first: it holds the lane-fact traits and the table call that a hook's
// admission reads (ADR-0151 §7 STAGE 1).

#ifndef LIBND4J_KERNELSPEC_FAMILY_STAGE_HOOKS_H
#define LIBND4J_KERNELSPEC_FAMILY_STAGE_HOOKS_H

#include <graph/kernelspec/ProgramAdmission.h>

#include <graph/kernelspec/AttentionBpStageHooks.h>
#include <graph/kernelspec/AttentionStageHooks.h>
#include <graph/kernelspec/CarriedStageHooks.h>
#include <graph/kernelspec/CtcStageHooks.h>
#include <graph/kernelspec/IndependentCopyStageHooks.h>
#include <graph/kernelspec/IndexedWriteStageHooks.h>
#include <graph/kernelspec/KvCacheStageHooks.h>
#include <graph/kernelspec/LossStageHooks.h>
#include <graph/kernelspec/PagedKvAppendStageHooks.h>
#include <graph/kernelspec/RandomStageHooks.h>
#include <graph/kernelspec/ShapeConstantStageHooks.h>
#include <graph/kernelspec/ScanStageHooks.h>
#include <graph/kernelspec/SpatialTransformStageHooks.h>
#include <graph/kernelspec/TadSlotMoveStageHooks.h>
#include <graph/kernelspec/TokenStageHooks.h>
#include <graph/kernelspec/UpdaterStageHooks.h>
#include <graph/kernelspec/VisionEmbeddingMergeStageHooks.h>

#endif  // LIBND4J_KERNELSPEC_FAMILY_STAGE_HOOKS_H
