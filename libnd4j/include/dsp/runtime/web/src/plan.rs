/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! Binary `SDWP` v1 plan codec — byte-for-byte mirror of
//! `libnd4j/include/graph/webgpu/WebPlanFormat.h` and `WebPlanFormat.cpp`.

use thiserror::Error;

pub const SDWP_MAGIC: [u8; 4] = *b"SDWP";
pub const SDWP_VERSION: u32 = 1;
pub const SDWP_NO_COLOR: u32 = 0xFFFF_FFFF;
pub const SDWP_NO_BINDING: u32 = 0xFFFF_FFFF;

pub const FLAG_REQUIRES_SHADER_F16: u32 = 1 << 0;
pub const FLAG_REQUIRES_SUBGROUPS: u32 = 1 << 1;

#[derive(Debug, Error)]
pub enum PlanError {
    #[error("SDWP invalid format: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WebBufferKind {
    ExternalInput = 0,
    ExternalOutput = 1,
    WeightSlab = 2,
    IntermediateArena = 3,
    Uniform = 4,
    KvState = 5,
    RecurrentState = 6,
}

impl TryFrom<u8> for WebBufferKind {
    type Error = PlanError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::ExternalInput),
            1 => Ok(Self::ExternalOutput),
            2 => Ok(Self::WeightSlab),
            3 => Ok(Self::IntermediateArena),
            4 => Ok(Self::Uniform),
            5 => Ok(Self::KvState),
            6 => Ok(Self::RecurrentState),
            _ => Err(PlanError::Invalid(format!("unknown WebBufferKind {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WebDType {
    Unknown = 0,
    Bool = 1,
    Float16 = 2,
    BFloat16 = 3,
    Float32 = 4,
    Double = 5,
    Int8 = 6,
    Int16 = 7,
    Int32 = 8,
    Int64 = 9,
    Uint8 = 10,
    Uint16 = 11,
    Uint32 = 12,
    Uint64 = 13,
    Float8 = 14,
    Float8E5M2 = 15,
}

impl TryFrom<u8> for WebDType {
    type Error = PlanError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::Bool),
            2 => Ok(Self::Float16),
            3 => Ok(Self::BFloat16),
            4 => Ok(Self::Float32),
            5 => Ok(Self::Double),
            6 => Ok(Self::Int8),
            7 => Ok(Self::Int16),
            8 => Ok(Self::Int32),
            9 => Ok(Self::Int64),
            10 => Ok(Self::Uint8),
            11 => Ok(Self::Uint16),
            12 => Ok(Self::Uint32),
            13 => Ok(Self::Uint64),
            14 => Ok(Self::Float8),
            15 => Ok(Self::Float8E5M2),
            _ => Err(PlanError::Invalid(format!("unknown WebDType {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WebWeightStorage {
    SdzEntryRange = 0,
    InlineBytes = 1,
}

impl TryFrom<u8> for WebWeightStorage {
    type Error = PlanError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::SdzEntryRange),
            1 => Ok(Self::InlineBytes),
            _ => Err(PlanError::Invalid(format!("unknown WebWeightStorage {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WebShaderFormat {
    Wgsl = 0,
    Spirv = 1,
}

impl TryFrom<u8> for WebShaderFormat {
    type Error = PlanError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Wgsl),
            1 => Ok(Self::Spirv),
            _ => Err(PlanError::Invalid(format!("unknown WebShaderFormat {v}"))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WebShaderBindingKind {
    StorageReadOnly = 0,
    StorageReadWrite = 1,
    Uniform = 2,
}

impl TryFrom<u8> for WebShaderBindingKind {
    type Error = PlanError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::StorageReadOnly),
            1 => Ok(Self::StorageReadWrite),
            2 => Ok(Self::Uniform),
            _ => Err(PlanError::Invalid(format!(
                "unknown WebShaderBindingKind {v}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebBufferDesc {
    pub id: u32,
    pub kind: WebBufferKind,
    pub dtype: WebDType,
    pub color_id: u32,
    pub byte_size: u64,
    pub name: String,
    pub shape: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebWeightDesc {
    pub target_buffer_id: u32,
    pub target_offset: u64,
    pub byte_length: u64,
    pub dtype: WebDType,
    pub storage_kind: WebWeightStorage,
    pub sdz_entry_name: String,
    pub sdz_entry_offset: u64,
    pub inline_bytes: Vec<u8>,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebShaderBindingDesc {
    pub binding: u32,
    pub kind: WebShaderBindingKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebShaderDesc {
    pub id: u32,
    pub format: WebShaderFormat,
    pub workgroup_size: [u32; 3],
    pub entry_point: String,
    pub artifact_path: String,
    pub bindings: Vec<WebShaderBindingDesc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebDispatchBinding {
    pub binding: u32,
    pub buffer_id: u32,
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebStepDesc {
    GpuDispatch {
        shader_id: u32,
        workgroups: [u32; 3],
        bindings: Vec<WebDispatchBinding>,
        shape_table_binding: u32,
        shape_words: Vec<u32>,
    },
    CopyBuffer {
        src_buffer_id: u32,
        src_offset: u64,
        dst_buffer_id: u32,
        dst_offset: u64,
        byte_length: u64,
    },
    WriteUniform {
        dst_buffer_id: u32,
        dst_offset: u64,
        data: Vec<u8>,
    },
    WasmKernel {
        export_name: String,
        arg_buffers: Vec<u32>,
    },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WebPlan {
    pub flags: u32,
    pub buffers: Vec<WebBufferDesc>,
    pub weights: Vec<WebWeightDesc>,
    pub shaders: Vec<WebShaderDesc>,
    pub steps: Vec<WebStepDesc>,
}

impl WebPlan {
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1024);
        out.extend_from_slice(&SDWP_MAGIC);
        w_u32(&mut out, SDWP_VERSION);
        w_u32(&mut out, self.flags);
        w_u32(&mut out, self.buffers.len() as u32);
        w_u32(&mut out, self.weights.len() as u32);
        w_u32(&mut out, self.shaders.len() as u32);
        w_u32(&mut out, self.steps.len() as u32);

        for b in &self.buffers {
            w_u32(&mut out, b.id);
            out.push(b.kind as u8);
            out.push(b.dtype as u8);
            w_u32(&mut out, b.color_id);
            w_u64(&mut out, b.byte_size);
            w_str(&mut out, &b.name);
            w_u32(&mut out, b.shape.len() as u32);
            for &dim in &b.shape {
                w_u64(&mut out, dim as u64);
            }
        }

        for w in &self.weights {
            w_u32(&mut out, w.target_buffer_id);
            w_u64(&mut out, w.target_offset);
            w_u64(&mut out, w.byte_length);
            out.push(w.dtype as u8);
            out.push(w.storage_kind as u8);
            w_str(&mut out, &w.sdz_entry_name);
            w_u64(&mut out, w.sdz_entry_offset);
            w_bytes(&mut out, &w.inline_bytes);
            w_str(&mut out, &w.name);
        }

        for s in &self.shaders {
            w_u32(&mut out, s.id);
            out.push(s.format as u8);
            w_u32(&mut out, s.workgroup_size[0]);
            w_u32(&mut out, s.workgroup_size[1]);
            w_u32(&mut out, s.workgroup_size[2]);
            w_str(&mut out, &s.entry_point);
            w_str(&mut out, &s.artifact_path);
            w_u32(&mut out, s.bindings.len() as u32);
            for sb in &s.bindings {
                w_u32(&mut out, sb.binding);
                out.push(sb.kind as u8);
            }
        }

        for st in &self.steps {
            match st {
                WebStepDesc::GpuDispatch {
                    shader_id,
                    workgroups,
                    bindings,
                    shape_table_binding,
                    shape_words,
                } => {
                    out.push(0);
                    w_u32(&mut out, *shader_id);
                    w_u32(&mut out, workgroups[0]);
                    w_u32(&mut out, workgroups[1]);
                    w_u32(&mut out, workgroups[2]);
                    w_u32(&mut out, bindings.len() as u32);
                    for db in bindings {
                        w_u32(&mut out, db.binding);
                        w_u32(&mut out, db.buffer_id);
                        w_u64(&mut out, db.offset);
                        w_u64(&mut out, db.size);
                    }
                    w_u32(&mut out, *shape_table_binding);
                    w_u32(&mut out, shape_words.len() as u32);
                    for &word in shape_words {
                        w_u32(&mut out, word);
                    }
                }
                WebStepDesc::CopyBuffer {
                    src_buffer_id,
                    src_offset,
                    dst_buffer_id,
                    dst_offset,
                    byte_length,
                } => {
                    out.push(1);
                    w_u32(&mut out, *src_buffer_id);
                    w_u64(&mut out, *src_offset);
                    w_u32(&mut out, *dst_buffer_id);
                    w_u64(&mut out, *dst_offset);
                    w_u64(&mut out, *byte_length);
                }
                WebStepDesc::WriteUniform {
                    dst_buffer_id,
                    dst_offset,
                    data,
                } => {
                    out.push(2);
                    w_u32(&mut out, *dst_buffer_id);
                    w_u64(&mut out, *dst_offset);
                    w_bytes(&mut out, data);
                }
                WebStepDesc::WasmKernel {
                    export_name,
                    arg_buffers,
                } => {
                    out.push(3);
                    w_str(&mut out, export_name);
                    w_u32(&mut out, arg_buffers.len() as u32);
                    for &id in arg_buffers {
                        w_u32(&mut out, id);
                    }
                }
            }
        }

        out
    }

    pub fn deserialize(data: &[u8]) -> Result<Self, PlanError> {
        let mut r = Reader::new(data);
        let magic = r.read_exact(4)?;
        if magic != SDWP_MAGIC {
            return Err(PlanError::Invalid("invalid SDWP magic".into()));
        }
        let version = r.read_u32()?;
        if version != SDWP_VERSION {
            return Err(PlanError::Invalid(format!(
                "unsupported SDWP version {version}"
            )));
        }
        let flags = r.read_u32()?;
        let num_buffers = r.read_u32()? as usize;
        let num_weights = r.read_u32()? as usize;
        let num_shaders = r.read_u32()? as usize;
        let num_steps = r.read_u32()? as usize;

        let mut buffers = Vec::with_capacity(num_buffers);
        for _ in 0..num_buffers {
            let id = r.read_u32()?;
            let kind = WebBufferKind::try_from(r.read_u8()?)?;
            let dtype = WebDType::try_from(r.read_u8()?)?;
            let color_id = r.read_u32()?;
            let byte_size = r.read_u64()?;
            let name = r.read_string()?;
            let rank = r.read_u32()? as usize;
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(r.read_u64()? as i64);
            }
            buffers.push(WebBufferDesc {
                id,
                kind,
                dtype,
                color_id,
                byte_size,
                name,
                shape,
            });
        }

        let mut weights = Vec::with_capacity(num_weights);
        for _ in 0..num_weights {
            let target_buffer_id = r.read_u32()?;
            let target_offset = r.read_u64()?;
            let byte_length = r.read_u64()?;
            let dtype = WebDType::try_from(r.read_u8()?)?;
            let storage_kind = WebWeightStorage::try_from(r.read_u8()?)?;
            let sdz_entry_name = r.read_string()?;
            let sdz_entry_offset = r.read_u64()?;
            let inline_bytes = r.read_bytes()?;
            let name = r.read_string()?;
            weights.push(WebWeightDesc {
                target_buffer_id,
                target_offset,
                byte_length,
                dtype,
                storage_kind,
                sdz_entry_name,
                sdz_entry_offset,
                inline_bytes,
                name,
            });
        }

        let mut shaders = Vec::with_capacity(num_shaders);
        for _ in 0..num_shaders {
            let id = r.read_u32()?;
            let format = WebShaderFormat::try_from(r.read_u8()?)?;
            let workgroup_size = [r.read_u32()?, r.read_u32()?, r.read_u32()?];
            let entry_point = r.read_string()?;
            let artifact_path = r.read_string()?;
            let num_bindings = r.read_u32()? as usize;
            let mut bindings = Vec::with_capacity(num_bindings);
            for _ in 0..num_bindings {
                let binding = r.read_u32()?;
                let kind = WebShaderBindingKind::try_from(r.read_u8()?)?;
                bindings.push(WebShaderBindingDesc { binding, kind });
            }
            shaders.push(WebShaderDesc {
                id,
                format,
                workgroup_size,
                entry_point,
                artifact_path,
                bindings,
            });
        }

        let mut steps = Vec::with_capacity(num_steps);
        for _ in 0..num_steps {
            match r.read_u8()? {
                0 => {
                    let shader_id = r.read_u32()?;
                    let workgroups = [r.read_u32()?, r.read_u32()?, r.read_u32()?];
                    let num_bindings = r.read_u32()? as usize;
                    let mut bindings = Vec::with_capacity(num_bindings);
                    for _ in 0..num_bindings {
                        bindings.push(WebDispatchBinding {
                            binding: r.read_u32()?,
                            buffer_id: r.read_u32()?,
                            offset: r.read_u64()?,
                            size: r.read_u64()?,
                        });
                    }
                    let shape_table_binding = r.read_u32()?;
                    let num_words = r.read_u32()? as usize;
                    let mut shape_words = Vec::with_capacity(num_words);
                    for _ in 0..num_words {
                        shape_words.push(r.read_u32()?);
                    }
                    steps.push(WebStepDesc::GpuDispatch {
                        shader_id,
                        workgroups,
                        bindings,
                        shape_table_binding,
                        shape_words,
                    });
                }
                1 => steps.push(WebStepDesc::CopyBuffer {
                    src_buffer_id: r.read_u32()?,
                    src_offset: r.read_u64()?,
                    dst_buffer_id: r.read_u32()?,
                    dst_offset: r.read_u64()?,
                    byte_length: r.read_u64()?,
                }),
                2 => steps.push(WebStepDesc::WriteUniform {
                    dst_buffer_id: r.read_u32()?,
                    dst_offset: r.read_u64()?,
                    data: r.read_bytes()?,
                }),
                3 => {
                    let export_name = r.read_string()?;
                    let num_args = r.read_u32()? as usize;
                    let mut arg_buffers = Vec::with_capacity(num_args);
                    for _ in 0..num_args {
                        arg_buffers.push(r.read_u32()?);
                    }
                    steps.push(WebStepDesc::WasmKernel {
                        export_name,
                        arg_buffers,
                    });
                }
                other => return Err(PlanError::Invalid(format!("unknown WebStepKind {other}"))),
            }
        }

        Ok(Self {
            flags,
            buffers,
            weights,
            shaders,
            steps,
        })
    }
}

fn w_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn w_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn w_str(out: &mut Vec<u8>, s: &str) {
    w_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn w_bytes(out: &mut Vec<u8>, b: &[u8]) {
    w_u32(out, b.len() as u32);
    out.extend_from_slice(b);
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], PlanError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| PlanError::Invalid("offset overflow".into()))?;
        if end > self.data.len() {
            return Err(PlanError::Invalid("unexpected EOF".into()));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, PlanError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, PlanError> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, PlanError> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>, PlanError> {
        let len = self.read_u32()? as usize;
        Ok(self.read_exact(len)?.to_vec())
    }

    fn read_string(&mut self) -> Result<String, PlanError> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes).map_err(|e| PlanError::Invalid(format!("invalid UTF-8: {e}")))
    }
}
