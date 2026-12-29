/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//! ZIP64 `.sdz` and `.sdnb` container reader with zero-RAM-duplication byte-range streaming.
//!
//! Matches `libnd4j/include/graph/impl/SdzReader.cpp` and `SdnbReader.cpp`:
//! - Full ZIP64 support (`0x07064b50` locator, `0x06064b50` EOCD64, `0x0001` extra field)
//! - `STORED` (method 0) entries are directly byte-range addressable (`read_entry_range`) so
//!   multi-GB `.sdnb` weight shards stream in chunks straight to `GPUBuffer`s via `write_buffer`
//! - `DEFLATE` (method 8) supported for small metadata/plan/shader entries
//! - 32-byte big-endian `SDNB` header parsing (`MAGIC="SDNB"`, version, manifest/metadata offsets)

use std::collections::HashMap;
use std::future::Future;
use std::io::Read;
use std::pin::Pin;
use std::sync::Arc;
use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const ZIP_CD_SIG: u32 = 0x0201_4b50;
const ZIP_LOCAL_SIG: u32 = 0x0403_4b50;

pub const ZIP_METHOD_STORED: u16 = 0;
pub const ZIP_METHOD_DEFLATE: u16 = 8;

pub const SDNB_MAGIC: [u8; 4] = *b"SDNB";
pub const SDNB_HEADER_SIZE: u64 = 32;

#[derive(Debug, Error)]
pub enum SdzError {
    #[error("I/O error: {0}")]
    Io(String),
    #[error("invalid ZIP/SDZ archive: {0}")]
    InvalidArchive(String),
    #[error("entry not found in SDZ archive: {0}")]
    EntryNotFound(String),
    #[error("entry '{0}' is compressed (method {1}); STORED (method 0) required for range streaming")]
    NotStored(String, u16),
    #[error("range [{1}..{2}) out of bounds for entry '{0}' (len {3})")]
    RangeOutOfBounds(String, u64, u64, u64),
    #[error("invalid SDNB header: {0}")]
    InvalidSdnb(String),
}

/// Random-access byte source backing an `.sdz` archive (local file, in-memory buffer, or OPFS/Range).
pub trait ByteRangeSource: Send + Sync {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn read_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), SdzError>;
}

/// Async random-access byte source (e.g., browser HTTP `Range: bytes=...` or `File.slice()`).
/// Allows streaming multi-GB `.sdz` archives straight into WebGPU without allocating one
/// monolithic `ArrayBuffer` or exceeding WASM32 linear memory.
pub type RangeFuture<'a> = Pin<Box<dyn Future<Output = Result<Vec<u8>, SdzError>> + 'a>>;

pub trait AsyncByteRangeSource {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn read_range<'a>(&'a self, offset: u64, len: usize) -> RangeFuture<'a>;
}

/// Bounded sliding-window reader over an [`AsyncByteRangeSource`].
/// Coalesces many small reads (ZIP local headers, 60+ `.spv` shaders, 1D norm/bias tensors)
/// into bounded sequential range fetches (e.g. 16 MiB) while keeping peak RAM strictly bounded.
pub struct BufferedAsyncRangeReader<'a> {
    source: &'a dyn AsyncByteRangeSource,
    total_len: u64,
    window_cap: usize,
    win_start: u64,
    win_buf: Vec<u8>,
}

impl<'a> BufferedAsyncRangeReader<'a> {
    pub fn new(source: &'a dyn AsyncByteRangeSource, window_cap: usize) -> Self {
        Self {
            source,
            total_len: source.len(),
            window_cap: window_cap.max(64 * 1024),
            win_start: 0,
            win_buf: Vec::new(),
        }
    }

    pub fn len(&self) -> u64 {
        self.total_len
    }

    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    pub async fn read_exact(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, SdzError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| SdzError::InvalidArchive("byte range overflow".into()))?;
        if end > self.total_len {
            return Err(SdzError::InvalidArchive(format!(
                "read [{offset}..{end}) past end of archive ({})",
                self.total_len
            )));
        }

        // Fast hit in active sliding window.
        let win_end = self.win_start + self.win_buf.len() as u64;
        if !self.win_buf.is_empty() && offset >= self.win_start && end <= win_end {
            let rel = (offset - self.win_start) as usize;
            return Ok(self.win_buf[rel..rel + len].to_vec());
        }

        // Requests larger than window_cap bypass the cache so we never hold two huge buffers.
        if len > self.window_cap {
            self.win_buf.clear();
            let got = self.source.read_range(offset, len).await?;
            if got.len() < len {
                return Err(SdzError::Io(format!(
                    "short range read at {offset}: expected {len}, got {}",
                    got.len()
                )));
            }
            return Ok(got[..len].to_vec());
        }

        // Refill bounded window starting at `offset`. Drop old window first so peak RAM stays <= window_cap.
        self.win_buf.clear();
        self.win_buf.shrink_to(0);
        let fetch_len = (self.total_len - offset).min(self.window_cap as u64) as usize;
        let fetched = self.source.read_range(offset, fetch_len).await?;
        if fetched.len() < len {
            return Err(SdzError::Io(format!(
                "short range read at {offset}: expected >= {len}, got {}",
                fetched.len()
            )));
        }
        self.win_start = offset;
        self.win_buf = fetched;
        Ok(self.win_buf[..len].to_vec())
    }
}

/// Async ZIP64 `.sdz` entry index backed by a [`BufferedAsyncRangeReader`].
pub struct AsyncSdzArchive {
    entries: HashMap<String, SdzEntryMeta>,
    resolved_offsets: HashMap<String, u64>,
}

impl AsyncSdzArchive {
    pub async fn open(reader: &mut BufferedAsyncRangeReader<'_>) -> Result<Self, SdzError> {
        let total_len = reader.len();
        if total_len < 22 {
            return Err(SdzError::InvalidArchive("archive smaller than ZIP EOCD".into()));
        }

        let tail_len = total_len.min(65535 + 22 + 20) as usize;
        let tail_start = total_len - tail_len as u64;
        let tail = reader.read_exact(tail_start, tail_len).await?;

        let eocd_rel = (0..=tail_len - 22)
            .rev()
            .find(|&pos| rd_u32(&tail, pos) == ZIP_EOCD_SIG)
            .ok_or_else(|| SdzError::InvalidArchive("ZIP EOCD signature not found".into()))?;

        let mut num_entries = rd_u16(&tail, eocd_rel + 10) as u64;
        let mut cd_size = rd_u32(&tail, eocd_rel + 12) as u64;
        let mut cd_offset = rd_u32(&tail, eocd_rel + 16) as u64;

        if eocd_rel >= 20 && rd_u32(&tail, eocd_rel - 20) == ZIP64_LOCATOR_SIG {
            let z64_eocd_offset = rd_u64(&tail, eocd_rel - 20 + 8);
            let z64_eocd = reader.read_exact(z64_eocd_offset, 56).await?;
            if rd_u32(&z64_eocd, 0) != ZIP64_EOCD_SIG {
                return Err(SdzError::InvalidArchive("invalid ZIP64 EOCD signature".into()));
            }
            num_entries = rd_u64(&z64_eocd, 32);
            cd_size = rd_u64(&z64_eocd, 40);
            cd_offset = rd_u64(&z64_eocd, 48);
        }

        if cd_offset
            .checked_add(cd_size)
            .map(|end| end > total_len)
            .unwrap_or(true)
        {
            return Err(SdzError::InvalidArchive("central directory exceeds archive size".into()));
        }

        let cd = reader.read_exact(cd_offset, cd_size as usize).await?;
        let mut entries = HashMap::with_capacity(num_entries as usize);
        let mut pos = 0usize;
        while pos + 46 <= cd.len() {
            if rd_u32(&cd, pos) != ZIP_CD_SIG {
                break;
            }
            let compression = rd_u16(&cd, pos + 10);
            let raw_comp = rd_u32(&cd, pos + 20);
            let raw_uncomp = rd_u32(&cd, pos + 24);
            let name_len = rd_u16(&cd, pos + 28) as usize;
            let extra_len = rd_u16(&cd, pos + 30) as usize;
            let comment_len = rd_u16(&cd, pos + 32) as usize;
            let raw_local_off = rd_u32(&cd, pos + 42);

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let next_pos = extra_start + extra_len + comment_len;
            if next_pos > cd.len() {
                return Err(SdzError::InvalidArchive("truncated central directory entry".into()));
            }

            let name = String::from_utf8(cd[name_start..extra_start].to_vec())
                .map_err(|e| SdzError::InvalidArchive(format!("non-UTF8 entry name: {e}")))?;
            if name.starts_with('/') || name.contains("..") {
                return Err(SdzError::InvalidArchive(format!(
                    "unsafe ZIP entry path: {name}"
                )));
            }

            let mut compressed_size = raw_comp as u64;
            let mut uncompressed_size = raw_uncomp as u64;
            let mut local_header_offset = raw_local_off as u64;
            if raw_comp == 0xFFFF_FFFF || raw_uncomp == 0xFFFF_FFFF || raw_local_off == 0xFFFF_FFFF
            {
                parse_zip64_extra(
                    &cd[extra_start..extra_start + extra_len],
                    raw_uncomp,
                    raw_comp,
                    raw_local_off,
                    &mut uncompressed_size,
                    &mut compressed_size,
                    &mut local_header_offset,
                )?;
            }

            entries.insert(
                name.clone(),
                SdzEntryMeta {
                    name,
                    compression,
                    compressed_size,
                    uncompressed_size,
                    local_header_offset,
                    data_offset: 0, // resolved lazily on first read via local header
                },
            );
            pos = next_pos;
        }

        Ok(Self {
            entries,
            resolved_offsets: HashMap::new(),
        })
    }

    pub fn entry(&self, name: &str) -> Option<&SdzEntryMeta> {
        self.entries.get(name)
    }

    pub fn entry_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.entries.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    async fn resolve_data_offset(
        &mut self,
        reader: &mut BufferedAsyncRangeReader<'_>,
        name: &str,
    ) -> Result<u64, SdzError> {
        if let Some(&off) = self.resolved_offsets.get(name) {
            return Ok(off);
        }
        let meta = self
            .entries
            .get(name)
            .ok_or_else(|| SdzError::EntryNotFound(name.to_string()))?;
        let local_hdr = reader.read_exact(meta.local_header_offset, 30).await?;
        if rd_u32(&local_hdr, 0) != ZIP_LOCAL_SIG {
            return Err(SdzError::InvalidArchive(format!(
                "invalid local file header for '{name}'"
            )));
        }
        let local_name_len = rd_u16(&local_hdr, 26) as u64;
        let local_extra_len = rd_u16(&local_hdr, 28) as u64;
        let data_offset = meta.local_header_offset + 30 + local_name_len + local_extra_len;
        if data_offset
            .checked_add(meta.compressed_size)
            .map(|end| end > reader.len())
            .unwrap_or(true)
        {
            return Err(SdzError::InvalidArchive(format!(
                "entry '{name}' data exceeds archive bounds"
            )));
        }
        self.resolved_offsets.insert(name.to_string(), data_offset);
        Ok(data_offset)
    }

    pub async fn read_entry_all(
        &mut self,
        reader: &mut BufferedAsyncRangeReader<'_>,
        name: &str,
    ) -> Result<Vec<u8>, SdzError> {
        let (compression, compressed_size, uncompressed_size) = {
            let meta = self
                .entries
                .get(name)
                .ok_or_else(|| SdzError::EntryNotFound(name.to_string()))?;
            (meta.compression, meta.compressed_size, meta.uncompressed_size)
        };
        let data_offset = self.resolve_data_offset(reader, name).await?;
        let raw = reader.read_exact(data_offset, compressed_size as usize).await?;
        match compression {
            ZIP_METHOD_STORED => Ok(raw),
            ZIP_METHOD_DEFLATE => {
                let mut decoder = flate2::read::DeflateDecoder::new(&raw[..]);
                let mut out = Vec::with_capacity(uncompressed_size as usize);
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| SdzError::InvalidArchive(format!("DEFLATE error on '{name}': {e}")))?;
                Ok(out)
            }
            other => Err(SdzError::InvalidArchive(format!(
                "unsupported ZIP compression method {other} for '{name}'"
            ))),
        }
    }

    pub async fn read_stored_range(
        &mut self,
        reader: &mut BufferedAsyncRangeReader<'_>,
        name: &str,
        offset_in_entry: u64,
        len: usize,
    ) -> Result<Vec<u8>, SdzError> {
        let (compression, uncompressed_size) = {
            let meta = self
                .entries
                .get(name)
                .ok_or_else(|| SdzError::EntryNotFound(name.to_string()))?;
            (meta.compression, meta.uncompressed_size)
        };
        if compression != ZIP_METHOD_STORED {
            return Err(SdzError::NotStored(name.to_string(), compression));
        }
        let end = offset_in_entry
            .checked_add(len as u64)
            .ok_or_else(|| SdzError::InvalidArchive("entry range overflow".into()))?;
        if end > uncompressed_size {
            return Err(SdzError::RangeOutOfBounds(
                name.to_string(),
                offset_in_entry,
                end,
                uncompressed_size,
            ));
        }
        let data_offset = self.resolve_data_offset(reader, name).await?;
        reader.read_exact(data_offset + offset_in_entry, len).await
    }
}

/// In-memory byte source (used in browsers for fetched buffers and unit tests).
#[derive(Clone)]
pub struct InMemorySdzSource {
    data: Arc<Vec<u8>>,
}

impl InMemorySdzSource {
    pub fn new(data: Vec<u8>) -> Self {
        Self {
            data: Arc::new(data),
        }
    }
}

impl ByteRangeSource for InMemorySdzSource {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), SdzError> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| SdzError::InvalidArchive("byte range overflow".into()))?;
        if end > self.data.len() as u64 {
            return Err(SdzError::InvalidArchive(format!(
                "read [{offset}..{end}) past end of buffer ({})",
                self.data.len()
            )));
        }
        dst.copy_from_slice(&self.data[offset as usize..end as usize]);
        Ok(())
    }
}

/// File-backed byte source for native execution (streams directly from disk without loading full file).
#[cfg(not(target_arch = "wasm32"))]
pub struct FileSdzSource {
    file: Mutex<File>,
    len: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileSdzSource {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SdzError> {
        let file = File::open(path.as_ref()).map_err(|e| SdzError::Io(e.to_string()))?;
        let len = file
            .metadata()
            .map_err(|e| SdzError::Io(e.to_string()))?
            .len();
        Ok(Self {
            file: Mutex::new(file),
            len,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteRangeSource for FileSdzSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_range(&self, offset: u64, dst: &mut [u8]) -> Result<(), SdzError> {
        let mut guard = self
            .file
            .lock()
            .map_err(|_| SdzError::Io("file mutex poisoned".into()))?;
        guard
            .seek(SeekFrom::Start(offset))
            .map_err(|e| SdzError::Io(e.to_string()))?;
        guard
            .read_exact(dst)
            .map_err(|e| SdzError::Io(e.to_string()))
    }
}

#[derive(Debug, Clone)]
pub struct SdzEntryMeta {
    pub name: String,
    pub compression: u16,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
    pub data_offset: u64,
}

/// 32-byte big-endian SDNB header (matches `SameDiffSerializer.java` / `SdnbReader.cpp:350-356`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdnbHeader {
    pub version: i32,
    pub manifest_offset: u64,
    pub manifest_length: u64,
    pub metadata_offset: u64,
}

impl SdnbHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self, SdzError> {
        if bytes.len() < SDNB_HEADER_SIZE as usize {
            return Err(SdzError::InvalidSdnb("header shorter than 32 bytes".into()));
        }
        if bytes[0..4] != SDNB_MAGIC {
            return Err(SdzError::InvalidSdnb("missing 'SDNB' magic".into()));
        }
        let version = i32::from_be_bytes(bytes[4..8].try_into().unwrap());
        let manifest_offset = i64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let manifest_length = i64::from_be_bytes(bytes[16..24].try_into().unwrap());
        let metadata_offset = i64::from_be_bytes(bytes[24..32].try_into().unwrap());
        if manifest_offset < 0 || manifest_length < 0 || metadata_offset < 0 {
            return Err(SdzError::InvalidSdnb("negative offset/length in SDNB header".into()));
        }
        Ok(Self {
            version,
            manifest_offset: manifest_offset as u64,
            manifest_length: manifest_length as u64,
            metadata_offset: metadata_offset as u64,
        })
    }

    pub fn encode(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&SDNB_MAGIC);
        out[4..8].copy_from_slice(&self.version.to_be_bytes());
        out[8..16].copy_from_slice(&(self.manifest_offset as i64).to_be_bytes());
        out[16..24].copy_from_slice(&(self.manifest_length as i64).to_be_bytes());
        out[24..32].copy_from_slice(&(self.metadata_offset as i64).to_be_bytes());
        out
    }
}

pub struct SdzArchive {
    source: Arc<dyn ByteRangeSource>,
    entries: HashMap<String, SdzEntryMeta>,
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl SdzArchive {
    pub fn open(source: Arc<dyn ByteRangeSource>) -> Result<Self, SdzError> {
        let total_len = source.len();
        if total_len < 22 {
            return Err(SdzError::InvalidArchive("archive smaller than ZIP EOCD".into()));
        }

        // Read up to tail 65557 bytes (22-byte EOCD + max 65535-byte comment + 20-byte ZIP64 locator).
        let tail_len = total_len.min(65535 + 22 + 20) as usize;
        let tail_start = total_len - tail_len as u64;
        let mut tail = vec![0u8; tail_len];
        source.read_range(tail_start, &mut tail)?;

        let eocd_rel = (0..=tail_len - 22)
            .rev()
            .find(|&pos| rd_u32(&tail, pos) == ZIP_EOCD_SIG)
            .ok_or_else(|| SdzError::InvalidArchive("ZIP EOCD signature not found".into()))?;

        let raw_entries = rd_u16(&tail, eocd_rel + 10) as u64;
        let raw_cd_size = rd_u32(&tail, eocd_rel + 12) as u64;
        let raw_cd_offset = rd_u32(&tail, eocd_rel + 16) as u64;

        let mut num_entries = raw_entries;
        let mut cd_size = raw_cd_size;
        let mut cd_offset = raw_cd_offset;

        // Check for ZIP64 End of Central Directory Locator right before classic EOCD.
        if eocd_rel >= 20 && rd_u32(&tail, eocd_rel - 20) == ZIP64_LOCATOR_SIG {
            let z64_eocd_offset = rd_u64(&tail, eocd_rel - 20 + 8);
            let mut z64_eocd = [0u8; 56];
            source.read_range(z64_eocd_offset, &mut z64_eocd)?;
            if rd_u32(&z64_eocd, 0) != ZIP64_EOCD_SIG {
                return Err(SdzError::InvalidArchive("invalid ZIP64 EOCD signature".into()));
            }
            num_entries = rd_u64(&z64_eocd, 32);
            cd_size = rd_u64(&z64_eocd, 40);
            cd_offset = rd_u64(&z64_eocd, 48);
        }

        if cd_offset
            .checked_add(cd_size)
            .map(|end| end > total_len)
            .unwrap_or(true)
        {
            return Err(SdzError::InvalidArchive("central directory exceeds archive size".into()));
        }

        let mut cd = vec![0u8; cd_size as usize];
        source.read_range(cd_offset, &mut cd)?;

        let mut entries = HashMap::with_capacity(num_entries as usize);
        let mut pos = 0usize;
        while pos + 46 <= cd.len() {
            if rd_u32(&cd, pos) != ZIP_CD_SIG {
                break;
            }
            let compression = rd_u16(&cd, pos + 10);
            let raw_comp = rd_u32(&cd, pos + 20);
            let raw_uncomp = rd_u32(&cd, pos + 24);
            let name_len = rd_u16(&cd, pos + 28) as usize;
            let extra_len = rd_u16(&cd, pos + 30) as usize;
            let comment_len = rd_u16(&cd, pos + 32) as usize;
            let raw_local_off = rd_u32(&cd, pos + 42);

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let next_pos = extra_start + extra_len + comment_len;
            if next_pos > cd.len() {
                return Err(SdzError::InvalidArchive("truncated central directory entry".into()));
            }

            let name = String::from_utf8(cd[name_start..extra_start].to_vec())
                .map_err(|e| SdzError::InvalidArchive(format!("non-UTF8 entry name: {e}")))?;

            // Guard against path traversal.
            if name.starts_with('/') || name.contains("..") {
                return Err(SdzError::InvalidArchive(format!(
                    "unsafe ZIP entry path: {name}"
                )));
            }

            let mut compressed_size = raw_comp as u64;
            let mut uncompressed_size = raw_uncomp as u64;
            let mut local_header_offset = raw_local_off as u64;

            if raw_comp == 0xFFFF_FFFF || raw_uncomp == 0xFFFF_FFFF || raw_local_off == 0xFFFF_FFFF
            {
                parse_zip64_extra(
                    &cd[extra_start..extra_start + extra_len],
                    raw_uncomp,
                    raw_comp,
                    raw_local_off,
                    &mut uncompressed_size,
                    &mut compressed_size,
                    &mut local_header_offset,
                )?;
            }

            // Read 30-byte local header to resolve exact payload offset.
            let mut local_hdr = [0u8; 30];
            source.read_range(local_header_offset, &mut local_hdr)?;
            if rd_u32(&local_hdr, 0) != ZIP_LOCAL_SIG {
                return Err(SdzError::InvalidArchive(format!(
                    "invalid local file header for '{name}'"
                )));
            }
            let local_name_len = rd_u16(&local_hdr, 26) as u64;
            let local_extra_len = rd_u16(&local_hdr, 28) as u64;
            let data_offset = local_header_offset + 30 + local_name_len + local_extra_len;
            if data_offset
                .checked_add(compressed_size)
                .map(|end| end > total_len)
                .unwrap_or(true)
            {
                return Err(SdzError::InvalidArchive(format!(
                    "entry '{name}' data exceeds archive bounds"
                )));
            }

            entries.insert(
                name.clone(),
                SdzEntryMeta {
                    name,
                    compression,
                    compressed_size,
                    uncompressed_size,
                    local_header_offset,
                    data_offset,
                },
            );
            pos = next_pos;
        }

        Ok(Self { source, entries })
    }

    pub fn entry(&self, name: &str) -> Option<&SdzEntryMeta> {
        self.entries.get(name)
    }

    pub fn entry_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.entries.keys().map(|s| s.as_str()).collect();
        names.sort_unstable();
        names
    }

    /// Read an entire entry (supports both `STORED` and `DEFLATE`). Intended for metadata/plan/shaders.
    pub fn read_entry_all(&self, name: &str) -> Result<Vec<u8>, SdzError> {
        let meta = self
            .entries
            .get(name)
            .ok_or_else(|| SdzError::EntryNotFound(name.to_string()))?;
        let mut raw = vec![0u8; meta.compressed_size as usize];
        self.source.read_range(meta.data_offset, &mut raw)?;

        match meta.compression {
            ZIP_METHOD_STORED => Ok(raw),
            ZIP_METHOD_DEFLATE => {
                let mut decoder = flate2::read::DeflateDecoder::new(&raw[..]);
                let mut out = Vec::with_capacity(meta.uncompressed_size as usize);
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| SdzError::InvalidArchive(format!("DEFLATE error on '{name}': {e}")))?;
                Ok(out)
            }
            other => Err(SdzError::InvalidArchive(format!(
                "unsupported ZIP compression method {other} for '{name}'"
            ))),
        }
    }

    /// Zero-extraction byte-range read from a `STORED` entry (used to stream `.sdnb` weight slices).
    pub fn read_stored_range(
        &self,
        name: &str,
        offset_in_entry: u64,
        dst: &mut [u8],
    ) -> Result<(), SdzError> {
        let meta = self
            .entries
            .get(name)
            .ok_or_else(|| SdzError::EntryNotFound(name.to_string()))?;
        if meta.compression != ZIP_METHOD_STORED {
            return Err(SdzError::NotStored(name.to_string(), meta.compression));
        }
        let end = offset_in_entry
            .checked_add(dst.len() as u64)
            .ok_or_else(|| SdzError::InvalidArchive("entry range overflow".into()))?;
        if end > meta.uncompressed_size {
            return Err(SdzError::RangeOutOfBounds(
                name.to_string(),
                offset_in_entry,
                end,
                meta.uncompressed_size,
            ));
        }
        self.source
            .read_range(meta.data_offset + offset_in_entry, dst)
    }

    /// Parse the 32-byte big-endian `SDNB` header of a `STORED` `.sdnb` shard without reading weights.
    pub fn read_sdnb_header(&self, entry_name: &str) -> Result<SdnbHeader, SdzError> {
        let mut hdr = [0u8; 32];
        self.read_stored_range(entry_name, 0, &mut hdr)?;
        SdnbHeader::parse(&hdr)
    }

    /// Returns true if the archive entry is an SDNB shard (either `.sdnb` suffix or starts with `SDNB` magic).
    pub fn is_sdnb_entry(&self, entry_name: &str) -> bool {
        if entry_name.ends_with(".sdnb") {
            return true;
        }
        let Some(meta) = self.entries.get(entry_name) else {
            return false;
        };
        if meta.uncompressed_size < 4 {
            return false;
        }
        if meta.compression == ZIP_METHOD_STORED {
            let mut magic = [0u8; 4];
            if self.read_stored_range(entry_name, 0, &mut magic).is_ok() {
                return &magic == b"SDNB";
            }
            return false;
        }
        if let Ok(bytes) = self.read_entry_all(entry_name) {
            return bytes.len() >= 4 && &bytes[0..4] == b"SDNB";
        }
        false
    }
}

fn parse_zip64_extra(
    extra: &[u8],
    raw_uncomp: u32,
    raw_comp: u32,
    raw_local_off: u32,
    uncomp: &mut u64,
    comp: &mut u64,
    local_off: &mut u64,
) -> Result<(), SdzError> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let id = rd_u16(extra, pos);
        let sz = rd_u16(extra, pos + 2) as usize;
        pos += 4;
        if pos + sz > extra.len() {
            return Err(SdzError::InvalidArchive("truncated ZIP64 extra field".into()));
        }
        if id == 0x0001 {
            let mut p = pos;
            let end = pos + sz;
            if raw_uncomp == 0xFFFF_FFFF {
                if p + 8 > end {
                    return Err(SdzError::InvalidArchive("short ZIP64 uncompressed size".into()));
                }
                *uncomp = rd_u64(extra, p);
                p += 8;
            }
            if raw_comp == 0xFFFF_FFFF {
                if p + 8 > end {
                    return Err(SdzError::InvalidArchive("short ZIP64 compressed size".into()));
                }
                *comp = rd_u64(extra, p);
                p += 8;
            }
            if raw_local_off == 0xFFFF_FFFF {
                if p + 8 > end {
                    return Err(SdzError::InvalidArchive("short ZIP64 local offset".into()));
                }
                *local_off = rd_u64(extra, p);
            }
            return Ok(());
        }
        pos += sz;
    }
    Err(SdzError::InvalidArchive("missing ZIP64 extra field 0x0001".into()))
}

/// Minimal `STORED`-entry ZIP/SDZ writer used by packagers and end-to-end tests.
pub struct SdzWriter {
    buf: Vec<u8>,
    central_dir: Vec<u8>,
    count: u16,
}

impl Default for SdzWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl SdzWriter {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            central_dir: Vec::new(),
            count: 0,
        }
    }

    pub fn add_stored(&mut self, name: &str, data: &[u8]) {
        let local_offset = self.buf.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;

        // Local file header
        self.buf.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
        self.buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // flags
        self.buf.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod time
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // mod date
        self.buf.extend_from_slice(&crc.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&name_len.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
        self.buf.extend_from_slice(name_bytes);
        self.buf.extend_from_slice(data);

        // Central directory entry
        self.central_dir.extend_from_slice(&ZIP_CD_SIG.to_le_bytes());
        self.central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
        self.central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // flags
        self.central_dir
            .extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // time
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // date
        self.central_dir.extend_from_slice(&crc.to_le_bytes());
        self.central_dir.extend_from_slice(&size.to_le_bytes());
        self.central_dir.extend_from_slice(&size.to_le_bytes());
        self.central_dir.extend_from_slice(&name_len.to_le_bytes());
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk start
        self.central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        self.central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        self.central_dir.extend_from_slice(&local_offset.to_le_bytes());
        self.central_dir.extend_from_slice(name_bytes);

        self.count += 1;
    }

    pub fn finish(mut self) -> Vec<u8> {
        let cd_offset = self.buf.len() as u32;
        let cd_size = self.central_dir.len() as u32;
        self.buf.extend_from_slice(&self.central_dir);

        // EOCD
        self.buf.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf.extend_from_slice(&self.count.to_le_bytes());
        self.buf.extend_from_slice(&self.count.to_le_bytes());
        self.buf.extend_from_slice(&cd_size.to_le_bytes());
        self.buf.extend_from_slice(&cd_offset.to_le_bytes());
        self.buf.extend_from_slice(&0u16.to_le_bytes());
        self.buf
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
