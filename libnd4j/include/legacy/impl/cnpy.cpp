/*******************************************************************************
 * The MIT License
 *
 * Copyright (c) Carl Rogers, 2011
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:

 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.

 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 ******************************************************************************/

// Copyright (C) 2011  Carl Rogers
// Released under MIT License
// license available in LICENSE file, or at http://www.opensource.org/licenses/mit-license.php

#include <cnpy/cnpy.h>
#include <types/types.h>

#include <climits>
#include <stdexcept>

namespace {
// Closes a file on every path out of a reader or writer, the exceptional ones included.
struct FileCloser {
  FILE *fp;
  ~FileCloser() {
    if (fp != nullptr) fclose(fp);
  }
};

// Frees the arrays an npz read loaded when the read fails: the map is returned by value, so nothing else could.
struct NpzReadGuard {
  cnpy::npz_t &arrays;
  bool complete;
  ~NpzReadGuard() {
    if (!complete) arrays.destruct();
  }
};

// Reads the local file header of the next npz entry and returns its name without the ".npy" suffix, leaving the
// file at the entry's npy data. Returns false at the central directory, which follows the last entry.
bool readNpzEntryName(FILE *fp, std::string &name) {
  unsigned char signature[4];
  if (fread(signature, sizeof(char), 4, fp) != 4) THROW_EXCEPTION("npz_load: failed fread");
  if (signature[0] != 'P' || signature[1] != 'K') THROW_EXCEPTION("npz_load: not a zip archive");
  if (signature[2] != 0x03 || signature[3] != 0x04) return false;

  unsigned char header[26];
  if (fread(header, sizeof(char), 26, fp) != 26) THROW_EXCEPTION("npz_load: failed fread");
  const unsigned int flags = header[2] | (header[3] << 8);
  const unsigned int method = header[4] | (header[5] << 8);
  // An entry is read in place as an npy file, which a deflated entry (numpy.savez_compressed) is not. An entry whose
  // sizes trail its data ends in a descriptor the next header read would stop at, dropping the remaining entries.
  if (method != 0) THROW_EXCEPTION("npz_load: compressed npz entries are not supported");
  if ((flags & 0x08) != 0) THROW_EXCEPTION("npz_load: npz entries with a trailing data descriptor are not supported");

  const unsigned int nameLength = header[22] | (header[23] << 8);
  const unsigned int extraLength = header[24] | (header[25] << 8);
  name.assign(nameLength, ' ');
  if (nameLength > 0 && fread(&name[0], sizeof(char), nameLength, fp) != nameLength)
    THROW_EXCEPTION("npz_load: failed fread");
  if (nameLength < 4 || name.compare(nameLength - 4, 4, ".npy") != 0) {
    std::string message = "npz_load: entry " + name + " is not an npy file";
    THROW_EXCEPTION(message.c_str());
  }
  name.resize(nameLength - 4);
  if (fseek(fp, extraLength, SEEK_CUR) != 0) THROW_EXCEPTION("npz_load: failed fseek");
  return true;
}

FILE *openOrThrow(const std::string &fname, const char *mode, const char *operation) {
  FILE *fp = fopen(fname.c_str(), mode);
  if (fp == nullptr) {
    std::string message = std::string(operation) + ": unable to open " + fname;
    THROW_EXCEPTION(message.c_str());
  }
  return fp;
}
}  // namespace

/**
 *
 * @return
 */
char cnpy::BigEndianTest() {
  unsigned char x[] = {1, 0};
  short y = *(short *)x;
  return y == 1 ? '<' : '>';
}

/**
 *
 * @param t
 * @return
 */
#ifdef __cpp_rtti
char cnpy::mapType(const std::type_info &t) {
  if (t == typeid(float)) return 'f';
  if (t == typeid(double)) return 'f';
  if (t == typeid(long double)) return 'f';

  if (t == typeid(int)) return 'i';
  if (t == typeid(char)) return 'i';
  if (t == typeid(short)) return 'i';
  if (t == typeid(long)) return 'i';
  if (t == typeid(long long)) return 'i';

  if (t == typeid(unsigned char)) return 'u';
  if (t == typeid(unsigned short)) return 'u';
  if (t == typeid(unsigned long)) return 'u';
  if (t == typeid(unsigned long long)) return 'u';
  if (t == typeid(unsigned int)) return 'u';

  if (t == typeid(bool)) return 'b';

  if (t == typeid(std::complex<float>)) return 'c';
  if (t == typeid(std::complex<double>)) return 'c';
  if (t == typeid(std::complex<long double>))
    return 'c';

  else
    return '?';
}
#endif

template <typename T>
char cnpy::mapType() {
  if (std::is_same<float16, T>::value) return 'f';
  if (std::is_same<float, T>::value) return 'f';
  if (std::is_same<double, T>::value) return 'f';
  if (std::is_same<long double, T>::value) return 'f';

  if (std::is_same<int, T>::value) return 'i';
  if (std::is_same<int8_t, T>::value) return 'i';
  if (std::is_same<signed char, T>::value) return 'i';
  if (std::is_same<char, T>::value) return 'i';
  if (std::is_same<short, T>::value) return 'i';
  if (std::is_same<long, T>::value) return 'i';
  if (std::is_same<long long, T>::value) return 'i';

  if (std::is_same<unsigned char, T>::value) return 'u';
  if (std::is_same<unsigned short, T>::value) return 'u';
  if (std::is_same<unsigned long, T>::value) return 'u';
  if (std::is_same<unsigned long long, T>::value) return 'u';
  if (std::is_same<unsigned int, T>::value) return 'u';

  if (std::is_same<bool, T>::value) return 'b';

  if (std::is_same<std::complex<float>, T>::value) return 'c';
  if (std::is_same<std::complex<double>, T>::value) return 'c';
  if (std::is_same<std::complex<long double>, T>::value)
    return 'c';

  else
    return '?';
}


sd::DataType cnpy::dataTypeFromHeader(char *data) {
  // read the preamble to make sure it looks like a header
  if (data == nullptr || data[0] != (char)0x93 || std::memcmp(data + 1, "NUMPY", 5) != 0 || data[6] != 0x01)
    THROW_EXCEPTION(
        "cnpy::dataTypeFromHeader() - provided pointer doesn't look like a pointer to numpy header");

  // The descriptor is found in the header, which is bounded by its stored length. Fixed offsets assumed 'descr' was
  // the first key and the size a single digit, which read '<f16' (float128) as FLOAT8.
  const size_t headerLength = static_cast<unsigned char>(data[8]) | (static_cast<unsigned char>(data[9]) << 8);
  const std::string header(data + 10, headerLength);
  const size_t descrAt = header.find("descr");
  if (descrAt == std::string::npos || descrAt + 11 >= header.size())
    THROW_EXCEPTION("cnpy::dataTypeFromHeader() - the numpy header has no descr entry");

  const char t = header[descrAt + 10];
  const int s = atoi(header.c_str() + descrAt + 11);

  switch (t) {
    case 'b':
      return s == 1 ? sd::DataType::BOOL : sd::DataType::UNKNOWN;
    case 'i':
      switch (s) {
        case 1:
          return sd::DataType::INT8;
        case 2:
          return sd::DataType::INT16;
        case 4:
          return sd::DataType::INT32;
        case 8:
          return sd::DataType::INT64;
        default:
          return sd::DataType::UNKNOWN;
      }
    case 'f':
      switch (s) {
        case 1:
          return sd::DataType::FLOAT8;
        case 2:
          return sd::DataType::HALF;
        case 4:
          return sd::DataType::FLOAT32;
        case 8:
          return sd::DataType::DOUBLE;
        default:
          return sd::DataType::UNKNOWN;
      }
    case 'u':
      switch (s) {
        case 1:
          return sd::DataType::UINT8;
        case 2:
          return sd::DataType::UINT16;
        case 4:
          return sd::DataType::UINT32;
        case 8:
          return sd::DataType::UINT64;
        default:
          return sd::DataType::UNKNOWN;
      }
    default:
      return sd::DataType::UNKNOWN;
  }
}

template <typename T>
std::vector<char> &operator+=(std::vector<char> &lhs, const T rhs) {
  // write in little endian
  char size = sizeof(T);
  for (char byte = 0; byte < size; byte++) {
    char val = *((char *)&rhs + byte);
    lhs.push_back(val);
  }

  return lhs;
}

/**
 *
 * @param lhs
 * @param rhs
 * @return
 */
template <>
std::vector<char> &operator+=(std::vector<char> &lhs, const std::string rhs) {
  lhs.insert(lhs.end(), rhs.begin(), rhs.end());
  return lhs;
}

/**
 *
 * @param lhs
 * @param rhs
 * @return
 */
template <>
std::vector<char> &operator+=(std::vector<char> &lhs, const char *rhs) {
  // write in little endian
  size_t len = strlen(rhs);
  lhs.reserve(len);
  for (size_t byte = 0; byte < len; byte++) {
    lhs.push_back(rhs[byte]);
  }
  return lhs;
}

/**
 * Load the whole file in to memory
 * @param path
 * @return
 */
char *cnpy::loadFile(const char *path) {
  char *buffer = nullptr;
  long length = 0;
  FILE *f = fopen(path, "rb");

  if (f) {
    if (fseek(f, 0, SEEK_END) == 0) length = ftell(f);
    if (length >= 0 && fseek(f, 0, SEEK_SET) == 0) buffer = (char *)malloc((length + 1) * sizeof(char));
    if (buffer) {
      size_t bytesRead = fread(buffer, 1, length, f);
      buffer[bytesRead] = '\0';
      // Callers check the npy header and body against the file's size, so a short read must not pass as the file.
      if (bytesRead != static_cast<size_t>(length)) {
        free(buffer);
        buffer = nullptr;
      }
    }
    fclose(f);
  }

  if (!buffer) {
    THROW_EXCEPTION("Failed to load numpy file - file not found, not fully readable or memory allocation failed");
  }

  return buffer;
}

/**
 * Parse the numpy header from
 * the given file
 * based on the pointers passed in
 * @param fp the file to parse from
 * @param wordSize the size of
 * the individual elements
 * @param shape
 * @param ndims
 * @param fortranOrder
 */
void cnpy::parseNpyHeaderStr(std::string header, unsigned int &wordSize, unsigned int *&shape, unsigned int &ndims,
                             bool &fortranOrder) {
  size_t loc1, loc2;

  const size_t fortranAt = header.find("fortran_order");
  const size_t shapeOpen = header.find("(");
  const size_t shapeClose = header.find(")");
  const size_t descrAt = header.find("descr");
  if (fortranAt == std::string::npos || shapeOpen == std::string::npos || shapeClose == std::string::npos ||
      shapeClose < shapeOpen || descrAt == std::string::npos || descrAt + 11 >= header.size())
    THROW_EXCEPTION("parse_npy_header: the header has no descr, fortran_order or shape entry");

  // fortran order
  loc1 = fortranAt + 16;
  // Four characters: the five-character "True," never equalled "True", so f-order files were read as c-order.
  fortranOrder = header.compare(loc1, 4, "True") == 0;
  // shape
  loc1 = shapeOpen;
  loc2 = shapeClose;
  std::string str_shape = header.substr(loc1 + 1, loc2 - loc1 - 1);
  // "()" is a scalar. It used to parse as the shape (0,), the same as an empty vector.
  if (str_shape.empty())
    ndims = 0;
  else if (str_shape[str_shape.size() - 1] == ',')
    ndims = 1;
  else
    ndims = std::count(str_shape.begin(), str_shape.end(), ',') + 1;

  shape = new unsigned int[ndims];
  for (unsigned int i = 0; i < ndims; i++) {
    loc1 = str_shape.find(",");
    shape[i] = atoi(str_shape.substr(0, loc1).c_str());
    str_shape = str_shape.substr(loc1 + 1);
  }

  // endian, word size, data type
  // byte order code | stands for not applicable.
  // not sure when this applies except for byte array
  loc1 = descrAt + 9;
  // '=' is the writer's native order. Only this host's order (or none, for single bytes) can be used in place:
  // the assert this replaces compiled out of release builds, so other data was read with its bytes swapped.
  const char byteOrder = header[loc1] == '=' ? BigEndianTest() : header[loc1];
  if (byteOrder != '|' && byteOrder != BigEndianTest()) {
    std::string message = std::string("parse_npy_header: unsupported byte order '") + header[loc1] + "'";
    THROW_EXCEPTION(message.c_str());
  }

  // char type = header[loc1+1];
  // assert(type == map_type(T));

  std::string str_ws = header.substr(loc1 + 2);
  loc2 = str_ws.find("'");
  wordSize = atoi(str_ws.substr(0, loc2).c_str());
}

/**
 *
 *
 *
 *
 * @param fp the file to open
 * @param wordSize the size of each element in the array
 * @param shape the pointer to where the shape is stored
 * @param ndims the number of dimensions for the array
 * @param fortranOrder
 */
void cnpy::parseNpyHeader(FILE *fp, unsigned int &wordSize, unsigned int *&shape, unsigned int &ndims,
                          bool &fortranOrder) {
  unsigned char preamble[10];
  size_t res = fread(preamble, sizeof(char), 10, fp);
  if (res != 10) THROW_EXCEPTION("parse_npy_header: failed fread");
  if (preamble[0] != 0x93 || std::memcmp(preamble + 1, "NUMPY", 5) != 0 || preamble[6] != 0x01)
    THROW_EXCEPTION("parse_npy_header: not a version 1 npy header");
  // The header is read by its stored length: a fixed 256 byte fgets truncated long headers.
  const size_t headerLength = preamble[8] | (preamble[9] << 8);
  std::string header(headerLength, ' ');
  if (headerLength == 0 || fread(&header[0], sizeof(char), headerLength, fp) != headerLength)
    THROW_EXCEPTION("parse_npy_header: failed fread");
  if (header[headerLength - 1] != '\n') THROW_EXCEPTION("parse_npy_header: the header does not end with a newline");
  parseNpyHeaderStr(header, wordSize, shape, ndims, fortranOrder);
}

/**
 *
 * @param fp
 * @param nrecs
 * @param global_header_size
 * @param global_header_offset
 */
void cnpy::parseZipFooter(FILE *fp, unsigned short &nrecs, unsigned int &global_header_size,
                          unsigned int &global_header_offset) {
  std::vector<char> footer(22);
  if (fseek(fp, -22, SEEK_END) != 0) THROW_EXCEPTION("parse_zip_footer: failed fseek");
  size_t res = fread(&footer[0], sizeof(char), 22, fp);
  if (res != 22) THROW_EXCEPTION("parse_zip_footer: failed fread");

  unsigned short disk_no, disk_start, nrecs_on_disk, comment_len;
  disk_no = *(unsigned short *)&footer[4];
  disk_start = *(unsigned short *)&footer[6];
  nrecs_on_disk = *(unsigned short *)&footer[8];
  nrecs = *(unsigned short *)&footer[10];
  global_header_size = *(unsigned int *)&footer[12];
  global_header_offset = *(unsigned int *)&footer[16];
  comment_len = *(unsigned short *)&footer[20];

  if (disk_no != 0 || disk_start != 0 || nrecs_on_disk != nrecs || comment_len != 0)
    THROW_EXCEPTION("parse_zip_footer: only a single-disk archive without a comment is supported");
}

/**
 * Load the numpy array from the given file.
 * @param fp the file to load
 * @return the loaded array
 */
cnpy::NpyArray cnpy::loadNpyFromFile(FILE *fp) {
  unsigned int *shape;
  unsigned int ndims, wordSize;
  bool fortranOrder;
  parseNpyHeader(fp, wordSize, shape, ndims, fortranOrder);
  unsigned long long size = 1;  // long long so no overflow when multiplying by word_size
  for (unsigned int i = 0; i < ndims; i++) size *= shape[i];

  NpyArray arr;
  arr.wordSize = wordSize;
  arr.shape = std::vector<unsigned int>(shape, shape + ndims);
  delete[] shape;
  arr.data = new char[size * wordSize];
  arr.fortranOrder = fortranOrder;
  size_t nread = fread(arr.data, wordSize, size, fp);
  if (nread != size) {
    arr.destruct();
    THROW_EXCEPTION("load_the_npy_file: failed fread");
  }
  return arr;
}

/**
 *
 * @param data
 * @return
 */
cnpy::NpyArray cnpy::loadNpyFromPointer(char *data) {
  // move the pointer forward by 11 imitating
  // the seek in loading directly from a file
  return loadNpyFromHeader(data);
}

/**
 *
 * @param data
 * @return
 */
cnpy::NpyArray cnpy::loadNpyFromHeader(char *data) {
  // check for magic header
  if (data == nullptr) THROW_EXCEPTION("NULL pointer doesn't look like a NumPy header");

  if (data[0] == (char)0x93) {
    std::vector<char> exp({(char)0x93, 'N', 'U', 'M', 'P', 'Y', (char)0x01});
    std::vector<char> hdr(data, data + 7);
    if (hdr != exp) {
      std::string firstError;
      firstError += std::string("Pointer doesn't look like a NumPy header. Missing expected characters in middle.");
      std::string header;
      for(size_t i = 0; i < hdr.size(); i++) {
        header+= hdr[i];
      }

      firstError += header;
      THROW_EXCEPTION(firstError.c_str());
    }
  } else {
    THROW_EXCEPTION("Pointer doesn't look like a NumPy header. Missing expected character at first value.");
  }
  // Version 1 stores the header length as a little-endian uint16 after the magic and version. The buffer
  // is not NUL terminated, so the header must be read by that length, not as a C string.
  const size_t headerLength = static_cast<unsigned char>(data[8]) | (static_cast<unsigned char>(data[9]) << 8);
  char *header = data + 10;
  if (headerLength == 0 || header[headerLength - 1] != '\n')
    THROW_EXCEPTION("Pointer doesn't look like a NumPy header. The header does not end with a newline.");
  unsigned int *shape;
  unsigned int ndims, wordSize;
  bool fortranOrder;
  parseNpyHeaderStr(std::string(header, headerLength), wordSize, shape, ndims, fortranOrder);

  char *cursor = header + headerLength;
  NpyArray arr;
  arr.wordSize = wordSize;
  arr.shape = std::vector<unsigned int>(shape, shape + ndims);
  delete[] shape;
  arr.data = cursor;
  arr.fortranOrder = fortranOrder;
  return arr;
}

/**
 * Load the numpy z archive
 * @param fp FILE pointer
 * @return the arrays
 */

cnpy::npz_t cnpy::npzLoad(FILE *fp) {
  npz_t arrays;
  NpzReadGuard guard{arrays, false};
  std::string name;
  while (readNpzEntryName(fp, name)) {
    NpyArray array = loadNpyFromFile(fp);
    // A repeated name replaces the earlier entry, as numpy.load does; free the array it held.
    npz_t::iterator existing = arrays.find(name);
    if (existing != arrays.end()) existing->second.destruct();
    arrays[name] = array;
  }
  guard.complete = true;
  return arrays;
}

/**
 * Load the numpy z archive
 * @param fname the fully qualified path
 * @return the arrays
 */
cnpy::npz_t cnpy::npzLoad(std::string fname) {
  FileCloser file{openOrThrow(fname, "rb", "npz_load")};
  return npzLoad(file.fp);
}

/**
 * Loads a npz (multiple numpy arrays) file
 * @param fname the file name
 * @param varname
 * @return
 */
cnpy::NpyArray cnpy::npzLoad(std::string fname, std::string varname) {
  FileCloser file{openOrThrow(fname, "rb", "npz_load")};
  std::string name;
  while (readNpzEntryName(file.fp, name)) {
    if (name == varname) return loadNpyFromFile(file.fp);

    // Skip the entry by its npy header: a ZIP64 local header does not hold the entry's size.
    unsigned int *shape;
    unsigned int ndims, wordSize;
    bool fortranOrder;
    parseNpyHeader(file.fp, wordSize, shape, ndims, fortranOrder);
    unsigned long long size = wordSize;
    for (unsigned int i = 0; i < ndims; i++) size *= shape[i];
    delete[] shape;
    if (size > static_cast<unsigned long long>(LONG_MAX) || fseek(file.fp, static_cast<long>(size), SEEK_CUR) != 0)
      THROW_EXCEPTION("npz_load: failed fseek");
  }

  std::string message = "npz_load: variable " + varname + " not found in " + fname;
  THROW_EXCEPTION(message.c_str());
  return NpyArray();
}

/**
 * Load a numpy array from the given file
 * @param fname the fully qualified path for the file
 * @return the NpArray for this file
 */
cnpy::NpyArray cnpy::npyLoad(std::string fname) {
  FileCloser file{openOrThrow(fname, "rb", "npy_load")};
  return loadNpyFromFile(file.fp);
}

/**
 * Save the numpy array
 * @tparam T
 * @param fname the file
 * @param data the data for the ndarray
 * @param shape the shape of the ndarray
 * @param ndims the number of dimensions
 * for the ndarray
 * @param mode the mode for writing
 */
template <typename T>
void cnpy::npy_save(std::string fname, const void *data, const unsigned int *shape, const unsigned int ndims,
                    std::string mode) {
  // Reject before opening, so an unrepresentable type leaves no truncated file behind.
  if (mapType<T>() == '?') THROW_EXCEPTION("npy_save: the npy format has no descriptor for this data type");

  FileCloser file{mode == "a" ? fopen(fname.c_str(), "r+b") : nullptr};
  std::vector<char> header;
  if (file.fp != nullptr) {
    // The file exists: grow its first dimension by the appended rows.
    unsigned int word_size, tmp_dims;
    unsigned int *tmp_shape = 0;
    bool fortran_order;
    parseNpyHeader(file.fp, word_size, tmp_shape, tmp_dims, fortran_order);
    const long oldHeaderSize = ftell(file.fp);

    // Appending needs c-order data of the same element size and trailing shape. These were asserts, which
    // compiled out of release builds and appended the mismatched data anyway.
    bool appendable = !fortran_order && word_size == sizeof(T) && tmp_dims == ndims && ndims > 0;
    for (unsigned int i = 1; appendable && i < ndims; i++) appendable = shape[i] == tmp_shape[i];
    if (appendable) {
      tmp_shape[0] += shape[0];
      header = createNpyHeader<T>(tmp_shape, ndims, sizeof(T));
    }
    delete[] tmp_shape;
    if (!appendable) {
      std::string message = "npy_save: " + fname + " does not hold c-order data of this type and trailing shape";
      THROW_EXCEPTION(message.c_str());
    }
    // The header is rewritten in place, so a longer one would overwrite the start of the data.
    if (static_cast<long>(header.size()) != oldHeaderSize) {
      std::string message = "npy_save: appending to " + fname + " would change the size of its header";
      THROW_EXCEPTION(message.c_str());
    }
    if (fseek(file.fp, 0, SEEK_SET) != 0 || fwrite(&header[0], sizeof(char), header.size(), file.fp) != header.size() ||
        fseek(file.fp, 0, SEEK_END) != 0) {
      std::string message = "npy_save: unable to update the header of " + fname;
      THROW_EXCEPTION(message.c_str());
    }
  } else {
    file.fp = openOrThrow(fname, "wb", "npy_save");
    header = createNpyHeader<T>(shape, ndims, sizeof(T));
    if (fwrite(&header[0], sizeof(char), header.size(), file.fp) != header.size()) {
      std::string message = "npy_save: unable to write " + fname;
      THROW_EXCEPTION(message.c_str());
    }
  }

  unsigned long long nels = 1;
  for (unsigned int i = 0; i < ndims; i++) nels *= shape[i];

  // A full disk or a write error used to leave a truncated file that reported success.
  bool written = nels == 0 || fwrite(data, sizeof(T), nels, file.fp) == nels;
  FILE *fp = file.fp;
  file.fp = nullptr;
  written = (fclose(fp) == 0) && written;
  if (!written) {
    std::string message = "npy_save: unable to write " + fname;
    THROW_EXCEPTION(message.c_str());
  }
}

/**
 *
 * @tparam T
 * @param data
 * @param shape
 * @param ndims
 * @return
 */
template <typename T>
std::vector<char> cnpy::createNpyHeader( const unsigned int *shape, const unsigned int ndims,
                                         unsigned int wordSize) {
  // NumPy has no bfloat16 or float8 dtype: a '?' descriptor would make a file nothing can read back, this
  // library included.
  if (mapType<T>() == '?') THROW_EXCEPTION("createNpyHeader: the npy format has no descriptor for this data type");

  std::vector<char> dict;
  dict += "{'descr': '";
  dict += sizeof(T) > 1 ? BigEndianTest() : '|';
  dict += mapType<T>();
  dict += tostring(wordSize);
  dict += "', 'fortran_order': False, 'shape': (";
  if (ndims > 0) {
    dict += tostring(shape[0]);
    for (size_t i = 1; i < ndims; i++) {
      dict += ", ";
      dict += tostring(shape[i]);
    }

    if (ndims == 1) dict += ",";
  }
  // 0D case still requires close
  dict += "), }";

  // pad with spaces so that preamble+dict is modulo 16 bytes. preamble is 10 bytes. dict needs to end with \n
  int remainder = 64 - (10 + dict.size()) % 64;
  dict.insert(dict.end(), remainder, ' ');
  dict.back() = '\n';

  std::vector<char> header;
  header += (char)0x93;
  header += "NUMPY";
  header += (char)0x01;  // major version of numpy format
  header += (char)0x00;  // minor version of numpy format
  header += (unsigned short)dict.size();
  header.insert(header.end(), dict.begin(), dict.end());

  return header;
}

BUILD_SINGLE_TEMPLATE( SD_LIB_EXPORT std::vector<char> cnpy::createNpyHeader,
                      (const unsigned int *shape, const unsigned int ndims, unsigned int wordSize),
                      SD_COMMON_TYPES);



BUILD_SINGLE_TEMPLATE( SD_LIB_EXPORT void cnpy::npy_save,
                      (std::string fname, const void *data, const unsigned int *shape, const unsigned int ndims,
                          std::string mode),
                      SD_COMMON_TYPES);