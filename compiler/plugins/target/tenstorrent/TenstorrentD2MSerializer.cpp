// Copyright 2026 The tt-iree Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Serializes the TTMetal host function of a D2M dispatch into the TTEX v23
// D2M program list (D2M* tables in tt_executable_def.fbs).
//
// The buffer, circular-buffer and kernel descriptions follow tt-mlir's
// lib/Target/TTMetal/TTMetalToFlatbuffer.cpp (Apache-2.0, Tenstorrent AI ULC)
// at the vendored commit, so that the runtime creates the same tt-metal
// objects as tt-mlir's runtime. Functions ported from it keep their names.

#include "TenstorrentD2M.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include "ttmlir/Conversion/D2MToTTMetal/D2MToTTMetal.h"
#include "ttmlir/Dialect/D2M/Utils/VirtualGrid.h"
#include "ttmlir/Dialect/TTCore/IR/TTCore.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOps.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"
#include "ttmlir/Dialect/TTCore/IR/Utils.h"
#include "ttmlir/Dialect/TTCore/Utils/CoreRangeSet.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernel.h"
#include "ttmlir/Dialect/TTMetal/IR/TTMetal.h"
#include "ttmlir/Dialect/TTMetal/IR/TTMetalOps.h"
#include "ttmlir/Dialect/TTMetal/IR/TTMetalOpsTypes.h"
#include "ttmlir/Target/TTKernel/TTKernelToCpp.h"
#include "ttmlir/Utils.h"

namespace mlir::iree_compiler::tenstorrent {

using namespace mlir::tt;

namespace {

struct Dim2d {
  int32_t y = 0;
  int32_t x = 0;
};

tt_iree_ttex_d2m_core_range_t toCoreRange(ttmetal::CoreRangeAttr range) {
  ArrayRef<int64_t> offset = range.getOffset();
  ArrayRef<int64_t> size = range.getSize();
  return {static_cast<int32_t>(offset[0]), static_cast<int32_t>(offset[1]),
          static_cast<int32_t>(size[0]), static_cast<int32_t>(size[1])};
}

// tt-mlir Target/Utils/MLIRToFlatbuffer.h toFlatbuffer(cache, grid, mapping).
std::vector<tt_iree_ttex_d2m_core_range_t>
toCoreRangeSet(ArrayRef<int64_t> tensorGrid, AffineMap mapping) {
  std::vector<tt_iree_ttex_d2m_core_range_t> ranges;
  for (const auto &[loc, size] :
       ttcore::utils::toCoreRangeSet(tensorGrid, mapping)) {
    ranges.push_back({static_cast<int32_t>(loc[1]), static_cast<int32_t>(loc[0]),
                      static_cast<int32_t>(size[1]),
                      static_cast<int32_t>(size[0])});
  }
  return ranges;
}

std::array<int32_t, 2> calculateCoreRangeSetShapeExtents(
    const std::vector<tt_iree_ttex_d2m_core_range_t> &coreRangeSet) {
  std::array<int32_t, 2> extents = {0, 0};
  for (const auto &range : coreRangeSet) {
    extents[0] = std::max(extents[0], range.y + range.size_y);
    extents[1] = std::max(extents[1], range.x + range.size_x);
  }
  return extents;
}

bool isMemrefDeviceDRAMMemspace(MemRefType memref) {
  return cast<ttcore::MemorySpaceAttr>(memref.getMemorySpace()).getValue() ==
         ttcore::MemorySpace::DeviceDRAM;
}

bool isMemrefDeviceL1Memspace(MemRefType memref) {
  return cast<ttcore::MemorySpaceAttr>(memref.getMemorySpace()).getValue() ==
         ttcore::MemorySpace::DeviceL1;
}

AffineMap extendMappingForHigherDimGrid(AffineMap originalMapping,
                                        size_t gridRank) {
  MLIRContext *ctx = originalMapping.getContext();
  assert(originalMapping.getNumDims() == 2 && "Expected 2D input mapping");
  if (gridRank == 2) {
    return originalMapping;
  }
  llvm::DenseMap<AffineExpr, AffineExpr> dimReplacements;
  dimReplacements[getAffineDimExpr(0, ctx)] =
      getAffineDimExpr(gridRank - 2, ctx);
  dimReplacements[getAffineDimExpr(1, ctx)] =
      getAffineDimExpr(gridRank - 1, ctx);
  SmallVector<AffineExpr> results;
  for (AffineExpr result : originalMapping.getResults()) {
    results.push_back(result.replace(dimReplacements));
  }
  return AffineMap::get(gridRank, originalMapping.getNumSymbols(), results,
                        ctx);
}

std::vector<uint32_t>
computeShardPageShapeForDistributionSpec(ArrayRef<int64_t> memrefShardShape,
                                         Dim2d elementShape, Dim2d pageShape) {
  assert(memrefShardShape.size() >= 2u);
  std::vector<uint32_t> shardShapeInPages(memrefShardShape.size());
  for (size_t i = 0; i < memrefShardShape.size(); i++) {
    int64_t dim = memrefShardShape[i];
    int64_t pageDim = 1;
    if (i == memrefShardShape.size() - 2) {
      dim *= elementShape.y;
      pageDim = pageShape.y;
    } else if (i == memrefShardShape.size() - 1) {
      dim *= elementShape.x;
      pageDim = pageShape.x;
    }
    assert(pageDim > 0);
    shardShapeInPages[i] = static_cast<uint32_t>((dim + pageDim - 1) / pageDim);
  }
  return shardShapeInPages;
}

void setShardSpec(D2MShardedBuffer &out, Dim2d shardShape, Dim2d pageShape,
                  Dim2d tensorShapeInPages) {
  out.config.shard_shape[0] = shardShape.y;
  out.config.shard_shape[1] = shardShape.x;
  out.config.page_shape[0] = pageShape.y;
  out.config.page_shape[1] = pageShape.x;
  out.config.tensor_shape_in_pages[0] = tensorShapeInPages.y;
  out.config.tensor_shape_in_pages[1] = tensorShapeInPages.x;
}

D2MShardedBuffer
createShardedBufferConfigForDRAMMemref(MemRefType memref,
                                       ttcore::DeviceAttr device,
                                       ttcore::SystemDescAttr systemDesc) {
  const bool isTiled = isa<ttcore::TileType>(memref.getElementType());
  Dim2d elementShape{1, 1};
  if (isTiled) {
    auto tileType = cast<ttcore::TileType>(memref.getElementType());
    elementShape = {static_cast<int32_t>(tileType.getHeight()),
                    static_cast<int32_t>(tileType.getWidth())};
  }
  auto shardLayout = cast<ttcore::ShardLayoutAttr>(memref.getLayout());
  ArrayRef<int64_t> stride = shardLayout.getStride();
  const int64_t elementSize = stride[stride.size() - 1];
  auto memrefGridShape = shardLayout.getGridShape(memref);
  auto memrefShardShape = shardLayout.getShardShape(memref);
  const uint64_t gridVolume = ttmlir::utils::volume(memrefGridShape);

  int32_t shardXElements = stride[stride.size() - 2] / elementSize;
  int32_t collapsedShardYElements =
      (memrefShardShape[0] * stride[0] / elementSize) / shardXElements;
  Dim2d shardShape{collapsedShardYElements * elementShape.y *
                       static_cast<int32_t>(shardLayout.getBuffers()),
                   shardXElements * elementShape.x};
  Dim2d pageShape = isTiled ? elementShape : Dim2d{elementShape.y, shardShape.x};

  uint64_t numDramBanks =
      systemDesc.getChipDescs().front().getNumDramChannels();
  uint64_t numDRAMBanksUsed = std::min(numDramBanks, gridVolume);

  D2MShardedBuffer out;
  out.shardCoreRanges = {
      {0, 0, 1, static_cast<int32_t>(numDRAMBanksUsed)}};

  int32_t gridY = 1;
  for (size_t i = 0; i < memrefGridShape.size() - 1; i++) {
    gridY *= memrefGridShape[i];
  }
  int32_t gridX = memrefGridShape.back();
  int32_t tensorShape[2] = {gridY * shardShape.y, gridX * shardShape.x};
  assert(tensorShape[0] % pageShape.y == 0);
  assert(tensorShape[1] % pageShape.x == 0);
  setShardSpec(out, shardShape, pageShape,
               {tensorShape[0] / pageShape.y, tensorShape[1] / pageShape.x});

  out.distShardShapeInPages = computeShardPageShapeForDistributionSpec(
      memrefShardShape, elementShape, pageShape);
  out.distTensorShapeInPages.resize(out.distShardShapeInPages.size());
  for (size_t i = 0; i < out.distShardShapeInPages.size(); i++) {
    out.distTensorShapeInPages[i] =
        memrefGridShape[i] * out.distShardShapeInPages[i];
  }
  for (uint64_t i = 0; i < numDRAMBanksUsed; i++) {
    out.distCores.push_back(0);
    out.distCores.push_back(static_cast<int32_t>(i));
  }

  int32_t pageShapeInElements[2] = {pageShape.y / elementShape.y,
                                    pageShape.x / elementShape.x};
  const uint64_t pageSize =
      pageShapeInElements[0] * pageShapeInElements[1] * elementSize;
  const uint64_t shardSize =
      device.getMemrefSizeBytes(memref, pageSize, /*includeBuffers=*/true);
  out.config.size = gridVolume * shardSize;
  out.config.page_size = pageSize;
  return out;
}

SmallVector<int64_t>
getPhysicalGridShapeForVirtualGrid(ttcore::ShardLayoutAttr shardLayout,
                                   ttcore::DeviceAttr device, MemRefType memref,
                                   bool hasVirtualGridMapping) {
  SmallVector<int64_t> gridShape =
      llvm::to_vector(shardLayout.getGridShape(memref));
  if (!hasVirtualGridMapping) {
    return gridShape;
  }
  auto workerGridShape = device.getWorkerGrid().getShape();
  return ttmlir::d2m::utils::grids::getPhysicalGridExtent(gridShape,
                                                          workerGridShape);
}

void createBufferDistributionSpec(
    D2MShardedBuffer &out, ttcore::DeviceAttr device,
    ttcore::ShardLayoutAttr shardLayout, MemRefType memref, Dim2d elementShape,
    Dim2d pageShape, std::optional<AffineMap> virtualGridForwardMapping) {
  ArrayRef<int64_t> gridShape = shardLayout.getGridShape(memref);
  ArrayRef<int64_t> shardShape = shardLayout.getShardShape(memref);
  assert(gridShape.size() == shardShape.size());
  out.distShardShapeInPages = computeShardPageShapeForDistributionSpec(
      shardShape, elementShape, pageShape);
  out.distTensorShapeInPages.clear();
  for (size_t i = 0; i < out.distShardShapeInPages.size(); i++) {
    out.distTensorShapeInPages.push_back(static_cast<uint32_t>(gridShape[i]) *
                                         out.distShardShapeInPages[i]);
  }

  AffineMap coreMapping;
  int64_t coreYResult = -1;
  int64_t coreXResult = -1;
  if (virtualGridForwardMapping.has_value()) {
    coreMapping = *virtualGridForwardMapping;
    coreYResult = 0;
    coreXResult = 1;
  } else {
    coreMapping = extendMappingForHigherDimGrid(
        device.getWorkerGrid().getVirtToPhysicalMap(), gridShape.size());
    coreYResult = ttcore::PhysGridResultIdx::CoreCoordY;
    coreXResult = ttcore::PhysGridResultIdx::CoreCoordX;
  }
  out.distCores.clear();
  llvm::DenseSet<std::pair<int64_t, int64_t>> seenCores;
  ttmlir::utils::sample(gridShape, [&](ArrayRef<int64_t> logicalCoreCoord) {
    SmallVector<int64_t> operands(coreMapping.getNumDims(), 0);
    for (size_t i = 0; i < logicalCoreCoord.size(); i++) {
      operands[i] = logicalCoreCoord[i];
    }
    SmallVector<int64_t> mappedCoord = coreMapping.compose(operands);
    const int64_t coreY = mappedCoord[coreYResult];
    const int64_t coreX = mappedCoord[coreXResult];
    bool inserted = seenCores.insert({coreY, coreX}).second;
    assert(inserted && "Core mapping must be one-to-one");
    (void)inserted;
    out.distCores.push_back(static_cast<int32_t>(coreY));
    out.distCores.push_back(static_cast<int32_t>(coreX));
  });
}

D2MShardedBuffer createShardedBufferConfigForL1Memref(
    MemRefType memref, ttcore::DeviceAttr device, Dim2d elementShape,
    ttcore::SystemDescAttr systemDesc, bool hasVirtualGridMapping,
    std::optional<AffineMap> virtualGridForwardMapping) {
  auto shardLayout = cast<ttcore::ShardLayoutAttr>(memref.getLayout());
  ArrayRef<int64_t> stride = shardLayout.getStride();
  int64_t elementSize = stride[stride.size() - 1];
  SmallVector<int64_t> memrefGridShape = getPhysicalGridShapeForVirtualGrid(
      shardLayout, device, memref, hasVirtualGridMapping);
  auto memrefShardShape = shardLayout.getShardShape(memref);
  auto extendedMapping = extendMappingForHigherDimGrid(
      device.getWorkerGrid().getVirtToPhysicalMap(), memrefGridShape.size());

  D2MShardedBuffer out;
  out.shardCoreRanges = toCoreRangeSet(memrefGridShape, extendedMapping);
  std::array<int32_t, 2> gridShapeExtents =
      calculateCoreRangeSetShapeExtents(out.shardCoreRanges);

  int32_t shardXElements = stride[stride.size() - 2] / elementSize;
  int32_t collapsedShardYElements =
      (memrefShardShape[0] * stride[0] / elementSize) / shardXElements;
  Dim2d shardShape{collapsedShardYElements * elementShape.y *
                       static_cast<int32_t>(shardLayout.getBuffers()),
                   shardXElements * elementShape.x};
  const bool isTiled = isa<ttcore::TileType>(memref.getElementType());
  Dim2d pageShape = isTiled ? elementShape : Dim2d{elementShape.y, shardShape.x};
  std::array<int32_t, 2> tensorShape = {gridShapeExtents[0] * shardShape.y,
                                        gridShapeExtents[1] * shardShape.x};
  assert(tensorShape[0] % pageShape.y == 0);
  assert(tensorShape[1] % pageShape.x == 0);
  setShardSpec(out, shardShape, pageShape,
               {tensorShape[0] / pageShape.y, tensorShape[1] / pageShape.x});
  createBufferDistributionSpec(out, device, shardLayout, memref, elementShape,
                               pageShape, virtualGridForwardMapping);

  std::array<int32_t, 2> pageShapeInElements = {pageShape.y / elementShape.y,
                                                pageShape.x / elementShape.x};
  uint64_t pageSize =
      pageShapeInElements[0] * pageShapeInElements[1] * elementSize;
  uint64_t shardSize =
      device.getMemrefSizeBytes(memref, pageSize, /*includeBuffers=*/true);
  out.config.size = gridShapeExtents[0] * gridShapeExtents[1] * shardSize;
  out.config.page_size = pageSize;
  return out;
}

FailureOr<tt_iree_ttex_d2m_interleaved_config_t>
memrefTypeToInterleavedBufferConfig(Operation *anchor, MemRefType memref) {
  auto layout = dyn_cast_if_present<ttcore::InterleavedLayoutAttr>(
      memref.getLayout());
  if (!layout) {
    return anchor->emitError("D2M: device buffer without shard or "
                             "interleaved layout");
  }
  int64_t elementSizeBytes =
      ttcore::getElementSizeBytes(memref.getElementType());
  int64_t pageSize = isa<ttcore::TileType>(memref.getElementType())
                         ? elementSizeBytes
                         : layout.getStride().front();
  int64_t numPages = isa<ttcore::TileType>(memref.getElementType())
                         ? memref.getNumElements()
                         : layout.getShardShape(memref).front();
  int64_t size = ttmlir::utils::alignUp(numPages * pageSize, pageSize);
  return tt_iree_ttex_d2m_interleaved_config_t{static_cast<uint64_t>(size),
                                               static_cast<uint64_t>(pageSize)};
}

D2MCircularBuffer
memrefTypeToCircularBufferConfig(MemRefType memref, ttcore::DeviceAttr device,
                                 ttcore::SystemDescAttr systemDesc,
                                 bool hasVirtualGridMapping) {
  auto shardLayout = cast<ttcore::ShardLayoutAttr>(memref.getLayout());
  SmallVector<int64_t> memrefGridShape = getPhysicalGridShapeForVirtualGrid(
      shardLayout, device, memref, hasVirtualGridMapping);
  auto extendedMapping = extendMappingForHigherDimGrid(
      device.getWorkerGrid().getVirtToPhysicalMap(), memrefGridShape.size());
  // As tt-mlir: CBs span the whole worker grid.
  SmallVector<int64_t> workerGridShape =
      llvm::to_vector(device.getWorkerGrid().getShape());
  if (workerGridShape.size() < memrefGridShape.size()) {
    workerGridShape.insert(workerGridShape.begin(),
                           memrefGridShape.size() - workerGridShape.size(), 1);
  }
  D2MCircularBuffer out;
  out.coreRanges = toCoreRangeSet(workerGridShape, extendedMapping);

  uint64_t pageSize = 0;
  uint64_t tilePageSize = device.getMemrefCBPageSizeBytes(memref);
  bool useScalarCBLayoutSizing =
      !isa<ttcore::TileType>(memref.getElementType()) &&
      shardLayout.getBuffers() > 1;
  if (!useScalarCBLayoutSizing) {
    pageSize = tilePageSize;
  } else {
    ArrayRef<int64_t> stride = shardLayout.getStride();
    const uint64_t elementSize = static_cast<uint64_t>(stride.back());
    uint64_t scalarPageSize =
        stride.size() < 2 ? elementSize : stride[stride.size() - 2];
    scalarPageSize = std::max<uint64_t>(scalarPageSize,
                                        systemDesc.getNocL1AddressAlignBytes());
    const uint64_t rawShardBytes =
        elementSize * ttmlir::utils::volume(memref.getShape());
    pageSize = rawShardBytes % tilePageSize == 0 ? tilePageSize
                                                 : scalarPageSize;
  }
  out.config.total_size =
      device.getMemrefSizeBytes(memref, pageSize, /*includeBuffers=*/true);
  out.config.page_size = pageSize;
  out.config.num_buffers = shardLayout.getBuffers();
  return out;
}

// ttcore::DataType -> D2MDataType (values of tt-mlir's target::DataType).
FailureOr<uint8_t> toD2MDataType(Operation *anchor, ttcore::DataType dtype) {
  switch (dtype) {
  case ttcore::DataType::Float32:
    return 0;
  case ttcore::DataType::Float16:
    return 1;
  case ttcore::DataType::BFloat16:
    return 2;
  case ttcore::DataType::BFP_Float8:
    return 3;
  case ttcore::DataType::BFP_BFloat8:
    return 4;
  case ttcore::DataType::BFP_Float4:
    return 5;
  case ttcore::DataType::BFP_BFloat4:
    return 6;
  case ttcore::DataType::BFP_Float2:
    return 7;
  case ttcore::DataType::BFP_BFloat2:
    return 8;
  case ttcore::DataType::UInt32:
    return 9;
  case ttcore::DataType::UInt16:
    return 10;
  case ttcore::DataType::UInt8:
    return 11;
  case ttcore::DataType::Int32:
    return 12;
  case ttcore::DataType::Bool:
    return 18;
  }
  return anchor->emitError("D2M: unsupported data type");
}

FailureOr<D2MBuffer> hostBufferFor(Operation *anchor, MemRefType memref) {
  if (memref.getMemorySpace()) {
    return anchor->emitError("D2M: expected a host buffer");
  }
  Type elementType = memref.getElementType();
  if (!elementType.isIntOrFloat() ||
      elementType.getIntOrFloatBitWidth() % 8 != 0) {
    return anchor->emitError("D2M: unsupported host element type");
  }
  D2MBuffer buffer;
  buffer.kind = TT_IREE_TTEX_D2M_BUFFER_HOST;
  FailureOr<uint8_t> dtype =
      toD2MDataType(anchor, ttcore::elementTypeToDataType(elementType));
  if (failed(dtype)) {
    return failure();
  }
  buffer.dataType = *dtype;
  buffer.elementSize = elementType.getIntOrFloatBitWidth() / 8;
  buffer.shape.assign(memref.getShape().begin(), memref.getShape().end());
  if (auto hostLayout =
          dyn_cast_if_present<ttcore::HostLayoutAttr>(memref.getLayout())) {
    ArrayRef<int64_t> strides = hostLayout.getHostStrides();
    buffer.hostStrides.assign(strides.begin(), strides.end());
    buffer.hostVolume = hostLayout.getHostVolume();
  } else if (memref.getLayout().isIdentity()) {
    auto strides = ttmlir::utils::calculateStrides(memref.getShape());
    buffer.hostStrides.assign(strides.begin(), strides.end());
    buffer.hostVolume = memref.getRank() == 0
                            ? 1
                            : ttmlir::utils::volume(memref.getShape());
  } else {
    return anchor->emitError("D2M: unsupported host buffer layout");
  }
  return buffer;
}

FailureOr<D2MBuffer> deviceBufferFor(ttmetal::CreateBufferOp op,
                                     ttcore::DeviceAttr device,
                                     ttcore::SystemDescAttr systemDesc) {
  auto memref = cast<MemRefType>(op.getResult().getType());
  std::optional<AffineMap> virtualGridInverseMapping;
  std::optional<AffineMap> virtualGridForwardMapping;
  if (auto mapAttr = op.getVirtualGridInverseMappingAttr()) {
    virtualGridInverseMapping = mapAttr.getValue();
  }
  if (auto mapAttr = op.getVirtualGridForwardMappingAttr()) {
    virtualGridForwardMapping = mapAttr.getValue();
  }
  // Hoisted CB buffers carry CBLayoutAttr (per-core local shape); rebuild the
  // [1x1 grid + shard] memref with a ShardLayoutAttr, as tt-mlir does.
  if (auto cbLayout = dyn_cast<ttcore::CBLayoutAttr>(memref.getLayout())) {
    auto shardShape = memref.getShape();
    SmallVector<int64_t> fullShape(shardShape.size(), 1);
    fullShape.append(shardShape.begin(), shardShape.end());
    auto shardLayoutAttr = ttcore::ShardLayoutAttr::get(
        shardShape, memref.getElementType(), cbLayout.getBuffers());
    memref = MemRefType::get(fullShape, memref.getElementType(),
                             shardLayoutAttr, memref.getMemorySpace());
  }
  const bool hasVirtualGridMapping = virtualGridInverseMapping.has_value();
  if (hasVirtualGridMapping != virtualGridForwardMapping.has_value()) {
    return op.emitError("D2M: virtual grid maps must come in pairs");
  }

  D2MBuffer buffer;
  Type elementType = memref.getElementType();
  Dim2d elementShape{1, 1};
  ttcore::DataType dtype;
  if (auto tileType = dyn_cast<ttcore::TileType>(elementType)) {
    dtype = tileType.getDataType();
    elementShape = {static_cast<int32_t>(tileType.getHeight()),
                    static_cast<int32_t>(tileType.getWidth())};
  } else {
    dtype = ttcore::elementTypeToDataType(elementType);
  }
  FailureOr<uint8_t> d2mType = toD2MDataType(op, dtype);
  if (failed(d2mType)) {
    return failure();
  }
  buffer.dataType = *d2mType;
  buffer.address = op.getAddress();
  if (isMemrefDeviceDRAMMemspace(memref)) {
    buffer.kind = TT_IREE_TTEX_D2M_BUFFER_DRAM;
  } else if (isMemrefDeviceL1Memspace(memref)) {
    buffer.kind = TT_IREE_TTEX_D2M_BUFFER_L1;
  } else {
    return op.emitError("D2M: unsupported device memory space");
  }
  if (isa<ttcore::ShardLayoutAttr>(memref.getLayout())) {
    buffer.sharded =
        buffer.kind == TT_IREE_TTEX_D2M_BUFFER_DRAM
            ? createShardedBufferConfigForDRAMMemref(memref, device,
                                                     systemDesc)
            : createShardedBufferConfigForL1Memref(
                  memref, device, elementShape, systemDesc,
                  hasVirtualGridMapping, virtualGridForwardMapping);
    if (buffer.kind == TT_IREE_TTEX_D2M_BUFFER_L1) {
      buffer.circularBuffer = memrefTypeToCircularBufferConfig(
          memref, device, systemDesc, hasVirtualGridMapping);
    }
  } else {
    FailureOr<tt_iree_ttex_d2m_interleaved_config_t> interleaved =
        memrefTypeToInterleavedBufferConfig(op, memref);
    if (failed(interleaved)) {
      return failure();
    }
    buffer.interleaved = *interleaved;
  }
  return buffer;
}

FailureOr<uint8_t> toD2MArgType(Operation *anchor, ttkernel::ArgType type) {
  switch (type) {
  case ttkernel::ArgType::CBPort:
    return TT_IREE_TTEX_D2M_ARG_CB_PORT;
  case ttkernel::ArgType::BufferAddress:
    return TT_IREE_TTEX_D2M_ARG_BUFFER_ADDRESS;
  case ttkernel::ArgType::LocalSemaphore:
    return TT_IREE_TTEX_D2M_ARG_LOCAL_SEMAPHORE;
  case ttkernel::ArgType::NamedArgument:
    return TT_IREE_TTEX_D2M_ARG_NAMED_ARGUMENT;
  case ttkernel::ArgType::GlobalSemaphore:
    return TT_IREE_TTEX_D2M_ARG_GLOBAL_SEMAPHORE;
  case ttkernel::ArgType::Scalar:
    return TT_IREE_TTEX_D2M_ARG_SCALAR;
  case ttkernel::ArgType::TensorAccessorArgs:
    return TT_IREE_TTEX_D2M_ARG_TENSOR_ACCESSOR_ARGS;
  }
  return anchor->emitError("D2M: unknown kernel argument type");
}

LogicalResult appendKernelArgs(Operation *anchor,
                               ArrayRef<ttmetal::KernelArgAttr> args,
                               std::vector<tt_iree_ttex_d2m_kernel_arg_t> &out) {
  for (ttmetal::KernelArgAttr arg : args) {
    FailureOr<uint8_t> type = toD2MArgType(anchor, arg.getType());
    if (failed(type)) {
      return failure();
    }
    if (*type != TT_IREE_TTEX_D2M_ARG_CB_PORT &&
        *type != TT_IREE_TTEX_D2M_ARG_BUFFER_ADDRESS &&
        *type != TT_IREE_TTEX_D2M_ARG_LOCAL_SEMAPHORE &&
        *type != TT_IREE_TTEX_D2M_ARG_TENSOR_ACCESSOR_ARGS) {
      return anchor->emitError(
                 "D2M: kernel argument type not supported by tt-iree yet: ")
             << static_cast<int>(*type);
    }
    out.push_back({*type, static_cast<uint32_t>(arg.getOperandIndex())});
  }
  return success();
}

FailureOr<D2MKernel> kernelFor(ttmetal::EnqueueProgramOp op,
                               Attribute configAttr,
                               const SymbolTable &symbolTable) {
  auto config = cast<ttmetal::KernelConfigInterface>(configAttr);
  D2MKernel kernel;
  kernel.symbol = config.getKernelSymbol().getRootReference().str();
  auto entry = symbolTable.lookup<func::FuncOp>(kernel.symbol);
  if (!entry) {
    return op.emitError("D2M: missing kernel ") << kernel.symbol;
  }
  llvm::raw_string_ostream os(kernel.source);
  if (failed(ttkernel::translateKernelFuncToCpp(entry, os)) ||
      kernel.source.empty()) {
    return op.emitError("D2M: cannot translate kernel ") << kernel.symbol;
  }
  kernel.coreRanges = {
      toCoreRange(cast<ttmetal::CoreRangeAttr>(config.getCoreRange()))};
  auto args = cast<ttmetal::KernelArgsAttr>(config.getKernelArgs());
  if (failed(appendKernelArgs(op, args.getCtArgs(), kernel.ctArgs)) ||
      failed(appendKernelArgs(op, args.getCommonRtArgs(),
                              kernel.commonRtArgs)) ||
      failed(appendKernelArgs(op, args.getRtArgs(), kernel.rtArgs))) {
    return failure();
  }
  if (auto noc = dyn_cast<ttmetal::NocConfigAttr>(configAttr)) {
    if (noc.getFabricConfigIndex()) {
      return op.emitError("D2M: fabric kernels are not supported");
    }
    kernel.type = TT_IREE_TTEX_D2M_KERNEL_DATA_MOVEMENT;
    kernel.dmProcessor = static_cast<uint8_t>(noc.getDmCoreIndex());
    kernel.nocIndex = static_cast<uint8_t>(noc.getNocIndex());
  } else if (auto compute = dyn_cast<ttmetal::ComputeConfigAttr>(configAttr)) {
    kernel.type = TT_IREE_TTEX_D2M_KERNEL_COMPUTE;
    kernel.mathFidelity = static_cast<uint8_t>(compute.getMathFidelity());
    kernel.fp32DestAccEn = compute.getFp32DestAccEn();
    kernel.dstFullSyncEn = compute.getDstFullSyncEn();
    kernel.mathApproxMode = compute.getMathApproxMode();
    for (ttmetal::UnpackToDestMode mode : compute.getUnpackToDestMode()) {
      kernel.unpackToDestMode.push_back(
          mode == ttmetal::UnpackToDestMode::Fp32 ? 1 : 0);
    }
  } else {
    return op.emitError("D2M: ethernet kernels are not supported");
  }
  return kernel;
}

} // namespace

LogicalResult serializeD2MTTMetalModule(ModuleOp root, D2MDispatch &out) {
  ModuleOp module = root;
  for (Operation &op : root.getBody()->getOperations()) {
    if (auto deviceModule = dyn_cast<ttcore::DeviceModuleOp>(op)) {
      module = cast<ModuleOp>(deviceModule.getBodyRegion().front().front());
    } else if (auto cpuModule = dyn_cast<ttcore::CPUModuleOp>(op)) {
      auto nested = cast<ModuleOp>(cpuModule.getBodyRegion().front().front());
      if (!nested.getBody()->empty()) {
        return cpuModule.emitError("D2M: CPU-hoisted ops are not supported");
      }
    }
  }
  auto systemDesc =
      module->getAttrOfType<ttcore::SystemDescAttr>(ttcore::SystemDescAttr::name);
  if (!systemDesc) {
    return module.emitError("D2M: missing ttcore.system_desc");
  }
  SymbolTable symbolTable(module);
  func::FuncOp entry;
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func.isPublic()) {
      if (entry) {
        return func.emitError("D2M: expected one public function");
      }
      entry = func;
    }
  }
  if (!entry || !entry.getBody().hasOneBlock()) {
    return module.emitError("D2M: missing host function");
  }
  ttcore::DeviceAttr device = ttcore::lookupDevice(entry);

  DenseMap<Value, uint32_t> bufferIndex;
  auto addBuffer = [&](Value value, D2MBuffer buffer) {
    uint32_t index = out.buffers.size();
    out.buffers.push_back(std::move(buffer));
    bufferIndex[value] = index;
    return index;
  };
  auto lookup = [&](Operation *op, Value value) -> FailureOr<uint32_t> {
    auto it = bufferIndex.find(value);
    if (it == bufferIndex.end()) {
      return op->emitError("D2M: operand is not a known buffer");
    }
    return it->second;
  };
  auto isHost = [&](uint32_t index) {
    return out.buffers[index].kind == TT_IREE_TTEX_D2M_BUFFER_HOST;
  };

  for (BlockArgument arg : entry.getArguments()) {
    auto memref = dyn_cast<MemRefType>(arg.getType());
    if (!memref) {
      return entry.emitError("D2M: scalar inputs are not supported");
    }
    FailureOr<D2MBuffer> buffer = hostBufferFor(entry, memref);
    if (failed(buffer)) {
      return failure();
    }
    out.inputBuffers.push_back(addBuffer(arg, std::move(*buffer)));
  }

  auto command = [&](uint8_t type, uint32_t src, uint32_t dst,
                     uint32_t program = 0) {
    out.commands.push_back({type, src, dst, program});
  };
  for (Operation &op : entry.getBody().front()) {
    if (op.getNumRegions() != 0) {
      return op.emitError("D2M: unexpected op with regions in host function");
    }
    if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      FailureOr<D2MBuffer> buffer = hostBufferFor(&op, alloc.getType());
      if (failed(buffer)) {
        return failure();
      }
      uint32_t index = addBuffer(alloc.getResult(), std::move(*buffer));
      command(TT_IREE_TTEX_D2M_COMMAND_HOST_ALLOC, 0, index);
    } else if (auto create = dyn_cast<ttmetal::CreateBufferOp>(op)) {
      FailureOr<D2MBuffer> buffer = deviceBufferFor(create, device, systemDesc);
      if (failed(buffer)) {
        return failure();
      }
      uint32_t index = addBuffer(create.getResult(), std::move(*buffer));
      command(TT_IREE_TTEX_D2M_COMMAND_CREATE_BUFFER, 0, index);
    } else if (auto dealloc = dyn_cast<ttmetal::DeallocateBufferOp>(op)) {
      FailureOr<uint32_t> index = lookup(&op, dealloc.getInput());
      if (failed(index)) {
        return failure();
      }
      command(TT_IREE_TTEX_D2M_COMMAND_DEALLOCATE_BUFFER, 0, *index);
    } else if (auto write = dyn_cast<ttmetal::EnqueueWriteBufferOp>(op)) {
      FailureOr<uint32_t> src = lookup(&op, write.getInput());
      FailureOr<uint32_t> dst = lookup(&op, write.getOutput());
      if (failed(src) || failed(dst)) {
        return failure();
      }
      if (!isHost(*src) || isHost(*dst)) {
        return op.emitError("D2M: write must go from host to device");
      }
      command(TT_IREE_TTEX_D2M_COMMAND_WRITE_BUFFER, *src, *dst);
    } else if (auto read = dyn_cast<ttmetal::EnqueueReadBufferOp>(op)) {
      FailureOr<uint32_t> src = lookup(&op, read.getInput());
      FailureOr<uint32_t> dst = lookup(&op, read.getOutput());
      if (failed(src) || failed(dst)) {
        return failure();
      }
      if (isHost(*src) || !isHost(*dst)) {
        return op.emitError("D2M: read must go from device to host");
      }
      command(TT_IREE_TTEX_D2M_COMMAND_READ_BUFFER, *src, *dst);
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      FailureOr<uint32_t> src = lookup(&op, copy.getSource());
      FailureOr<uint32_t> dst = lookup(&op, copy.getTarget());
      if (failed(src) || failed(dst)) {
        return failure();
      }
      if (!isHost(*src) || !isHost(*dst)) {
        return op.emitError("D2M: copies must be between host buffers");
      }
      command(TT_IREE_TTEX_D2M_COMMAND_HOST_COPY, *src, *dst);
    } else if (auto enqueue = dyn_cast<ttmetal::EnqueueProgramOp>(op)) {
      if (enqueue.getFabricConnectionConfigsAttr()) {
        return op.emitError("D2M: fabric programs are not supported");
      }
      D2MProgram program;
      SmallVector<uint32_t> semaphoreInitialValues;
      bool hasSemaphores = false;
      for (Value arg : enqueue.getArgs()) {
        if (auto semaphore =
                arg.getDefiningOp<ttmetal::CreateLocalSemaphoreOp>()) {
          std::optional<uint32_t> initial = semaphore.getInitialValue();
          program.args.push_back(TT_IREE_TTEX_D2M_NO_BUFFER);
          semaphoreInitialValues.push_back(initial.value_or(0));
          hasSemaphores = true;
          continue;
        }
        if (!isa<MemRefType>(arg.getType())) {
          return op.emitError(
              "D2M: only buffer and local semaphore program arguments are "
              "supported");
        }
        FailureOr<uint32_t> index = lookup(&op, arg);
        if (failed(index)) {
          return failure();
        }
        program.args.push_back(*index);
        semaphoreInitialValues.push_back(0);
      }
      if (hasSemaphores) {
        program.semaphoreInitialValues.assign(semaphoreInitialValues.begin(),
                                              semaphoreInitialValues.end());
      }
      if (auto outputArgs = enqueue->getAttrOfType<DenseI64ArrayAttr>(
              ttmetal::kOutputArgsAttrName)) {
        std::vector<uint32_t> written;
        for (int64_t arg : outputArgs.asArrayRef()) {
          if (arg < 0 || static_cast<size_t>(arg) >= program.args.size() ||
              program.args[arg] == TT_IREE_TTEX_D2M_NO_BUFFER) {
            return op.emitError("D2M: output arg ")
                   << arg << " is not a buffer arg";
          }
          written.push_back(static_cast<uint32_t>(arg));
        }
        program.writtenArgs = std::move(written);
      }
      for (auto [port, cb] :
           llvm::zip(enqueue.getCbPorts(), enqueue.getCbs())) {
        FailureOr<uint32_t> index = lookup(&op, cb);
        if (failed(index)) {
          return failure();
        }
        if (!out.buffers[*index].circularBuffer) {
          return op.emitError("D2M: circular buffer without CB config");
        }
        program.cbPorts.push_back(static_cast<uint32_t>(port));
        program.cbBuffers.push_back(*index);
      }
      for (Attribute config : enqueue.getKernelConfigs()) {
        FailureOr<D2MKernel> kernel = kernelFor(enqueue, config, symbolTable);
        if (failed(kernel)) {
          return failure();
        }
        program.kernels.push_back(std::move(*kernel));
      }
      uint32_t programIndex = out.programs.size();
      out.programs.push_back(std::move(program));
      command(TT_IREE_TTEX_D2M_COMMAND_ENQUEUE_PROGRAM, 0, 0, programIndex);
    } else if (isa<ttmetal::FinishOp>(op)) {
      command(TT_IREE_TTEX_D2M_COMMAND_FINISH, 0, 0);
    } else if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      for (Value result : ret.getOperands()) {
        FailureOr<uint32_t> index = lookup(&op, result);
        if (failed(index)) {
          return failure();
        }
        if (!isHost(*index)) {
          return op.emitError("D2M: results must be host buffers");
        }
        out.outputBuffers.push_back(*index);
      }
    } else if (isa<arith::ConstantOp, ttmetal::CreateLocalSemaphoreOp>(op)) {
      // Local semaphores are created per kernel argument (see
      // D2MProgramDef.semaphore_initial_values).
      continue;
    } else {
      return op.emitError("D2M: host op not supported by tt-iree: ")
             << op.getName();
    }
  }
  return success();
}

void buildD2MDispatchDesc(const D2MDispatch &dispatch, D2MDispatchDesc &out) {
  // Reserve so the pointers stored below stay valid.
  out.buffers.resize(dispatch.buffers.size());
  out.sharded.reserve(dispatch.buffers.size());
  out.circularBuffers.reserve(dispatch.buffers.size());
  for (size_t i = 0; i < dispatch.buffers.size(); ++i) {
    const D2MBuffer &buffer = dispatch.buffers[i];
    tt_iree_ttex_d2m_buffer_desc_t &desc = out.buffers[i];
    desc = {};
    desc.kind = buffer.kind;
    desc.address = buffer.address;
    desc.data_type = buffer.dataType;
    desc.rank = buffer.shape.size();
    desc.shape = buffer.shape.data();
    desc.host_strides = buffer.hostStrides.data();
    desc.host_volume = buffer.hostVolume;
    desc.element_size = buffer.elementSize;
    if (buffer.sharded) {
      tt_iree_ttex_d2m_sharded_config_t config = buffer.sharded->config;
      config.shard_core_range_count = buffer.sharded->shardCoreRanges.size();
      config.shard_core_ranges = buffer.sharded->shardCoreRanges.data();
      config.dist_rank = buffer.sharded->distShardShapeInPages.size();
      config.dist_tensor_shape_in_pages =
          buffer.sharded->distTensorShapeInPages.data();
      config.dist_shard_shape_in_pages =
          buffer.sharded->distShardShapeInPages.data();
      config.dist_core_count = buffer.sharded->distCores.size() / 2;
      config.dist_cores = buffer.sharded->distCores.data();
      out.sharded.push_back(config);
      desc.sharded = &out.sharded.back();
    }
    if (buffer.interleaved) {
      desc.interleaved = &*buffer.interleaved;
    }
    if (buffer.circularBuffer) {
      tt_iree_ttex_d2m_cb_config_t config = buffer.circularBuffer->config;
      config.core_range_count = buffer.circularBuffer->coreRanges.size();
      config.core_ranges = buffer.circularBuffer->coreRanges.data();
      out.circularBuffers.push_back(config);
      desc.circular_buffer = &out.circularBuffers.back();
    }
  }
  out.kernels.resize(dispatch.programs.size());
  out.programs.resize(dispatch.programs.size());
  for (size_t i = 0; i < dispatch.programs.size(); ++i) {
    const D2MProgram &program = dispatch.programs[i];
    auto &kernels = out.kernels[i];
    kernels.resize(program.kernels.size());
    for (size_t j = 0; j < program.kernels.size(); ++j) {
      const D2MKernel &kernel = program.kernels[j];
      tt_iree_ttex_d2m_kernel_desc_t &desc = kernels[j];
      desc = {};
      desc.symbol = kernel.symbol.c_str();
      desc.source = kernel.source.c_str();
      desc.type = kernel.type;
      desc.core_range_count = kernel.coreRanges.size();
      desc.core_ranges = kernel.coreRanges.data();
      desc.dm_processor = kernel.dmProcessor;
      desc.noc_index = kernel.nocIndex;
      desc.math_fidelity = kernel.mathFidelity;
      desc.fp32_dest_acc_en = kernel.fp32DestAccEn;
      desc.dst_full_sync_en = kernel.dstFullSyncEn;
      desc.math_approx_mode = kernel.mathApproxMode;
      desc.unpack_to_dest_mode_count = kernel.unpackToDestMode.size();
      desc.unpack_to_dest_mode = kernel.unpackToDestMode.data();
      desc.ct_arg_count = kernel.ctArgs.size();
      desc.ct_args = kernel.ctArgs.data();
      desc.common_rt_arg_count = kernel.commonRtArgs.size();
      desc.common_rt_args = kernel.commonRtArgs.data();
      desc.rt_arg_count = kernel.rtArgs.size();
      desc.rt_args = kernel.rtArgs.data();
    }
    tt_iree_ttex_d2m_program_desc_t &desc = out.programs[i];
    desc = {};
    desc.arg_count = program.args.size();
    desc.args = program.args.data();
    desc.semaphore_initial_values = program.semaphoreInitialValues.empty()
                                        ? nullptr
                                        : program.semaphoreInitialValues.data();
    desc.written_args_known = program.writtenArgs.has_value();
    desc.written_arg_count =
        program.writtenArgs ? program.writtenArgs->size() : 0;
    desc.written_args = program.writtenArgs ? program.writtenArgs->data()
                                            : nullptr;
    desc.cb_count = program.cbPorts.size();
    desc.cb_ports = program.cbPorts.data();
    desc.cb_buffers = program.cbBuffers.data();
    desc.kernel_count = kernels.size();
    desc.kernels = kernels.data();
  }
  auto toBindingRefs = [](const std::vector<D2MBindingRef> &refs,
                          std::vector<tt_iree_ttex_d2m_binding_ref_t> &out) {
    for (const D2MBindingRef &ref : refs) {
      tt_iree_ttex_d2m_binding_ref_t value = {};
      value.binding = ref.binding;
      value.byte_offset_constant = ref.byteOffsetConstant;
      value.byte_offset = static_cast<uint64_t>(ref.byteOffset);
      value.byte_length = static_cast<uint64_t>(ref.byteLength);
      out.push_back(value);
    }
  };
  toBindingRefs(dispatch.inputBindings, out.inputBindings);
  toBindingRefs(dispatch.outputBindings, out.outputBindings);

  out.desc = {};
  out.desc.buffer_count = out.buffers.size();
  out.desc.buffers = out.buffers.data();
  out.desc.input_count = dispatch.inputBuffers.size();
  out.desc.inputs = dispatch.inputBuffers.data();
  out.desc.input_bindings = out.inputBindings.data();
  out.desc.output_count = dispatch.outputBuffers.size();
  out.desc.outputs = dispatch.outputBuffers.data();
  out.desc.output_bindings = out.outputBindings.data();
  out.desc.program_count = out.programs.size();
  out.desc.programs = out.programs.data();
  out.desc.command_count = dispatch.commands.size();
  out.desc.commands = dispatch.commands.data();
}

} // namespace mlir::iree_compiler::tenstorrent
