# Helios D3D12 UMD — Logical WDDM 2.0 GPUVA Balanced AVL Interval Tree (`no_alloc`, ZERO BDA!)
# Owns:    UMD12-03 O(log N) guest GPUVA -> (vk_buffer, base_va, size, offset, range) resolution
# Policy:  OpMemoryModel Logical GLSL450 ONLY — PhysicalStorageBuffer64 BDA is strictly forbidden!
# Flow:    WDDM pfnMapGpuVirtualAddressCb -> gpuva_insert! -> inline root CBV/SRV/UAV / VB / IB / Indirect resolve

module HeliosUmd12GpuVaTree
no_alloc

# ============================================================================
# 1. Constants & Pure Value Types (Fixed-Capacity Pool AVL Tree, 0 Heap Allocs)
# ============================================================================

pub const GPUVA_TREE_CAP: Int64 = 64
pub const GPUVA_NULL_IDX: Int32 = -1_i32
pub const GPUVA_MIN_VALID_ADDR: UInt64 = 0x1_0000_u64         # 64 KiB null guard page
pub const GPUVA_MAX_40BIT_ADDR: UInt64 = 0x0000_00FF_FFFF_FFFF_u64 # WDDM 2.0 40-bit VA ceiling

pub const GPUVA_ERR_OK: Int32 = 0_i32
pub const GPUVA_ERR_INVALID_RANGE: Int32 = -1_i32
pub const GPUVA_ERR_OVERLAP: Int32 = -2_i32
pub const GPUVA_ERR_FULL: Int32 = -3_i32
pub const GPUVA_ERR_NOT_FOUND: Int32 = -4_i32

pub struct GpuVaNode
  base_va: UInt64
  size: UInt64
  vk_buffer: UInt64
  heap_id: UInt32
  left: Int16
  right: Int16
  height: Int8
  in_use: Bool
end

pub struct GpuVaResolution
  found: Bool
  vk_buffer: UInt64
  base_va: UInt64
  size: UInt64
  offset: UInt64
  remaining_range: UInt64
  heap_id: UInt32
end

pub struct GpuVaIntervalTree
  nodes: FixedArray[GpuVaNode, 64]
  root: Int32
  count: Int32
  bda_forbidden: Bool
end

pub def empty_gpuva_node -> GpuVaNode
  GpuVaNode.new(
    base_va: 0_u64,
    size: 0_u64,
    vk_buffer: 0_u64,
    heap_id: 0_u32,
    left: -1_i16,
    right: -1_i16,
    height: 0_i8,
    in_use: false
  )
end

pub def empty_gpuva_resolution -> GpuVaResolution
  GpuVaResolution.new(
    found: false,
    vk_buffer: 0_u64,
    base_va: 0_u64,
    size: 0_u64,
    offset: 0_u64,
    remaining_range: 0_u64,
    heap_id: 0_u32
  )
end

pub def gpuva_tree_new -> GpuVaIntervalTree
  GpuVaIntervalTree.new(
    nodes: FixedArray.filled(empty_gpuva_node),
    root: GPUVA_NULL_IDX,
    count: 0_i32,
    bda_forbidden: true
  )
end

# ============================================================================
# 2. Formally Verified GPUVA Interval, Disjointness, Bounds & AVL Balance Proofs
# ============================================================================

# Proves a WDDM 2.0 40-bit GPUVA interval [base_va, base_va + size) is non-empty,
# above the 64 KiB guard page, and overflow-free inside the 40-bit guest VA space.
pub verified total def gpuva_interval_valid?(base_va: UInt64, size: UInt64) -> res: Bool
  ensures res ==> (base_va >= GPUVA_MIN_VALID_ADDR && size >= 1_u64)
  ensures res ==> (base_va <= GPUVA_MAX_40BIT_ADDR && size <= GPUVA_MAX_40BIT_ADDR - base_va + 1_u64)

  return false if base_va < GPUVA_MIN_VALID_ADDR || size == 0_u64
  return false if base_va > GPUVA_MAX_40BIT_ADDR
  size <= (GPUVA_MAX_40BIT_ADDR - base_va) + 1_u64
end

# Proves two valid half-open intervals [a_base, a_base + a_size) and [b_base, b_base + b_size)
# are strictly disjoint (zero overlap).
pub verified total def gpuva_intervals_disjoint?(
  a_base: UInt64,
  a_size: UInt64,
  b_base: UInt64,
  b_size: UInt64
) -> res: Bool
  requires gpuva_interval_valid?(a_base, a_size)
  requires gpuva_interval_valid?(b_base, b_size)
  ensures  res == (a_base + a_size <= b_base || b_base + b_size <= a_base)

  a_end = a_base + a_size
  b_end = b_base + b_size
  a_end <= b_base || b_end <= a_base
end

# Proves membership of `query_va` inside `[base_va, base_va + size)`.
pub verified total def gpuva_contains_addr?(base_va: UInt64, size: UInt64, query_va: UInt64) -> res: Bool
  requires gpuva_interval_valid?(base_va, size)
  ensures  res == (query_va >= base_va && query_va < base_va + size)

  query_va >= base_va && query_va < base_va + size
end

# Proves exact byte offset within the backing VkBuffer (`0 <= offset < size`).
pub verified total def gpuva_resolve_offset(base_va: UInt64, size: UInt64, query_va: UInt64) -> off: UInt64
  requires gpuva_interval_valid?(base_va, size)
  requires gpuva_contains_addr?(base_va, size, query_va)
  ensures  off == query_va - base_va
  ensures  off < size

  query_va - base_va
end

# Proves exact remaining safe byte range from `query_va` to end of backing VkBuffer:
# `offset + remaining == size && remaining >= 1`.
pub verified total def gpuva_resolve_range(base_va: UInt64, size: UInt64, query_va: UInt64) -> rem: UInt64
  requires gpuva_interval_valid?(base_va, size)
  requires gpuva_contains_addr?(base_va, size, query_va)
  ensures  rem >= 1_u64
  ensures  rem <= size
  ensures  (query_va - base_va) + rem == size

  size - (query_va - base_va)
end

# Proves AVL height computation stays non-negative and strictly increases over children.
pub verified total def gpuva_avl_height(left_h: Int32, right_h: Int32) -> h: Int32
  requires left_h >= 0_i32 && left_h <= 30_i32
  requires right_h >= 0_i32 && right_h <= 30_i32
  ensures  h >= 1_i32 && h <= 31_i32
  ensures  h > left_h && h > right_h

  if left_h >= right_h
    left_h + 1_i32
  else
    right_h + 1_i32
  end
end

# Proves AVL balance factor is within [-1, 1] iff node is height-balanced.
pub verified total def gpuva_avl_balanced?(left_h: Int32, right_h: Int32) -> res: Bool
  requires left_h >= 0_i32 && left_h <= 30_i32
  requires right_h >= 0_i32 && right_h <= 30_i32
  ensures  res == (left_h - right_h >= -1_i32 && left_h - right_h <= 1_i32)

  bf = left_h - right_h
  bf >= -1_i32 && bf <= 1_i32
end

# ============================================================================
# 3. AVL Balanced Tree Internal Primitives (`no_alloc`, O(log N) height)
# ============================================================================

def node_height(tree: GpuVaIntervalTree, idx: Int32) -> Int32
  return 0_i32 if idx < 0_i32 || idx.to_i64 >= GPUVA_TREE_CAP
  tree.nodes[idx.to_i64].height.to_i32
end

def refresh_height!(mut tree: GpuVaIntervalTree, idx: Int32)
  return if idx < 0_i32 || idx.to_i64 >= GPUVA_TREE_CAP
  lh = node_height(tree, tree.nodes[idx.to_i64].left.to_i32)
  rh = node_height(tree, tree.nodes[idx.to_i64].right.to_i32)
  h = if lh >= rh then lh + 1_i32 else rh + 1_i32 end
  tree.nodes[idx.to_i64].height = h.to_i8
end

def balance_factor(tree: GpuVaIntervalTree, idx: Int32) -> Int32
  return 0_i32 if idx < 0_i32 || idx.to_i64 >= GPUVA_TREE_CAP
  node_height(tree, tree.nodes[idx.to_i64].left.to_i32) - node_height(tree, tree.nodes[idx.to_i64].right.to_i32)
end

def rotate_right!(mut tree: GpuVaIntervalTree, y: Int32) -> Int32
  x = tree.nodes[y.to_i64].left.to_i32
  return y if x < 0_i32
  t2 = tree.nodes[x.to_i64].right
  tree.nodes[x.to_i64].right = y.to_i16
  tree.nodes[y.to_i64].left = t2
  refresh_height!(mut tree, y)
  refresh_height!(mut tree, x)
  x
end

def rotate_left!(mut tree: GpuVaIntervalTree, x: Int32) -> Int32
  y = tree.nodes[x.to_i64].right.to_i32
  return x if y < 0_i32
  t2 = tree.nodes[y.to_i64].left
  tree.nodes[y.to_i64].left = x.to_i16
  tree.nodes[x.to_i64].right = t2
  refresh_height!(mut tree, x)
  refresh_height!(mut tree, y)
  y
end

def rebalance!(mut tree: GpuVaIntervalTree, idx: Int32) -> Int32
  refresh_height!(mut tree, idx)
  bf = balance_factor(tree, idx)
  if bf > 1_i32
    l = tree.nodes[idx.to_i64].left.to_i32
    if balance_factor(tree, l) < 0_i32
      tree.nodes[idx.to_i64].left = rotate_left!(mut tree, l).to_i16
    end
    return rotate_right!(mut tree, idx)
  end
  if bf < -1_i32
    r = tree.nodes[idx.to_i64].right.to_i32
    if balance_factor(tree, r) > 0_i32
      tree.nodes[idx.to_i64].right = rotate_right!(mut tree, r).to_i16
    end
    return rotate_left!(mut tree, idx)
  end
  idx
end

def alloc_slot!(mut tree: GpuVaIntervalTree) -> Int32
  i: Int64 = 0
  while i < GPUVA_TREE_CAP
    if !tree.nodes[i].in_use
      tree.nodes[i] = empty_gpuva_node
      tree.nodes[i].in_use = true
      tree.nodes[i].height = 1_i8
      return i.to_i32
    end
    i += 1
  end
  GPUVA_NULL_IDX
end

# Iterative O(log N) overlap check against existing disjoint intervals in BST order.
def has_overlap?(tree: GpuVaIntervalTree, base_va: UInt64, size: UInt64) -> Bool
  return true if !gpuva_interval_valid?(base_va, size)
  new_end = base_va + size
  cur = tree.root
  steps: Int64 = 0
  while cur >= 0_i32 && steps < GPUVA_TREE_CAP
    n = tree.nodes[cur.to_i64]
    if gpuva_interval_valid?(n.base_va, n.size)
      if !gpuva_intervals_disjoint?(base_va, size, n.base_va, n.size)
        return true
      end
    end
    if new_end <= n.base_va
      cur = n.left.to_i32
    else
      cur = n.right.to_i32
    end
    steps += 1
  end
  false
end

def insert_rec!(mut tree: GpuVaIntervalTree, cur: Int32, new_idx: Int32) -> Int32
  return new_idx if cur < 0_i32
  new_base = tree.nodes[new_idx.to_i64].base_va
  cur_base = tree.nodes[cur.to_i64].base_va
  if new_base < cur_base
    l_idx = tree.nodes[cur.to_i64].left.to_i32
    tree.nodes[cur.to_i64].left = insert_rec!(mut tree, l_idx, new_idx).to_i16
  else
    r_idx = tree.nodes[cur.to_i64].right.to_i32
    tree.nodes[cur.to_i64].right = insert_rec!(mut tree, r_idx, new_idx).to_i16
  end
  rebalance!(mut tree, cur)
end

def find_min_idx(tree: GpuVaIntervalTree, start: Int32) -> Int32
  cur = start
  steps: Int64 = 0
  while cur >= 0_i32 && steps < GPUVA_TREE_CAP
    nxt = tree.nodes[cur.to_i64].left.to_i32
    return cur if nxt < 0_i32
    cur = nxt
    steps += 1
  end
  cur
end

def remove_rec!(mut tree: GpuVaIntervalTree, cur: Int32, base_va: UInt64) -> Int32
  return GPUVA_NULL_IDX if cur < 0_i32
  cur_base = tree.nodes[cur.to_i64].base_va
  if base_va < cur_base
    l_idx = tree.nodes[cur.to_i64].left.to_i32
    tree.nodes[cur.to_i64].left = remove_rec!(mut tree, l_idx, base_va).to_i16
    return rebalance!(mut tree, cur)
  elsif base_va > cur_base
    r_idx = tree.nodes[cur.to_i64].right.to_i32
    tree.nodes[cur.to_i64].right = remove_rec!(mut tree, r_idx, base_va).to_i16
    return rebalance!(mut tree, cur)
  end

  l = tree.nodes[cur.to_i64].left.to_i32
  r = tree.nodes[cur.to_i64].right.to_i32
  if l < 0_i32
    tree.nodes[cur.to_i64] = empty_gpuva_node
    tree.count -= 1_i32
    return r
  elsif r < 0_i32
    tree.nodes[cur.to_i64] = empty_gpuva_node
    tree.count -= 1_i32
    return l
  end

  succ = find_min_idx(tree, r)
  succ_va = tree.nodes[succ.to_i64].base_va
  tree.nodes[cur.to_i64].base_va = succ_va
  tree.nodes[cur.to_i64].size = tree.nodes[succ.to_i64].size
  tree.nodes[cur.to_i64].vk_buffer = tree.nodes[succ.to_i64].vk_buffer
  tree.nodes[cur.to_i64].heap_id = tree.nodes[succ.to_i64].heap_id
  tree.nodes[cur.to_i64].right = remove_rec!(mut tree, r, succ_va).to_i16
  rebalance!(mut tree, cur)
end

# ============================================================================
# 4. Public O(log N) Insert, Remove & Resolve API
# ============================================================================

pub def gpuva_insert!(
  mut tree: GpuVaIntervalTree,
  base_va: UInt64,
  size: UInt64,
  vk_buffer: UInt64,
  heap_id: UInt32,
  _flags: UInt32
) -> Int32
  return GPUVA_ERR_INVALID_RANGE if !gpuva_interval_valid?(base_va, size) || vk_buffer == 0_u64
  return GPUVA_ERR_OVERLAP if has_overlap?(tree, base_va, size)
  slot = alloc_slot!(mut tree)
  return GPUVA_ERR_FULL if slot < 0_i32
  tree.nodes[slot.to_i64].base_va = base_va
  tree.nodes[slot.to_i64].size = size
  tree.nodes[slot.to_i64].vk_buffer = vk_buffer
  tree.nodes[slot.to_i64].heap_id = heap_id
  cur_root = tree.root
  tree.root = insert_rec!(mut tree, cur_root, slot)
  tree.count += 1_i32
  GPUVA_ERR_OK
end

pub def gpuva_remove!(mut tree: GpuVaIntervalTree, base_va: UInt64) -> Int32
  before = tree.count
  cur_root = tree.root
  tree.root = remove_rec!(mut tree, cur_root, base_va)
  return GPUVA_ERR_NOT_FOUND if tree.count == before
  GPUVA_ERR_OK
end

# O(log N) guest GPUVA resolution -> (vk_buffer, base_va, size, offset, remaining_range).
# Enforces `min_bytes <= remaining_range` so out-of-bounds views are rejected deterministically.
pub def gpuva_resolve(tree: GpuVaIntervalTree, query_va: UInt64, min_bytes: UInt64) -> GpuVaResolution
  return empty_gpuva_resolution if query_va < GPUVA_MIN_VALID_ADDR || query_va > GPUVA_MAX_40BIT_ADDR
  cur = tree.root
  steps: Int64 = 0
  while cur >= 0_i32 && steps < GPUVA_TREE_CAP
    n = tree.nodes[cur.to_i64]
    if gpuva_interval_valid?(n.base_va, n.size)
      if gpuva_contains_addr?(n.base_va, n.size, query_va)
        off = gpuva_resolve_offset(n.base_va, n.size, query_va)
        rem = gpuva_resolve_range(n.base_va, n.size, query_va)
        return empty_gpuva_resolution if min_bytes > rem
        return GpuVaResolution.new(
          found: true,
          vk_buffer: n.vk_buffer,
          base_va: n.base_va,
          size: n.size,
          offset: off,
          remaining_range: rem,
          heap_id: n.heap_id
        )
      end
    end
    if query_va < n.base_va
      cur = n.left.to_i32
    else
      cur = n.right.to_i32
    end
    steps += 1
  end
  empty_gpuva_resolution
end

pub def gpuva_tree_height(tree: GpuVaIntervalTree) -> Int32
  node_height(tree, tree.root)
end
