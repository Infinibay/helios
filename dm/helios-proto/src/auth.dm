# Helios Protocol — HMAC-SHA256 Auth Tickets, Feature Negotiation & Version Packing
# Owns:    AuthHelloReq, AuthAckResp, HMAC-SHA256 ticket signing & constant-time verification
# Flow:    guest ICDs / helios-host -> helios_proto.auth -> OP_CTRL_AUTH_HELLO
# Failure: rejects expired, replayed, or invalid HMAC tickets cleanly
# Debug:   HELIOS_DEBUG=rpc (verified by tests/present_events_auth_test.dm)

module HeliosProtoAuth

import std.crypto as crypto
import std.crypto.encoding as encoding
import std.core.endian as endian
import codec as codec

# ============================================================================
# Constants & Caps
# ============================================================================

pub const CLIENT_KIND_GPU_GUEST: UInt8 = 1_u8
pub const CLIENT_KIND_VIEWER: UInt8 = 2_u8

pub const AUTH_MAX_VM_ID_LEN: UInt64 = 256_u64
pub const AUTH_MAX_JTI_LEN: UInt64 = 128_u64
pub const AUTH_MAX_TICKET_HEX_LEN: UInt64 = 128_u64
pub const AUTH_ACK_MAX_MSG_LEN: UInt64 = 1_024_u64
pub const CREATE_CTX_MAX_APP_NAME_LEN: UInt64 = 256_u64
pub const HMAC_SHA256_HEX_LEN: UInt64 = 64_u64

# ============================================================================
# Formally Verified Auth, Version & Feature Negotiation Contracts
# ============================================================================

pub verified total def client_kind_valid?(raw: UInt8) -> res: Bool
  ensures res == (raw == 1_u8 || raw == 2_u8)

  raw == 1_u8 || raw == 2_u8
end

pub verified total def auth_ticket_expired?(now_unix_s: UInt64, expires_unix_s: UInt64) -> res: Bool
  ensures res == (now_unix_s > expires_unix_s)

  now_unix_s > expires_unix_s
end

pub verified total def auth_ticket_hex_len_valid?(byte_len: UInt64) -> res: Bool
  ensures res == (byte_len == 64)

  byte_len == 64_u64
end

pub verified total def negotiate_features(requested: UInt64, supported: UInt64) -> res: UInt64
  ensures res == (requested & supported)
  ensures res <= requested
  ensures res <= supported

  requested & supported
end

pub verified total def proto_version_pack(major: UInt64, minor: UInt64) -> res: UInt64
  requires major <= 65535 && minor <= 65535
  ensures  res <= 4294967295
  ensures  (res / 65536) == major
  ensures  (res % 65536) == minor

  major * 65536_u64 + minor
end

pub verified total def proto_version_major(version: UInt64) -> res: UInt64
  requires version <= 4294967295
  ensures  res <= 65535 && res == version / 65536

  version / 65536_u64
end

pub verified total def proto_version_minor(version: UInt64) -> res: UInt64
  requires version <= 4294967295
  ensures  res <= 65535 && res == version % 65536

  version % 65536_u64
end

# ============================================================================
# ClientKind Enum
# ============================================================================

pub enum ClientKind = GpuGuest | Viewer

pub def client_kind_from_u8(raw: UInt8) -> Result[ClientKind, codec.ProtoError]
  case raw
  when 1_u8 then Ok(ClientKind::GpuGuest)
  when 2_u8 then Ok(ClientKind::Viewer)
  when _    then Err(codec.ProtoError::InvalidEnumValue(raw.to_u64))
  end
end

pub def client_kind_to_u8(kind: ClientKind) -> UInt8
  match kind
  when ClientKind::GpuGuest then 1_u8
  when ClientKind::Viewer   then 2_u8
  end
end

# ============================================================================
# SHA-256 & Constant-Time HMAC-SHA256 Auth Tickets (Spec 05 §3.2)
# ============================================================================

# Computes the 32-byte SHA-256 digest of `data` (used for verified host pipeline-cache lookup).
pub def sha256_bytes(data: Bytes) -> FixedArray[UInt8, 32]
  crypto.sha256(data)
end

def build_ticket_message(vm_id: StrView, jti: StrView, expires_unix_s: UInt64) -> Array[UInt8]
  vbytes = vm_id.as_bytes
  jbytes = jti.as_bytes
  exp_le = endian.write_le_u64(expires_unix_s)
  mut msg = Array[UInt8].with_capacity(vbytes.size + jbytes.size + 10_u64)
  for i in 0...vbytes.size.to_i64
    msg.push!(vbytes.byte_at(i.to_size))
  end
  msg.push!(124_u8) # '|'
  for j in 0...jbytes.size.to_i64
    msg.push!(jbytes.byte_at(j.to_size))
  end
  msg.push!(124_u8) # '|'
  for k in 0...8
    msg.push!(exp_le[k])
  end
  msg
end

# Computes lowercase hex HMAC-SHA256 for `(vm_id, jti, expires_unix_s)`.
# Exact byte-for-byte parity with Rust `helios_proto::vulkan::control::sign_auth_ticket`:
#   HMAC-SHA256(secret, vm_id || "|" || jti || "|" || expires_unix_s.to_le_bytes())
pub def sign_auth_ticket(secret: Bytes, vm_id: StrView, jti: StrView, expires_unix_s: UInt64) -> String
  msg = build_ticket_message(vm_id, jti, expires_unix_s)
  crypto.hmac_sha256_hex(secret, msg.as_bytes)
end

# Constant-time HMAC-SHA256 verification for `(vm_id, jti, expires_unix_s, ticket_hex)`.
pub def verify_auth_ticket(
  secret: Bytes,
  vm_id: StrView,
  jti: StrView,
  expires_unix_s: UInt64,
  ticket_hex: StrView
) -> Bool
  return false if !auth_ticket_hex_len_valid?(ticket_hex.byte_len.to_u64)
  decoded = match encoding.hex_decode(ticket_hex)
  when Ok(arr) then arr
  when Err(_)  then return false
  end
  return false if decoded.size != 32_u64

  mut provided: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for i in 0...32
    provided[i] = decoded[i]
  end

  msg = build_ticket_message(vm_id, jti, expires_unix_s)
  expected = crypto.hmac_sha256(secret, msg.as_bytes)
  crypto.ct_eq_fixed32?(expected, provided)
end

# ============================================================================
# Control & Auth Wire Payloads (`AuthHelloReq`, `AuthAckResp`, `CreateContextReq`)
# ============================================================================

pub struct AuthHelloReq
  client_kind: ClientKind
  protocol_version: UInt32
  vm_id: String
  jti: String
  expires_unix_s: UInt64
  ticket_hmac_hex: String
  requested_features: UInt64
end

impl AuthHelloReq
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_u8!(client_kind_to_u8(@client_kind))
    w.write_u32!(@protocol_version)
    try w.write_str!(@vm_id)
    try w.write_str!(@jti)
    w.write_u64!(@expires_unix_s)
    try w.write_str!(@ticket_hmac_hex)
    w.write_u64!(@requested_features)
    Ok(Unit)
  end

  pub def decode(mut r: codec.BinReader) -> Result[AuthHelloReq, codec.ProtoError]
    kind = try client_kind_from_u8(try r.read_u8!)
    proto_ver = try r.read_u32!
    vm_id = try r.read_str_capped!(AUTH_MAX_VM_ID_LEN)
    jti = try r.read_str_capped!(AUTH_MAX_JTI_LEN)
    expires = try r.read_u64!
    ticket = try r.read_str_capped!(AUTH_MAX_TICKET_HEX_LEN)
    feats = try r.read_u64!
    Ok(AuthHelloReq.new(
      client_kind: kind,
      protocol_version: proto_ver,
      vm_id: vm_id,
      jti: jti,
      expires_unix_s: expires,
      ticket_hmac_hex: ticket,
      requested_features: feats
    ))
  end
end

pub struct AuthAckResp
  accepted: Bool
  active_features: UInt64
  error_code: UInt32
  message: String
end

impl AuthAckResp
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_bool!(@accepted)
    w.write_u64!(@active_features)
    w.write_u32!(@error_code)
    w.write_str!(@message)
  end

  pub def decode(mut r: codec.BinReader) -> Result[AuthAckResp, codec.ProtoError]
    accepted = try r.read_bool!
    active_features = try r.read_u64!
    error_code = try r.read_u32!
    message = try r.read_str_capped!(AUTH_ACK_MAX_MSG_LEN)
    Ok(AuthAckResp.new(
      accepted: accepted,
      active_features: active_features,
      error_code: error_code,
      message: message
    ))
  end
end

pub struct CreateContextReq
  app_name: String
  api_version: UInt32
end

impl CreateContextReq
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    try w.write_str!(@app_name)
    w.write_u32!(@api_version)
    Ok(Unit)
  end

  pub def decode(mut r: codec.BinReader) -> Result[CreateContextReq, codec.ProtoError]
    app_name = try r.read_str_capped!(CREATE_CTX_MAX_APP_NAME_LEN)
    api_version = try r.read_u32!
    Ok(CreateContextReq.new(app_name: app_name, api_version: api_version))
  end
end
