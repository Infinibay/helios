# Helios Host — Bounded HTTP/1.1 Control-Plane Parser, Constant-Time Auth & Wire Framing
# Owns:    64 KiB bounded TCP HTTP/1.1 reader, request-line/header parser, X-Helios-Secret check, JSON response wire formatting
# Flow:    control_api.serve_http_connection* -> control_http.{read_http_request_bounded!, parse_http_request} -> control_api.handle_http_request!
# Failure: oversized requests return PayloadTooLarge (413); malformed lines return Err(reason) (400); I/O errors close socket cleanly
# Debug:   HELIOS_DEBUG=rpc logs rejected/malformed control requests via helios_proto.debug_trace

module HeliosHostControlHttp

import std.crypto as crypto
import std.data.json as json
import std.net as net
import config as cfg

pub const MAX_HTTP_REQUEST_BYTES: UInt64 = 65536_u64   # 64 KiB strict control-plane cap

# ============================================================================
# Verified HTTP Length, Status & Auth Policy Kernels
# ============================================================================

pub verified total def http_request_len_allowed?(len: UInt64) -> res: Bool
  ensures res == (len > 0_u64 && len <= 65536_u64)

  len > 0_u64 && len <= MAX_HTTP_REQUEST_BYTES
end

pub verified total def control_status_is_success?(status: UInt16) -> res: Bool
  ensures res == (status >= 200_u16 && status < 300_u16)

  status >= 200_u16 && status < 300_u16
end

pub verified total def mutating_http_method_requires_secret?(is_mutating: Bool, secret_configured: Bool) -> res: Bool
  ensures (!is_mutating ==> res == false)
  ensures (!secret_configured ==> res == false)
  ensures (is_mutating && secret_configured ==> res == true)

  is_mutating && secret_configured
end

# ============================================================================
# HTTP Request / Response Value Types
# ============================================================================

pub struct HttpRequest
  method: String
  path: String
  secret_header: Option[String]
  body: String
end

pub struct HttpResponse
  status: UInt16
  reason: String
  body_json: String
end

pub enum HttpReadOutcome =
  | Raw(String)
  | PayloadTooLarge

impl HttpResponse
  pub def json(status: UInt16, reason: StrView, body: StrView) -> HttpResponse
    HttpResponse.new(status: status, reason: reason.to_string, body_json: body.to_string)
  end

  pub def error(status: UInt16, reason: StrView, msg: StrView) -> HttpResponse
    mut jb = json.JsonBuilder.object
    jb.kv_str!("error", msg)
    HttpResponse.new(status: status, reason: reason.to_string, body_json: jb.finish_object!)
  end

  pub def to_http_wire -> String
    body_len = @body_json.size
    "HTTP/1.1 #{@status} #{@reason}\r\nContent-Type: application/json\r\nContent-Length: #{body_len}\r\nConnection: close\r\n\r\n#{@body_json}"
  end
end

# ============================================================================
# ASCII Parsing Helpers & Request / Secret Verification
# ============================================================================

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

def ascii_eq_ignore_case?(a: StrView, b: StrView) -> Bool
  return false if a.size != b.size
  for i in 0...a.size
    return false if ascii_lower_byte(a.byte_at(i)) != ascii_lower_byte(b.byte_at(i))
  end
  true
end

def trim_ascii(s: StrView) -> StrView
  mut lo: Int64 = 0
  mut hi: Int64 = s.size
  while lo < hi && (s.byte_at(lo) == 32_u8 || s.byte_at(lo) == 9_u8 || s.byte_at(lo) == 13_u8 || s.byte_at(lo) == 10_u8)
    lo += 1
  end
  while hi > lo && (s.byte_at(hi - 1) == 32_u8 || s.byte_at(hi - 1) == 9_u8 || s.byte_at(hi - 1) == 13_u8 || s.byte_at(hi - 1) == 10_u8)
    hi -= 1
  end
  s.slice(lo, hi)
end

def find_header_body_split(raw: StrView) -> Int64
  n = raw.size
  mut i: Int64 = 0
  while i + 3 < n
    if raw.byte_at(i) == 13_u8 && raw.byte_at(i + 1) == 10_u8 && raw.byte_at(i + 2) == 13_u8 && raw.byte_at(i + 3) == 10_u8
      return i
    end
    i += 1
  end
  -1
end

def find_byte_from(s: StrView, start: Int64, target: UInt8) -> Int64
  mut p: Int64 = start
  while p < s.size
    return p if s.byte_at(p) == target
    p += 1
  end
  s.size
end

def parse_request_line(req_line: StrView) -> Result[(String, String), String]
  mut sp1: Int64 = -1
  mut sp2: Int64 = -1
  for k in 0...req_line.size
    if req_line.byte_at(k) == 32_u8
      if sp1 < 0
        sp1 = k
      elsif sp2 < 0
        sp2 = k
        break
      end
    end
  end
  return Err("malformed HTTP request line") if sp1 <= 0
  method = req_line.slice(0, sp1).to_string
  raw_path = if sp2 > sp1 then req_line.slice(sp1 + 1, sp2) else req_line.slice(sp1 + 1, req_line.size) end
  q_pos = find_byte_from(raw_path, 0, 63_u8)
  Ok((take method, raw_path.slice(0, q_pos).to_string))
end

def extract_secret_header(head: StrView, first_nl: Int64) -> Option[String]
  mut pos: Int64 = first_nl + 1
  while pos < head.size
    nl = find_byte_from(head, pos, 10_u8)
    line = trim_ascii(head.slice(pos, nl))
    colon = find_byte_from(line, 0, 58_u8)
    if colon > 0 && colon < line.size
      h_name = trim_ascii(line.slice(0, colon))
      h_val = trim_ascii(line.slice(colon + 1, line.size))
      if ascii_eq_ignore_case?(h_name, "x-helios-secret")
        return Some(h_val.to_string)
      end
    end
    pos = nl + 1
  end
  None
end

pub def parse_http_request(raw: StrView) -> Result[HttpRequest, String]
  if !http_request_len_allowed?(raw.size.to_u64)
    return Err("HTTP request size out of bounds (max 64 KiB)")
  end
  split = find_header_body_split(raw)
  head = if split >= 0 then raw.slice(0, split) else raw end
  body = if split >= 0 && split + 4 <= raw.size then raw.slice(split + 4, raw.size).to_string else "" end
  first_nl = find_byte_from(head, 0, 10_u8)
  (method, path_str) = try parse_request_line(trim_ascii(head.slice(0, first_nl)))
  secret_hdr = extract_secret_header(head, first_nl)
  Ok(HttpRequest.new(method: take method, path: take path_str, secret_header: take secret_hdr, body: take body))
end

pub def verify_control_secret?(expected_secret: StrView, provided_header: Option[String]) -> Bool
  return true if expected_secret.empty?
  match provided_header
    when None      then false
    when Some(val) then crypto.ct_eq?(expected_secret.as_bytes, val.as_bytes)
  end
end

# Returns `Some(expected_body_bytes)` when Content-Length fits within 64 KiB, or `None` if oversized/invalid.
def parse_bounded_content_length(head_sv: StrView, hdr_len: UInt64) -> Option[UInt64]
  mut expected_body: UInt64 = 0_u64
  mut p: Int64 = 0
  while p < head_sv.size
    nl = find_byte_from(head_sv, p, 10_u8)
    line = trim_ascii(head_sv.slice(p, nl))
    if line.size > 15 && ascii_eq_ignore_case?(line.slice(0, 15), "content-length:")
      val_sv = trim_ascii(line.slice(15, line.size))
      match cfg.parse_u64_decimal(val_sv)
        when Some(cl)
          return None if cl > MAX_HTTP_REQUEST_BYTES || hdr_len + cl > MAX_HTTP_REQUEST_BYTES
          expected_body = cl
        when None
          return None
      end
    end
    p = nl + 1
  end
  Some(expected_body)
end

def bytes_to_ascii_string(buf: Array[UInt8]) -> String
  mut out = String.with_capacity(buf.size.to_i64)
  for i in 0_u64...buf.size.to_u64
    out.push_byte!(buf[i])
  end
  out
end

pub def read_http_request_bounded!(mut stream: net.TcpStream) -> HttpReadOutcome
  _ = stream.set_timeouts!(5000, 5000)
  mut raw_buf = Array[UInt8].new
  mut chunk = Array[UInt8].new
  max_read_bytes = MAX_HTTP_REQUEST_BYTES + 1_u64
  while raw_buf.size.to_u64 < max_read_bytes
    rem = (max_read_bytes - raw_buf.size.to_u64).to_i64
    want = if rem > 4096 then 4096 else rem end
    n = match stream.read!(mut chunk, want)
      when Ok(k)  then k
      when Err(_) then break
    end
    break if n <= 0
    for i in 0...n
      raw_buf.push!(chunk[i])
    end
    return HttpReadOutcome::PayloadTooLarge if raw_buf.size.to_u64 > MAX_HTTP_REQUEST_BYTES
    cur_str = bytes_to_ascii_string(raw_buf)
    split = find_header_body_split(cur_str)
    if split >= 0
      hdr_len = (split + 4).to_u64
      expected_body = match parse_bounded_content_length(cur_str.slice(0, split), hdr_len)
        when Some(cl) then cl
        when None     then return HttpReadOutcome::PayloadTooLarge
      end
      break if (cur_str.size - (split + 4)).to_u64 >= expected_body
    end
  end
  return HttpReadOutcome::PayloadTooLarge if raw_buf.size.to_u64 > MAX_HTTP_REQUEST_BYTES
  HttpReadOutcome::Raw(bytes_to_ascii_string(raw_buf))
end
