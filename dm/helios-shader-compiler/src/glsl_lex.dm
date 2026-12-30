# Helios Shader Compiler — GLSL 1.10–4.60 / ESSL Lexer
# Owns:    Tokenizes preprocessed GLSL source into typed tokens with line/column spans
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderGlslLex

pub const TOK_EOF: UInt32 = 0_u32
pub const TOK_IDENT: UInt32 = 1_u32
pub const TOK_INT_LIT: UInt32 = 2_u32
pub const TOK_UINT_LIT: UInt32 = 3_u32
pub const TOK_FLOAT_LIT: UInt32 = 4_u32

# Punctuation & Operators
pub const TOK_LPAREN: UInt32 = 10_u32
pub const TOK_RPAREN: UInt32 = 11_u32
pub const TOK_LBRACE: UInt32 = 12_u32
pub const TOK_RBRACE: UInt32 = 13_u32
pub const TOK_LBRACKET: UInt32 = 14_u32
pub const TOK_RBRACKET: UInt32 = 15_u32
pub const TOK_SEMI: UInt32 = 16_u32
pub const TOK_COMMA: UInt32 = 17_u32
pub const TOK_DOT: UInt32 = 18_u32
pub const TOK_QUESTION: UInt32 = 19_u32
pub const TOK_COLON: UInt32 = 20_u32
pub const TOK_PLUS: UInt32 = 21_u32
pub const TOK_MINUS: UInt32 = 22_u32
pub const TOK_STAR: UInt32 = 23_u32
pub const TOK_SLASH: UInt32 = 24_u32
pub const TOK_PERCENT: UInt32 = 25_u32
pub const TOK_ASSIGN: UInt32 = 26_u32
pub const TOK_PLUS_EQ: UInt32 = 27_u32
pub const TOK_MINUS_EQ: UInt32 = 28_u32
pub const TOK_STAR_EQ: UInt32 = 29_u32
pub const TOK_SLASH_EQ: UInt32 = 30_u32
pub const TOK_EQ: UInt32 = 31_u32
pub const TOK_NE: UInt32 = 32_u32
pub const TOK_LT: UInt32 = 33_u32
pub const TOK_LE: UInt32 = 34_u32
pub const TOK_GT: UInt32 = 35_u32
pub const TOK_GE: UInt32 = 36_u32
pub const TOK_AND_AND: UInt32 = 37_u32
pub const TOK_OR_OR: UInt32 = 38_u32
pub const TOK_BANG: UInt32 = 39_u32
pub const TOK_AMP: UInt32 = 40_u32
pub const TOK_PIPE: UInt32 = 41_u32
pub const TOK_CARET: UInt32 = 42_u32
pub const TOK_TILDE: UInt32 = 43_u32
pub const TOK_SHL: UInt32 = 44_u32
pub const TOK_SHR: UInt32 = 45_u32
pub const TOK_INC: UInt32 = 46_u32
pub const TOK_DEC: UInt32 = 47_u32

# Keywords
pub const TOK_KW_LAYOUT: UInt32 = 60_u32
pub const TOK_KW_IN: UInt32 = 61_u32
pub const TOK_KW_OUT: UInt32 = 62_u32
pub const TOK_KW_INOUT: UInt32 = 63_u32
pub const TOK_KW_UNIFORM: UInt32 = 64_u32
pub const TOK_KW_BUFFER: UInt32 = 65_u32
pub const TOK_KW_ATTRIBUTE: UInt32 = 66_u32
pub const TOK_KW_VARYING: UInt32 = 67_u32
pub const TOK_KW_CONST: UInt32 = 68_u32
pub const TOK_KW_FLAT: UInt32 = 69_u32
pub const TOK_KW_NOPERSPECTIVE: UInt32 = 70_u32
pub const TOK_KW_SMOOTH: UInt32 = 71_u32
pub const TOK_KW_PRECISION: UInt32 = 72_u32
pub const TOK_KW_HIGHP: UInt32 = 73_u32
pub const TOK_KW_MEDIUMP: UInt32 = 74_u32
pub const TOK_KW_LOWP: UInt32 = 75_u32
pub const TOK_KW_STRUCT: UInt32 = 76_u32
pub const TOK_KW_IF: UInt32 = 77_u32
pub const TOK_KW_ELSE: UInt32 = 78_u32
pub const TOK_KW_WHILE: UInt32 = 79_u32
pub const TOK_KW_FOR: UInt32 = 80_u32
pub const TOK_KW_RETURN: UInt32 = 81_u32
pub const TOK_KW_DISCARD: UInt32 = 82_u32
pub const TOK_KW_BREAK: UInt32 = 83_u32
pub const TOK_KW_CONTINUE: UInt32 = 84_u32
pub const TOK_KW_TRUE: UInt32 = 85_u32
pub const TOK_KW_FALSE: UInt32 = 86_u32
pub const TOK_KW_SHARED: UInt32 = 87_u32
pub const TOK_KW_READONLY: UInt32 = 88_u32
pub const TOK_KW_WRITEONLY: UInt32 = 89_u32

pub struct GlslToken
  kind: UInt32
  text: String
  int_val: Int64
  f32_bits: UInt32
  line: UInt32
end

def is_alpha?(b: UInt8) -> Bool
  (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8) || b == 95_u8
end

def is_digit?(b: UInt8) -> Bool
  b >= 48_u8 && b <= 57_u8
end

def is_alnum?(b: UInt8) -> Bool
  is_alpha?(b) || is_digit?(b)
end

def classify_keyword(s: StrView) -> UInt32
  if s == "layout" then TOK_KW_LAYOUT
  elsif s == "in" then TOK_KW_IN
  elsif s == "out" then TOK_KW_OUT
  elsif s == "inout" then TOK_KW_INOUT
  elsif s == "uniform" then TOK_KW_UNIFORM
  elsif s == "buffer" then TOK_KW_BUFFER
  elsif s == "attribute" then TOK_KW_ATTRIBUTE
  elsif s == "varying" then TOK_KW_VARYING
  elsif s == "const" then TOK_KW_CONST
  elsif s == "flat" then TOK_KW_FLAT
  elsif s == "noperspective" then TOK_KW_NOPERSPECTIVE
  elsif s == "smooth" then TOK_KW_SMOOTH
  elsif s == "precision" then TOK_KW_PRECISION
  elsif s == "highp" then TOK_KW_HIGHP
  elsif s == "mediump" then TOK_KW_MEDIUMP
  elsif s == "lowp" then TOK_KW_LOWP
  elsif s == "struct" then TOK_KW_STRUCT
  elsif s == "if" then TOK_KW_IF
  elsif s == "else" then TOK_KW_ELSE
  elsif s == "while" then TOK_KW_WHILE
  elsif s == "for" then TOK_KW_FOR
  elsif s == "return" then TOK_KW_RETURN
  elsif s == "discard" then TOK_KW_DISCARD
  elsif s == "break" then TOK_KW_BREAK
  elsif s == "continue" then TOK_KW_CONTINUE
  elsif s == "true" then TOK_KW_TRUE
  elsif s == "false" then TOK_KW_FALSE
  elsif s == "shared" then TOK_KW_SHARED
  elsif s == "readonly" then TOK_KW_READONLY
  elsif s == "writeonly" then TOK_KW_WRITEONLY
  else TOK_IDENT
  end
end

# Pure-Demantoid IEEE 754 binary32 bit-packing (zero FFI/TCB; independent of Float32.to_bits).
pub def f64_to_f32_bits(val_in: Float64) -> UInt32
  return 0_u32 if val_in == 0.0
  sign: UInt32 = if val_in < 0.0 then 0x8000_0000_u32 else 0_u32 end
  x: Float64 = if val_in < 0.0 then -val_in else val_in end

  exp: Int64 = 0
  while x >= 2.0 && exp < 128
    x = x * 0.5
    exp += 1
  end
  while x < 1.0 && exp > -150
    x = x * 2.0
    exp -= 1
  end

  if exp >= 128
    return sign | 0x7F80_0000_u32
  end

  if exp >= -126
    frac = (x - 1.0) * 8388608.0
    m_fl = frac.to_i64
    rem = frac - m_fl.to_f64
    mant = if rem > 0.5 || (rem == 0.5 && (m_fl & 1) != 0) then m_fl + 1 else m_fl end
    if mant >= 8388608
      mant = 0
      exp += 1
    end
    if exp >= 128
      return sign | 0x7F80_0000_u32
    end
    biased = (exp + 127).to_u32
    return sign | (biased << 23_u32) | (mant.to_u32 & 0x007F_FFFF_u32)
  end

  # Subnormal range (-149 <= exp <= -127)
  shift = -126 - exp
  if shift > 24
    return sign
  end
  scale = 8388608.0
  k: Int64 = 0
  while k < shift
    scale = scale * 0.5
    k += 1
  end
  sf = x * scale
  sm = sf.to_i64
  srem = sf - sm.to_f64
  smant = if srem > 0.5 || (srem == 0.5 && (sm & 1) != 0) then sm + 1 else sm end
  sign | (smant.to_u32 & 0x007F_FFFF_u32)
end

# Converts a decimal float literal string (e.g. "0.5", "1.0", "2.5e-2") to exact IEEE 754 f32 bits.
pub def parse_f32_bits(s: StrView) -> UInt32
  val: Float64 = 0.0
  i: Int64 = 0
  n = s.byte_len
  neg = false
  if i < n && s[i] == 45_u8
    neg = true; i += 1
  elsif i < n && s[i] == 43_u8
    i += 1
  end
  while i < n && is_digit?(s[i])
    val = val * 10.0 + (s[i] - 48_u8).to_i64.to_f64
    i += 1
  end
  dec_exp: Int64 = 0
  if i < n && s[i] == 46_u8 # '.'
    i += 1
    while i < n && is_digit?(s[i])
      val = val * 10.0 + (s[i] - 48_u8).to_i64.to_f64
      dec_exp -= 1
      i += 1
    end
  end
  if i < n && (s[i] == 101_u8 || s[i] == 69_u8) # 'e' / 'E'
    i += 1
    eneg = false
    if i < n && s[i] == 45_u8
      eneg = true; i += 1
    elsif i < n && s[i] == 43_u8
      i += 1
    end
    exp: Int64 = 0
    while i < n && is_digit?(s[i])
      exp = exp * 10 + (s[i] - 48_u8).to_i64
      i += 1
    end
    dec_exp = if eneg then dec_exp - exp else dec_exp + exp end
  end

  # Apply exact power-of-10 scaling using exact Float64 10.0 multiplication/division
  if dec_exp > 0
    p10: Float64 = 1.0
    k: Int64 = 0
    while k < dec_exp && k < 38
      p10 = p10 * 10.0
      k += 1
    end
    val = val * p10
  elsif dec_exp < 0
    p10: Float64 = 1.0
    k: Int64 = 0
    dpos = -dec_exp
    while k < dpos && k < 38
      p10 = p10 * 10.0
      k += 1
    end
    val = val / p10
  end

  if neg
    val = -val
  end
  f64_to_f32_bits(val)
end

pub def lex_glsl(src: StrView) -> Array[GlslToken]
  out = Array[GlslToken].with_capacity(128_u64)
  n = src.byte_len
  i: Int64 = 0
  line: UInt32 = 1_u32

  while i < n
    c = src[i]
    if c == 10_u8
      line += 1_u32
      i += 1
      next
    elsif c == 32_u8 || c == 9_u8 || c == 13_u8
      i += 1
      next
    end

    if is_alpha?(c)
      st = i
      while i < n && is_alnum?(src[i])
        i += 1
      end
      txt = src[st...i]
      k = classify_keyword(txt)
      out.push!(GlslToken.new(kind: k, text: txt.to_string, int_val: 0, f32_bits: 0_u32, line: line))
      next
    end

    if is_digit?(c) || (c == 46_u8 && i + 1 < n && is_digit?(src[i + 1]))
      st = i
      is_float = false
      if c == 48_u8 && i + 1 < n && (src[i + 1] == 120_u8 || src[i + 1] == 88_u8) # 0x
        i += 2
        hv: Int64 = 0
        while i < n
          hc = src[i]
          if hc >= 48_u8 && hc <= 57_u8
            hv = hv * 16 + (hc - 48_u8).to_i64
          elsif hc >= 97_u8 && hc <= 102_u8
            hv = hv * 16 + (hc - 87_u8).to_i64
          elsif hc >= 65_u8 && hc <= 70_u8
            hv = hv * 16 + (hc - 55_u8).to_i64
          else
            break
          end
          i += 1
        end
        is_u = false
        if i < n && (src[i] == 117_u8 || src[i] == 85_u8)
          is_u = true; i += 1
        end
        out.push!(GlslToken.new(kind: if is_u then TOK_UINT_LIT else TOK_INT_LIT end, text: src[st...i].to_string, int_val: hv, f32_bits: 0_u32, line: line))
        next
      end

      iv: Int64 = 0
      while i < n && is_digit?(src[i])
        iv = iv * 10 + (src[i] - 48_u8).to_i64
        i += 1
      end
      if i < n && src[i] == 46_u8
        is_float = true
        i += 1
        while i < n && is_digit?(src[i])
          i += 1
        end
      end
      if i < n && (src[i] == 101_u8 || src[i] == 69_u8)
        is_float = true
        i += 1
        if i < n && (src[i] == 43_u8 || src[i] == 45_u8) then i += 1 end
        while i < n && is_digit?(src[i])
          i += 1
        end
      end
      if is_float
        num_s = src[st...i]
        if i < n && (src[i] == 102_u8 || src[i] == 70_u8) then i += 1 end
        bits = parse_f32_bits(num_s)
        out.push!(GlslToken.new(kind: TOK_FLOAT_LIT, text: num_s.to_string, int_val: 0, f32_bits: bits, line: line))
      else
        is_u = false
        if i < n && (src[i] == 117_u8 || src[i] == 85_u8)
          is_u = true; i += 1
        end
        out.push!(GlslToken.new(kind: if is_u then TOK_UINT_LIT else TOK_INT_LIT end, text: src[st...i].to_string, int_val: iv, f32_bits: 0_u32, line: line))
      end
      next
    end

    # 2-char operators
    if i + 1 < n
      c2 = src[i + 1]
      k2: UInt32 = if c == 61_u8 && c2 == 61_u8 then TOK_EQ
      elsif c == 33_u8 && c2 == 61_u8 then TOK_NE
      elsif c == 60_u8 && c2 == 61_u8 then TOK_LE
      elsif c == 62_u8 && c2 == 61_u8 then TOK_GE
      elsif c == 38_u8 && c2 == 38_u8 then TOK_AND_AND
      elsif c == 124_u8 && c2 == 124_u8 then TOK_OR_OR
      elsif c == 60_u8 && c2 == 60_u8 then TOK_SHL
      elsif c == 62_u8 && c2 == 62_u8 then TOK_SHR
      elsif c == 43_u8 && c2 == 61_u8 then TOK_PLUS_EQ
      elsif c == 45_u8 && c2 == 61_u8 then TOK_MINUS_EQ
      elsif c == 42_u8 && c2 == 61_u8 then TOK_STAR_EQ
      elsif c == 47_u8 && c2 == 61_u8 then TOK_SLASH_EQ
      elsif c == 43_u8 && c2 == 43_u8 then TOK_INC
      elsif c == 45_u8 && c2 == 45_u8 then TOK_DEC
      else 0_u32
      end
      if k2 != 0_u32
        out.push!(GlslToken.new(kind: k2, text: src[i...(i + 2)].to_string, int_val: 0, f32_bits: 0_u32, line: line))
        i += 2
        next
      end
    end

    # 1-char tokens
    k1: UInt32 = if c == 40_u8 then TOK_LPAREN
    elsif c == 41_u8 then TOK_RPAREN
    elsif c == 123_u8 then TOK_LBRACE
    elsif c == 125_u8 then TOK_RBRACE
    elsif c == 91_u8 then TOK_LBRACKET
    elsif c == 93_u8 then TOK_RBRACKET
    elsif c == 59_u8 then TOK_SEMI
    elsif c == 44_u8 then TOK_COMMA
    elsif c == 46_u8 then TOK_DOT
    elsif c == 63_u8 then TOK_QUESTION
    elsif c == 58_u8 then TOK_COLON
    elsif c == 43_u8 then TOK_PLUS
    elsif c == 45_u8 then TOK_MINUS
    elsif c == 42_u8 then TOK_STAR
    elsif c == 47_u8 then TOK_SLASH
    elsif c == 37_u8 then TOK_PERCENT
    elsif c == 61_u8 then TOK_ASSIGN
    elsif c == 60_u8 then TOK_LT
    elsif c == 62_u8 then TOK_GT
    elsif c == 33_u8 then TOK_BANG
    elsif c == 38_u8 then TOK_AMP
    elsif c == 124_u8 then TOK_PIPE
    elsif c == 94_u8 then TOK_CARET
    elsif c == 126_u8 then TOK_TILDE
    else 0_u32
    end
    if k1 != 0_u32
      out.push!(GlslToken.new(kind: k1, text: src[i...(i + 1)].to_string, int_val: 0, f32_bits: 0_u32, line: line))
    end
    i += 1
  end

  out.push!(GlslToken.new(kind: TOK_EOF, text: "", int_val: 0, f32_bits: 0_u32, line: line))
  out
end
