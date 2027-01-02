# Helios Shader Compiler — GLSL 1.10–4.60 & ESSL 1.00–3.20 Preprocessor
# Owns:    Comment stripping, #version + profile parsing, #define object/function macros, #undef,
#          #if/#ifdef/#ifndef/#elif/#else/#endif constant evaluator + defined(), #extension, #line
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderGlslPreproc

pub const PROFILE_CORE: UInt32 = 0_u32
pub const PROFILE_COMPAT: UInt32 = 1_u32
pub const PROFILE_ES: UInt32 = 2_u32

pub struct GlslMacro
  name: String
  params: Array[String]
  is_func: Bool
  body: String
end

pub struct PreprocResult
  version: UInt32
  profile: UInt32
  source: String
  extensions: Array[String]
end

pub enum PreprocError =
  | UnterminatedConditional
  | UnexpectedElseOrEndif
  | InvalidVersionDirective

def is_ident_start?(b: UInt8) -> Bool
  (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8) || b == 95_u8
end

def is_ident_cont?(b: UInt8) -> Bool
  is_ident_start?(b) || (b >= 48_u8 && b <= 57_u8)
end

def is_space?(b: UInt8) -> Bool
  b == 32_u8 || b == 9_u8 || b == 13_u8
end

def strip_comments(src: StrView) -> String
  n = src.byte_len
  out = String.with_capacity(n)
  i: Int64 = 0
  while i < n
    if i + 1 < n && src[i] == 47_u8 && src[i + 1] == 47_u8 # //
      i += 2
      while i < n && src[i] != 10_u8
        i += 1
      end
    elsif i + 1 < n && src[i] == 47_u8 && src[i + 1] == 42_u8 # /*
      i += 2
      while i + 1 < n && !(src[i] == 42_u8 && src[i + 1] == 47_u8)
        if src[i] == 10_u8
          out.push_byte!(10_u8)
        end
        i += 1
      end
      if i + 1 < n
        i += 2
      end
    else
      out.push_byte!(src[i])
      i += 1
    end
  end
  out
end

def parse_u32_str(s: StrView) -> UInt32
  val: UInt32 = 0_u32
  i: Int64 = 0
  while i < s.byte_len
    c = s[i]
    if c >= 48_u8 && c <= 57_u8
      val = val * 10_u32 + (c - 48_u8).to_u32
    else
      break
    end
    i += 1
  end
  val
end

def parse_i64_token(s: StrView, start: Int64) -> (Int64, Int64)
  i = start
  n = s.byte_len
  neg = false
  if i < n && s[i] == 45_u8
    neg = true; i += 1
  end
  val: Int64 = 0
  while i < n && s[i] >= 48_u8 && s[i] <= 57_u8
    val = val * 10 + (s[i] - 48_u8).to_i64
    i += 1
  end
  (if neg then -val else val end, i)
end

def trim_ws(s: StrView) -> StrView
  a: Int64 = 0
  b = s.byte_len
  while a < b && is_space?(s[a])
    a += 1
  end
  while b > a && is_space?(s[b - 1])
    b -= 1
  end
  s[a...b]
end

def find_macro(macros: Array[GlslMacro], name: StrView) -> Option[Int64]
  i: Int64 = 0
  while i < macros.size
    return Some(i) if macros[i].name == name
    i += 1
  end
  None
end

def expand_macros_line(line: StrView, macros: Array[GlslMacro], depth: Int64 = 0) -> String
  return line.to_string if depth >= 8 || macros.empty?
  n = line.byte_len
  out = String.with_capacity(n)
  i: Int64 = 0
  while i < n
    if is_ident_start?(line[i])
      start = i
      while i < n && is_ident_cont?(line[i])
        i += 1
      end
      ident = line[start...i]
      match find_macro(macros, ident)
        when Some(mi)
          m = macros[mi]
          if !m.is_func
            exp = expand_macros_line(m.body, macros, depth + 1)
            out.push_str!(exp)
          else
            # Function-like macro invocation: name(arg0, arg1, ...)
            j = i
            while j < n && is_space?(line[j])
              j += 1
            end
            if j < n && line[j] == 40_u8 # '('
              j += 1
              args = Array[String].new
              cur = String.new
              paren: Int64 = 0
              while j < n
                ch = line[j]
                if ch == 40_u8
                  paren += 1; cur.push_byte!(ch)
                elsif ch == 41_u8
                  if paren == 0
                    args.push!(trim_ws(cur).to_string)
                    j += 1
                    break
                  end
                  paren -= 1; cur.push_byte!(ch)
                elsif ch == 44_u8 && paren == 0
                  args.push!(trim_ws(cur).to_string)
                  cur = String.new
                else
                  cur.push_byte!(ch)
                end
                j += 1
              end
              i = j
              # Substitute params into m.body
              body = m.body
              sub = String.with_capacity(body.byte_len)
              bi: Int64 = 0
              while bi < body.byte_len
                if is_ident_start?(body[bi])
                  bs = bi
                  while bi < body.byte_len && is_ident_cont?(body[bi])
                    bi += 1
                  end
                  tok = body[bs...bi]
                  replaced = false
                  pi: Int64 = 0
                  while pi < m.params.size && pi < args.size
                    if m.params[pi] == tok
                      sub.push_str!(args[pi])
                      replaced = true
                      break
                    end
                    pi += 1
                  end
                  if !replaced
                    sub.push_str!(tok)
                  end
                else
                  sub.push_byte!(body[bi])
                  bi += 1
                end
              end
              out.push_str!(expand_macros_line(sub, macros, depth + 1))
            else
              out.push_str!(ident)
            end
          end
        when None
          out.push_str!(ident)
      end
    else
      out.push_byte!(line[i])
      i += 1
    end
  end
  out
end

# Constant expression evaluator for `#if` / `#elif` supporting `defined(X)`, `&&`, `||`, `!`, comparisons, `+`, `-`, `*`, `/`.
def eval_pp_expr(raw_expr: StrView, macros: Array[GlslMacro]) -> Int64
  # First resolve `defined(NAME)` and `defined NAME` to 1/0
  s = String.with_capacity(raw_expr.byte_len)
  i: Int64 = 0
  n = raw_expr.byte_len
  while i < n
    if is_ident_start?(raw_expr[i])
      st = i
      while i < n && is_ident_cont?(raw_expr[i])
        i += 1
      end
      id = raw_expr[st...i]
      if id == "defined"
        while i < n && is_space?(raw_expr[i])
          i += 1
        end
        has_p = false
        if i < n && raw_expr[i] == 40_u8
          has_p = true; i += 1
          while i < n && is_space?(raw_expr[i])
            i += 1
          end
        end
        ns = i
        while i < n && is_ident_cont?(raw_expr[i])
          i += 1
        end
        mname = raw_expr[ns...i]
        if has_p
          while i < n && raw_expr[i] != 41_u8
            i += 1
          end
          if i < n then i += 1 end
        end
        if find_macro(macros, mname).some?
          s.push_byte!(49_u8)
        else
          s.push_byte!(48_u8)
        end
      else
        s.push_str!(id)
      end
    else
      s.push_byte!(raw_expr[i])
      i += 1
    end
  end
  exp = expand_macros_line(s, macros, 0)
  (val, _) = eval_or(exp, 0, 0)
  val
end

def skip_ws_idx(s: StrView, idx: Int64) -> Int64
  i = idx
  while i < s.byte_len && is_space?(s[i])
    i += 1
  end
  i
end

def eval_or(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  return (0, idx) if depth > 64
  (lhs, i) = eval_and(s, idx, depth + 1)
  cur = lhs
  pos = skip_ws_idx(s, i)
  while pos + 1 < s.byte_len && s[pos] == 124_u8 && s[pos + 1] == 124_u8 # ||
    (rhs, np) = eval_and(s, pos + 2, depth + 1)
    cur = if cur != 0 || rhs != 0 then 1 else 0 end
    pos = skip_ws_idx(s, np)
  end
  (cur, pos)
end

def eval_and(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  (lhs, i) = eval_cmp(s, idx, depth + 1)
  cur = lhs
  pos = skip_ws_idx(s, i)
  while pos + 1 < s.byte_len && s[pos] == 38_u8 && s[pos + 1] == 38_u8 # &&
    (rhs, np) = eval_cmp(s, pos + 2, depth + 1)
    cur = if cur != 0 && rhs != 0 then 1 else 0 end
    pos = skip_ws_idx(s, np)
  end
  (cur, pos)
end

def eval_cmp(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  (lhs, i) = eval_add(s, idx, depth + 1)
  pos = skip_ws_idx(s, i)
  if pos + 1 < s.byte_len
    c0 = s[pos]; c1 = s[pos + 1]
    if c0 == 61_u8 && c1 == 61_u8 # ==
      (rhs, np) = eval_add(s, pos + 2, depth + 1)
      return (if lhs == rhs then 1 else 0 end, np)
    elsif c0 == 33_u8 && c1 == 61_u8 # !=
      (rhs, np) = eval_add(s, pos + 2, depth + 1)
      return (if lhs != rhs then 1 else 0 end, np)
    elsif c0 == 60_u8 && c1 == 61_u8 # <=
      (rhs, np) = eval_add(s, pos + 2, depth + 1)
      return (if lhs <= rhs then 1 else 0 end, np)
    elsif c0 == 62_u8 && c1 == 61_u8 # >=
      (rhs, np) = eval_add(s, pos + 2, depth + 1)
      return (if lhs >= rhs then 1 else 0 end, np)
    end
  end
  if pos < s.byte_len && s[pos] == 60_u8 # <
    (rhs, np) = eval_add(s, pos + 1, depth + 1)
    return (if lhs < rhs then 1 else 0 end, np)
  elsif pos < s.byte_len && s[pos] == 62_u8 # >
    (rhs, np) = eval_add(s, pos + 1, depth + 1)
    return (if lhs > rhs then 1 else 0 end, np)
  end
  (lhs, pos)
end

def eval_add(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  (lhs, i) = eval_mul(s, idx, depth + 1)
  cur = lhs
  pos = skip_ws_idx(s, i)
  while pos < s.byte_len && (s[pos] == 43_u8 || s[pos] == 45_u8)
    op = s[pos]
    (rhs, np) = eval_mul(s, pos + 1, depth + 1)
    cur = if op == 43_u8 then cur + rhs else cur - rhs end
    pos = skip_ws_idx(s, np)
  end
  (cur, pos)
end

def eval_mul(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  (lhs, i) = eval_unary(s, idx, depth + 1)
  cur = lhs
  pos = skip_ws_idx(s, i)
  while pos < s.byte_len && (s[pos] == 42_u8 || s[pos] == 47_u8 || s[pos] == 37_u8)
    op = s[pos]
    (rhs, np) = eval_unary(s, pos + 1, depth + 1)
    if op == 42_u8
      cur = cur * rhs
    elsif op == 47_u8 && rhs != 0
      cur = cur / rhs
    elsif op == 37_u8 && rhs != 0
      cur = cur % rhs
    end
    pos = skip_ws_idx(s, np)
  end
  (cur, pos)
end

def eval_unary(s: StrView, idx: Int64, depth: Int64) -> (Int64, Int64)
  pos = skip_ws_idx(s, idx)
  return (0, pos) if pos >= s.byte_len || depth > 64
  if s[pos] == 33_u8 # !
    (v, np) = eval_unary(s, pos + 1, depth + 1)
    return (if v == 0 then 1 else 0 end, np)
  elsif s[pos] == 45_u8 # unary -
    (v, np) = eval_unary(s, pos + 1, depth + 1)
    return (-v, np)
  elsif s[pos] == 43_u8 # unary +
    return eval_unary(s, pos + 1, depth + 1)
  elsif s[pos] == 40_u8 # (
    (v, np) = eval_or(s, pos + 1, depth + 1)
    np2 = skip_ws_idx(s, np)
    if np2 < s.byte_len && s[np2] == 41_u8 then np2 += 1 end
    return (v, np2)
  elsif s[pos] >= 48_u8 && s[pos] <= 57_u8
    return parse_i64_token(s, pos)
  elsif is_ident_start?(s[pos])
    # Undefined identifier evaluates to 0 per C/GLSL preprocessor spec
    p = pos
    while p < s.byte_len && is_ident_cont?(s[p])
      p += 1
    end
    return (0, p)
  end
  (0, pos + 1)
end

pub def preprocess_glsl(raw_src: StrView) -> Result[PreprocResult, PreprocError]
  clean = strip_comments(raw_src)
  version: UInt32 = 110_u32
  profile: UInt32 = PROFILE_COMPAT
  macros = Array[GlslMacro].new
  extensions = Array[String].new
  out = String.with_capacity(clean.byte_len)

  # Conditional stack: 0=inactive_parent, 1=active, 2=skip_waiting_else, 3=done_branch
  cond_stack = Array[UInt32].new
  else_seen = Array[Bool].new

  n = clean.byte_len
  pos: Int64 = 0
  while pos < n
    line_start = pos
    while pos < n && clean[pos] != 10_u8
      pos += 1
    end
    line = clean[line_start...pos]
    if pos < n && clean[pos] == 10_u8
      pos += 1
    end

    trimmed = trim_ws(line)
    active = cond_stack.empty? || cond_stack[cond_stack.size - 1] == 1_u32

    if trimmed.byte_len > 0 && trimmed[0] == 35_u8 # '#'
      rest = trim_ws(trimmed[1...trimmed.byte_len])
      # Extract directive word
      di: Int64 = 0
      while di < rest.byte_len && is_ident_cont?(rest[di])
        di += 1
      end
      dir = rest[0...di]
      arg = trim_ws(rest[di...rest.byte_len])

      if dir == "ifdef" || dir == "ifndef" || dir == "if"
        if !active
          cond_stack.push!(0_u32)
        else
          cond_ok = if dir == "ifdef"
            find_macro(macros, arg).some?
          elsif dir == "ifndef"
            find_macro(macros, arg).none?
          else
            eval_pp_expr(arg, macros) != 0
          end
          cond_stack.push!(if cond_ok then 1_u32 else 2_u32 end)
        end
        else_seen.push!(false)
      elsif dir == "elif"
        return Err(PreprocError::UnexpectedElseOrEndif) if cond_stack.empty? || else_seen[else_seen.size - 1]
        top = cond_stack[cond_stack.size - 1]
        if top == 1_u32
          cond_stack[cond_stack.size - 1] = 3_u32
        elsif top == 2_u32
          cond_stack[cond_stack.size - 1] = if eval_pp_expr(arg, macros) != 0 then 1_u32 else 2_u32 end
        end
      elsif dir == "else"
        return Err(PreprocError::UnexpectedElseOrEndif) if cond_stack.empty? || else_seen[else_seen.size - 1]
        else_seen[else_seen.size - 1] = true
        top = cond_stack[cond_stack.size - 1]
        if top == 1_u32
          cond_stack[cond_stack.size - 1] = 3_u32
        elsif top == 2_u32
          cond_stack[cond_stack.size - 1] = 1_u32
        end
      elsif dir == "endif"
        return Err(PreprocError::UnexpectedElseOrEndif) if cond_stack.empty?
        _ = cond_stack.pop!
        _ = else_seen.pop!
      elsif active
        if dir == "version"
          version = parse_u32_str(arg)
          if version < 100_u32
            return Err(PreprocError::InvalidVersionDirective)
          end
          # Detect profile
          p_idx: Int64 = 0
          while p_idx < arg.byte_len && !is_space?(arg[p_idx])
            p_idx += 1
          end
          prof_s = trim_ws(arg[p_idx...arg.byte_len])
          if prof_s == "es" || version == 100_u32
            profile = PROFILE_ES
          elsif prof_s == "compatibility" || version < 150_u32
            profile = PROFILE_COMPAT
          else
            profile = PROFILE_CORE
          end
        elsif dir == "define"
          ni: Int64 = 0
          while ni < arg.byte_len && is_ident_cont?(arg[ni])
            ni += 1
          end
          mname = arg[0...ni]
          if mname.byte_len > 0
            is_fn = ni < arg.byte_len && arg[ni] == 40_u8
            params = Array[String].new
            bi = ni
            if is_fn
              bi += 1
              while bi < arg.byte_len && arg[bi] != 41_u8
                while bi < arg.byte_len && (is_space?(arg[bi]) || arg[bi] == 44_u8)
                  bi += 1
                end
                ps = bi
                while bi < arg.byte_len && is_ident_cont?(arg[bi])
                  bi += 1
                end
                if bi > ps
                  params.push!(arg[ps...bi].to_string)
                elsif bi < arg.byte_len && arg[bi] != 41_u8
                  # Skip unexpected non-ident char (e.g. `...` or malformed token) to guarantee termination
                  bi += 1
                end
              end
              if bi < arg.byte_len && arg[bi] == 41_u8 then bi += 1 end
            end
            mbody = trim_ws(arg[bi...arg.byte_len]).to_string
            m = GlslMacro.new(name: mname.to_string, params: take params, is_func: is_fn, body: take mbody)
            match find_macro(macros, mname)
              when Some(idx) then macros[idx] = m
              when None      then macros.push!(m)
            end
          end
        elsif dir == "undef"
          match find_macro(macros, arg)
            when Some(idx)
              k = idx
              while k + 1 < macros.size
                macros[k] = macros[k + 1]
                k += 1
              end
              _ = macros.pop!
            when None then ()
          end
        elsif dir == "extension"
          extensions.push!(arg.to_string)
        end
        # #line / #pragma ignored cleanly while preserving line count
      end
      out.push_byte!(10_u8)
    elsif active
      exp = expand_macros_line(line, macros, 0)
      out.push_str!(exp)
      out.push_byte!(10_u8)
    else
      out.push_byte!(10_u8)
    end
  end

  if !cond_stack.empty?
    return Err(PreprocError::UnterminatedConditional)
  end

  Ok(PreprocResult.new(version: version, profile: profile, source: take out, extensions: take extensions))
end
