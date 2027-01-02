# Helios Shader Compiler — GLSL 1.10–4.60 / ESSL Arena-Based Parser
# Owns:    Recursive-descent declaration/statement parser + Pratt expression parser
#          Handles layout(...), in/out/uniform/buffer/attribute/varying, interface blocks,
#          functions, if/else/while/for/return/discard/break/continue, swizzles, constructors
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs; flat arena arrays avoid deep recursion leaks)

module HeliosShaderGlslParse

import glsl_lex as lex
import glsl_layout as lay

pub enum GlslParseError =
  | UnexpectedToken(UInt32, UInt32)  # (token_kind, line)
  | ExpectedIdent(UInt32)
  | UnknownType(String, UInt32)
  | TooDeep(UInt32)

# Storage qualifier tags
pub const QUAL_NONE: UInt32 = 0_u32
pub const QUAL_IN: UInt32 = 1_u32
pub const QUAL_OUT: UInt32 = 2_u32
pub const QUAL_UNIFORM: UInt32 = 3_u32
pub const QUAL_BUFFER: UInt32 = 4_u32
pub const QUAL_ATTRIBUTE: UInt32 = 5_u32
pub const QUAL_VARYING: UInt32 = 6_u32
pub const QUAL_CONST: UInt32 = 7_u32
pub const QUAL_SHARED: UInt32 = 8_u32

# Expression node kinds
pub const EXPR_INT: UInt32 = 1_u32
pub const EXPR_UINT: UInt32 = 2_u32
pub const EXPR_FLOAT: UInt32 = 3_u32
pub const EXPR_BOOL: UInt32 = 4_u32
pub const EXPR_IDENT: UInt32 = 5_u32
pub const EXPR_UNARY: UInt32 = 6_u32
pub const EXPR_BINARY: UInt32 = 7_u32
pub const EXPR_ASSIGN: UInt32 = 8_u32
pub const EXPR_CALL: UInt32 = 9_u32
pub const EXPR_MEMBER: UInt32 = 10_u32
pub const EXPR_INDEX: UInt32 = 11_u32
pub const EXPR_TERNARY: UInt32 = 12_u32

# Statement node kinds
pub const STMT_BLOCK: UInt32 = 1_u32
pub const STMT_VAR_DECL: UInt32 = 2_u32
pub const STMT_EXPR: UInt32 = 3_u32
pub const STMT_IF: UInt32 = 4_u32
pub const STMT_WHILE: UInt32 = 5_u32
pub const STMT_FOR: UInt32 = 6_u32
pub const STMT_RETURN: UInt32 = 7_u32
pub const STMT_DISCARD: UInt32 = 8_u32
pub const STMT_BREAK: UInt32 = 9_u32
pub const STMT_CONTINUE: UInt32 = 10_u32

pub struct LayoutInfo
  has_location: Bool
  location: UInt32
  has_set: Bool
  set_idx: UInt32
  has_binding: Bool
  binding: UInt32
  layout_mode: UInt32
  has_local_size: Bool
  local_x: UInt32
  local_y: UInt32
  local_z: UInt32
end

impl LayoutInfo
  pub def empty -> LayoutInfo
    LayoutInfo.new(
      has_location: false, location: 0_u32,
      has_set: false, set_idx: 0_u32,
      has_binding: false, binding: 0_u32,
      layout_mode: lay.LAYOUT_STD140,
      has_local_size: false, local_x: 1_u32, local_y: 1_u32, local_z: 1_u32
    )
  end
end

pub struct BlockField
  name: String
  gty: UInt32
  array_len: UInt32
  is_runtime_array: Bool
end

pub struct GlobalDecl
  qual: UInt32
  is_flat: Bool
  is_nopersp: Bool
  is_readonly: Bool
  is_writeonly: Bool
  layout: LayoutInfo
  gty: UInt32
  name: String
  array_len: UInt32
  init_expr: Int64       # -1 if none
  is_block: Bool
  block_instance: String
  block_fields: Array[BlockField]
end

pub struct ExprNode
  kind: UInt32
  op: UInt32             # token kind for unary/binary/assign
  name: String           # ident / callee / member swizzle
  int_val: Int64
  f32_bits: UInt32
  lhs: Int64
  rhs: Int64
  third: Int64           # ternary else
  args: Array[Int64]     # call args
end

pub struct StmtNode
  kind: UInt32
  gty: UInt32            # VAR_DECL type
  name: String           # VAR_DECL name
  expr_a: Int64          # init / cond / expr / return val
  expr_b: Int64          # for step
  stmt_a: Int64          # then / body / for init
  stmt_b: Int64          # else / for body
  stmts: Array[Int64]    # BLOCK children
end

pub struct FuncParam
  name: String
  gty: UInt32
end

pub struct FuncDecl
  name: String
  ret_gty: UInt32
  params: Array[FuncParam]
  body_stmt: Int64
end

pub struct GlslAst
  globals: Array[GlobalDecl]
  funcs: Array[FuncDecl]
  exprs: Array[ExprNode]
  stmts: Array[StmtNode]
  local_x: UInt32
  local_y: UInt32
  local_z: UInt32
  has_local_size: Bool
end

pub def type_name_to_gty(name: StrView) -> Option[UInt32]
  if name == "void" then Some(lay.GTY_VOID)
  elsif name == "bool" then Some(lay.GTY_BOOL)
  elsif name == "int" then Some(lay.GTY_INT)
  elsif name == "uint" then Some(lay.GTY_UINT)
  elsif name == "float" then Some(lay.GTY_FLOAT)
  elsif name == "vec2" then Some(lay.GTY_VEC2)
  elsif name == "vec3" then Some(lay.GTY_VEC3)
  elsif name == "vec4" then Some(lay.GTY_VEC4)
  elsif name == "ivec2" then Some(lay.GTY_IVEC2)
  elsif name == "ivec3" then Some(lay.GTY_IVEC3)
  elsif name == "ivec4" then Some(lay.GTY_IVEC4)
  elsif name == "uvec2" then Some(lay.GTY_UVEC2)
  elsif name == "uvec3" then Some(lay.GTY_UVEC3)
  elsif name == "uvec4" then Some(lay.GTY_UVEC4)
  elsif name == "mat2" then Some(lay.GTY_MAT2)
  elsif name == "mat3" then Some(lay.GTY_MAT3)
  elsif name == "mat4" then Some(lay.GTY_MAT4)
  elsif name == "sampler2D" then Some(lay.GTY_SAMPLER2D)
  elsif name == "sampler3D" then Some(lay.GTY_SAMPLER3D)
  elsif name == "samplerCube" then Some(lay.GTY_SAMPLERCUBE)
  elsif name == "sampler2DArray" then Some(lay.GTY_SAMPLER2DARRAY)
  elsif name == "sampler2DShadow" then Some(lay.GTY_SAMPLER2DSHADOW)
  elsif name == "image2D" then Some(lay.GTY_IMAGE2D)
  else None
  end
end

struct Parser
  toks: Array[lex.GlslToken]
  pos: Int64
  exprs: Array[ExprNode]
  stmts: Array[StmtNode]
  depth: Int64
end

def empty_expr(kind: UInt32) -> ExprNode
  ExprNode.new(kind: kind, op: 0_u32, name: "", int_val: 0, f32_bits: 0_u32, lhs: -1, rhs: -1, third: -1, args: Array[Int64].new)
end

def empty_stmt(kind: UInt32) -> StmtNode
  StmtNode.new(kind: kind, gty: 0_u32, name: "", expr_a: -1, expr_b: -1, stmt_a: -1, stmt_b: -1, stmts: Array[Int64].new)
end

def bin_prec(op: UInt32) -> Int64
  if op == lex.TOK_OR_OR then 1
  elsif op == lex.TOK_AND_AND then 2
  elsif op == lex.TOK_PIPE then 3
  elsif op == lex.TOK_CARET then 4
  elsif op == lex.TOK_AMP then 5
  elsif op == lex.TOK_EQ || op == lex.TOK_NE then 6
  elsif op == lex.TOK_LT || op == lex.TOK_LE || op == lex.TOK_GT || op == lex.TOK_GE then 7
  elsif op == lex.TOK_SHL || op == lex.TOK_SHR then 8
  elsif op == lex.TOK_PLUS || op == lex.TOK_MINUS then 9
  elsif op == lex.TOK_STAR || op == lex.TOK_SLASH || op == lex.TOK_PERCENT then 10
  else 0
  end
end

def is_assign_op?(op: UInt32) -> Bool
  op == lex.TOK_ASSIGN || op == lex.TOK_PLUS_EQ || op == lex.TOK_MINUS_EQ || op == lex.TOK_STAR_EQ || op == lex.TOK_SLASH_EQ
end

impl Parser
  def peek -> lex.GlslToken
    if @pos < @toks.size then @toks[@pos] else @toks[@toks.size - 1] end
  end

  def peek_at(offset: Int64) -> lex.GlslToken
    idx = @pos + offset
    if idx < @toks.size then @toks[idx] else @toks[@toks.size - 1] end
  end

  def advance! -> lex.GlslToken
    t = peek
    if @pos + 1 < @toks.size
      @pos += 1
    end
    t
  end

  def expect!(kind: UInt32) -> Result[lex.GlslToken, GlslParseError]
    t = peek
    if t.kind != kind
      return Err(GlslParseError::UnexpectedToken(t.kind, t.line))
    end
    Ok(advance!)
  end

  def push_expr!(e: ExprNode) -> Int64
    id = @exprs.size
    @exprs.push!(take e)
    id
  end

  def push_stmt!(s: StmtNode) -> Int64
    id = @stmts.size
    @stmts.push!(take s)
    id
  end

  def skip_precision_quals!
    while peek.kind == lex.TOK_KW_HIGHP || peek.kind == lex.TOK_KW_MEDIUMP || peek.kind == lex.TOK_KW_LOWP
      _ = advance!
    end
  end

  def parse_layout! -> Result[LayoutInfo, GlslParseError]
    info = LayoutInfo.empty
    _ = try expect!(lex.TOK_KW_LAYOUT)
    _ = try expect!(lex.TOK_LPAREN)
    while peek.kind != lex.TOK_RPAREN && peek.kind != lex.TOK_EOF
      t = advance!
      nm = t.text
      if peek.kind == lex.TOK_ASSIGN
        _ = advance!
        vtok = advance!
        val = vtok.int_val.to_u32
        if nm == "location"
          info.has_location = true; info.location = val
        elsif nm == "set"
          info.has_set = true; info.set_idx = val
        elsif nm == "binding"
          info.has_binding = true; info.binding = val
        elsif nm == "local_size_x"
          info.has_local_size = true; info.local_x = val
        elsif nm == "local_size_y"
          info.has_local_size = true; info.local_y = val
        elsif nm == "local_size_z"
          info.has_local_size = true; info.local_z = val
        end
      else
        if nm == "std140"
          info.layout_mode = lay.LAYOUT_STD140
        elsif nm == "std430"
          info.layout_mode = lay.LAYOUT_STD430
        elsif nm == "shared"
          info.layout_mode = lay.LAYOUT_SHARED
        elsif nm == "packed"
          info.layout_mode = lay.LAYOUT_PACKED
        end
      end
      if peek.kind == lex.TOK_COMMA
        _ = advance!
      end
    end
    _ = try expect!(lex.TOK_RPAREN)
    Ok(info)
  end

  def parse_expr! -> Result[Int64, GlslParseError]
    parse_assign!
  end

  def parse_assign! -> Result[Int64, GlslParseError]
    @depth += 1
    if @depth > 64
      @depth -= 1
      return Err(GlslParseError::TooDeep(peek.line))
    end
    lhs = try parse_ternary!
    if is_assign_op?(peek.kind)
      op = advance!.kind
      rhs = try parse_assign!
      e = empty_expr(EXPR_ASSIGN)
      e.op = op
      e.lhs = lhs
      e.rhs = rhs
      @depth -= 1
      return Ok(push_expr!(take e))
    end
    @depth -= 1
    Ok(lhs)
  end

  def parse_ternary! -> Result[Int64, GlslParseError]
    cond = try parse_bin_prec!(1)
    if peek.kind == lex.TOK_QUESTION
      _ = advance!
      t_br = try parse_expr!
      _ = try expect!(lex.TOK_COLON)
      f_br = try parse_ternary!
      e = empty_expr(EXPR_TERNARY)
      e.lhs = cond
      e.rhs = t_br
      e.third = f_br
      return Ok(push_expr!(take e))
    end
    Ok(cond)
  end

  def parse_bin_prec!(min_p: Int64) -> Result[Int64, GlslParseError]
    lhs = try parse_unary!
    while true
      p = bin_prec(peek.kind)
      break if p == 0 || p < min_p
      op = advance!.kind
      rhs = try parse_bin_prec!(p + 1)
      e = empty_expr(EXPR_BINARY)
      e.op = op
      e.lhs = lhs
      e.rhs = rhs
      lhs = push_expr!(take e)
    end
    Ok(lhs)
  end

  def parse_unary! -> Result[Int64, GlslParseError]
    k = peek.kind
    if k == lex.TOK_MINUS || k == lex.TOK_BANG || k == lex.TOK_TILDE || k == lex.TOK_PLUS
      _ = advance!
      sub = try parse_unary!
      if k == lex.TOK_PLUS
        return Ok(sub)
      end
      e = empty_expr(EXPR_UNARY)
      e.op = k
      e.lhs = sub
      return Ok(push_expr!(take e))
    end
    parse_postfix!
  end

  def parse_postfix! -> Result[Int64, GlslParseError]
    cur = try parse_primary!
    while true
      if peek.kind == lex.TOK_DOT
        _ = advance!
        mt = advance!
        e = empty_expr(EXPR_MEMBER)
        e.lhs = cur
        e.name = mt.text.clone
        cur = push_expr!(take e)
      elsif peek.kind == lex.TOK_LBRACKET
        _ = advance!
        idx_e = try parse_expr!
        _ = try expect!(lex.TOK_RBRACKET)
        e = empty_expr(EXPR_INDEX)
        e.lhs = cur
        e.rhs = idx_e
        cur = push_expr!(take e)
      elsif peek.kind == lex.TOK_INC || peek.kind == lex.TOK_DEC
        op = advance!.kind
        # Desugar x++ into x = x + 1 (valid for loop steps `i++`!)
        one_e = empty_expr(EXPR_INT)
        one_e.int_val = 1
        one_id = push_expr!(take one_e)
        add_e = empty_expr(EXPR_BINARY)
        add_e.op = if op == lex.TOK_INC then lex.TOK_PLUS else lex.TOK_MINUS end
        add_e.lhs = cur
        add_e.rhs = one_id
        add_id = push_expr!(take add_e)
        asgn = empty_expr(EXPR_ASSIGN)
        asgn.op = lex.TOK_ASSIGN
        asgn.lhs = cur
        asgn.rhs = add_id
        cur = push_expr!(take asgn)
      else
        break
      end
    end
    Ok(cur)
  end

  def parse_primary! -> Result[Int64, GlslParseError]
    t = peek
    if t.kind == lex.TOK_INT_LIT
      _ = advance!
      e = empty_expr(EXPR_INT)
      e.int_val = t.int_val
      Ok(push_expr!(take e))
    elsif t.kind == lex.TOK_UINT_LIT
      _ = advance!
      e = empty_expr(EXPR_UINT)
      e.int_val = t.int_val
      Ok(push_expr!(take e))
    elsif t.kind == lex.TOK_FLOAT_LIT
      _ = advance!
      e = empty_expr(EXPR_FLOAT)
      e.f32_bits = t.f32_bits
      Ok(push_expr!(take e))
    elsif t.kind == lex.TOK_KW_TRUE || t.kind == lex.TOK_KW_FALSE
      _ = advance!
      e = empty_expr(EXPR_BOOL)
      e.int_val = if t.kind == lex.TOK_KW_TRUE then 1 else 0 end
      Ok(push_expr!(take e))
    elsif t.kind == lex.TOK_LPAREN
      _ = advance!
      inner = try parse_expr!
      _ = try expect!(lex.TOK_RPAREN)
      Ok(inner)
    elsif t.kind == lex.TOK_IDENT
      _ = advance!
      if peek.kind == lex.TOK_LPAREN
        _ = advance!
        args = Array[Int64].new
        while peek.kind != lex.TOK_RPAREN && peek.kind != lex.TOK_EOF
          a = try parse_expr!
          args.push!(a)
          if peek.kind == lex.TOK_COMMA
            _ = advance!
          else
            break
          end
        end
        _ = try expect!(lex.TOK_RPAREN)
        e = empty_expr(EXPR_CALL)
        e.name = t.text.clone
        e.args = take args
        Ok(push_expr!(take e))
      else
        e = empty_expr(EXPR_IDENT)
        e.name = t.text.clone
        Ok(push_expr!(take e))
      end
    else
      Err(GlslParseError::UnexpectedToken(t.kind, t.line))
    end
  end

  def parse_block! -> Result[Int64, GlslParseError]
    @depth += 1
    if @depth > 64
      @depth -= 1
      return Err(GlslParseError::TooDeep(peek.line))
    end
    _ = try expect!(lex.TOK_LBRACE)
    list = Array[Int64].new
    while peek.kind != lex.TOK_RBRACE && peek.kind != lex.TOK_EOF
      st = try parse_stmt!
      list.push!(st)
    end
    _ = try expect!(lex.TOK_RBRACE)
    @depth -= 1
    node = empty_stmt(STMT_BLOCK)
    node.stmts = take list
    Ok(push_stmt!(take node))
  end

  def parse_stmt! -> Result[Int64, GlslParseError]
    @depth += 1
    if @depth > 64
      @depth -= 1
      return Err(GlslParseError::TooDeep(peek.line))
    end
    res = parse_stmt_inner!
    @depth -= 1
    res
  end

  def parse_stmt_inner! -> Result[Int64, GlslParseError]
    k = peek.kind
    if k == lex.TOK_LBRACE
      return parse_block!
    elsif k == lex.TOK_KW_IF
      _ = advance!
      _ = try expect!(lex.TOK_LPAREN)
      cond = try parse_expr!
      _ = try expect!(lex.TOK_RPAREN)
      then_s = try parse_stmt!
      else_s: Int64 = -1
      if peek.kind == lex.TOK_KW_ELSE
        _ = advance!
        else_s = try parse_stmt!
      end
      s = empty_stmt(STMT_IF)
      s.expr_a = cond; s.stmt_a = then_s; s.stmt_b = else_s
      return Ok(push_stmt!(take s))
    elsif k == lex.TOK_KW_WHILE
      _ = advance!
      _ = try expect!(lex.TOK_LPAREN)
      cond = try parse_expr!
      _ = try expect!(lex.TOK_RPAREN)
      body = try parse_stmt!
      s = empty_stmt(STMT_WHILE)
      s.expr_a = cond; s.stmt_a = body
      return Ok(push_stmt!(take s))
    elsif k == lex.TOK_KW_FOR
      _ = advance!
      _ = try expect!(lex.TOK_LPAREN)
      init_s = try parse_stmt!
      cond_e: Int64 = -1
      if peek.kind != lex.TOK_SEMI
        cond_e = try parse_expr!
      end
      _ = try expect!(lex.TOK_SEMI)
      step_e: Int64 = -1
      if peek.kind != lex.TOK_RPAREN
        step_e = try parse_expr!
      end
      _ = try expect!(lex.TOK_RPAREN)
      body = try parse_stmt!
      s = empty_stmt(STMT_FOR)
      s.stmt_a = init_s; s.expr_a = cond_e; s.expr_b = step_e; s.stmt_b = body
      return Ok(push_stmt!(take s))
    elsif k == lex.TOK_KW_RETURN
      _ = advance!
      rv: Int64 = -1
      if peek.kind != lex.TOK_SEMI
        rv = try parse_expr!
      end
      _ = try expect!(lex.TOK_SEMI)
      s = empty_stmt(STMT_RETURN)
      s.expr_a = rv
      return Ok(push_stmt!(take s))
    elsif k == lex.TOK_KW_DISCARD
      _ = advance!
      _ = try expect!(lex.TOK_SEMI)
      return Ok(push_stmt!(empty_stmt(STMT_DISCARD)))
    elsif k == lex.TOK_KW_BREAK
      _ = advance!
      _ = try expect!(lex.TOK_SEMI)
      return Ok(push_stmt!(empty_stmt(STMT_BREAK)))
    elsif k == lex.TOK_KW_CONTINUE
      _ = advance!
      _ = try expect!(lex.TOK_SEMI)
      return Ok(push_stmt!(empty_stmt(STMT_CONTINUE)))
    elsif k == lex.TOK_SEMI
      _ = advance!
      return Ok(push_stmt!(empty_stmt(STMT_BLOCK)))
    end

    # Local variable declaration: `[const] [precision] <type> <ident> [= expr];`
    is_const_local = false
    if peek.kind == lex.TOK_KW_CONST
      is_const_local = true
      _ = advance!
    end
    skip_precision_quals!
    if peek.kind == lex.TOK_IDENT && peek_at(1).kind == lex.TOK_IDENT
      match type_name_to_gty(peek.text)
        when Some(gty)
          _ = advance!
          vname = advance!.text.clone
          init_e: Int64 = -1
          if peek.kind == lex.TOK_ASSIGN
            _ = advance!
            init_e = try parse_expr!
          end
          _ = try expect!(lex.TOK_SEMI)
          s = empty_stmt(STMT_VAR_DECL)
          s.gty = gty
          s.name = take vname
          s.expr_a = init_e
          return Ok(push_stmt!(take s))
        when None then ()
      end
    end
    _ = is_const_local

    # Expression statement
    e = try parse_expr!
    _ = try expect!(lex.TOK_SEMI)
    s = empty_stmt(STMT_EXPR)
    s.expr_a = e
    Ok(push_stmt!(take s))
  end
end

pub def parse_glsl(tokens_in: Array[lex.GlslToken]) -> Result[GlslAst, GlslParseError]
  tokens = take tokens_in
  if tokens.empty?
    tokens.push!(lex.GlslToken.new(kind: lex.TOK_EOF, text: "", int_val: 0, f32_bits: 0_u32, line: 1_u32))
  end
  p = Parser.new(
    toks: take tokens,
    pos: 0,
    exprs: Array[ExprNode].with_capacity(128_u64),
    stmts: Array[StmtNode].with_capacity(64_u64),
    depth: 0
  )
  globals = Array[GlobalDecl].new
  funcs = Array[FuncDecl].new
  local_x: UInt32 = 1_u32
  local_y: UInt32 = 1_u32
  local_z: UInt32 = 1_u32
  has_local = false

  while p.peek.kind != lex.TOK_EOF
    if p.peek.kind == lex.TOK_SEMI
      _ = p.advance!
      next
    end
    # `precision highp float;`
    if p.peek.kind == lex.TOK_KW_PRECISION
      _ = p.advance!
      while p.peek.kind != lex.TOK_SEMI && p.peek.kind != lex.TOK_EOF
        _ = p.advance!
      end
      if p.peek.kind == lex.TOK_SEMI then _ = p.advance! end
      next
    end

    layout = LayoutInfo.empty
    qual: UInt32 = QUAL_NONE
    is_flat = false
    is_nopersp = false
    is_ro = false
    is_wo = false

    # Consume leading qualifiers in any order
    while true
      tk = p.peek.kind
      if tk == lex.TOK_KW_LAYOUT
        layout = try p.parse_layout!
      elsif tk == lex.TOK_KW_IN
        qual = QUAL_IN; _ = p.advance!
      elsif tk == lex.TOK_KW_OUT
        qual = QUAL_OUT; _ = p.advance!
      elsif tk == lex.TOK_KW_UNIFORM
        qual = QUAL_UNIFORM; _ = p.advance!
      elsif tk == lex.TOK_KW_BUFFER
        qual = QUAL_BUFFER; _ = p.advance!
      elsif tk == lex.TOK_KW_ATTRIBUTE
        qual = QUAL_ATTRIBUTE; _ = p.advance!
      elsif tk == lex.TOK_KW_VARYING
        qual = QUAL_VARYING; _ = p.advance!
      elsif tk == lex.TOK_KW_CONST
        qual = QUAL_CONST; _ = p.advance!
      elsif tk == lex.TOK_KW_SHARED
        qual = QUAL_SHARED; _ = p.advance!
      elsif tk == lex.TOK_KW_FLAT
        is_flat = true; _ = p.advance!
      elsif tk == lex.TOK_KW_NOPERSPECTIVE
        is_nopersp = true; _ = p.advance!
      elsif tk == lex.TOK_KW_SMOOTH || tk == lex.TOK_KW_HIGHP || tk == lex.TOK_KW_MEDIUMP || tk == lex.TOK_KW_LOWP
        _ = p.advance!
      elsif tk == lex.TOK_KW_READONLY
        is_ro = true; _ = p.advance!
      elsif tk == lex.TOK_KW_WRITEONLY
        is_wo = true; _ = p.advance!
      else
        break
      end
    end

    # Standalone `layout(local_size_x = 8, ...) in;`
    if p.peek.kind == lex.TOK_SEMI
      if layout.has_local_size
        local_x = layout.local_x; local_y = layout.local_y; local_z = layout.local_z; has_local = true
      end
      _ = p.advance!
      next
    end

    # Interface block: `layout(...) uniform/buffer BlockName { ... } [inst];`
    if (qual == QUAL_UNIFORM || qual == QUAL_BUFFER) && p.peek.kind == lex.TOK_IDENT && p.peek_at(1).kind == lex.TOK_LBRACE
      bname = p.advance!.text.clone
      _ = try p.expect!(lex.TOK_LBRACE)
      fields = Array[BlockField].new
      while p.peek.kind != lex.TOK_RBRACE && p.peek.kind != lex.TOK_EOF
        p.skip_precision_quals!
        ftok = p.advance!
        fgty = match type_name_to_gty(ftok.text)
          when Some(g) then g
          when None    then return Err(GlslParseError::UnknownType(ftok.text.clone, ftok.line))
        end
        fname = p.advance!.text.clone
        alen: UInt32 = 0_u32
        is_rta = false
        if p.peek.kind == lex.TOK_LBRACKET
          _ = p.advance!
          if p.peek.kind == lex.TOK_RBRACKET
            is_rta = true
          else
            alen = p.advance!.int_val.to_u32
          end
          _ = try p.expect!(lex.TOK_RBRACKET)
        end
        _ = try p.expect!(lex.TOK_SEMI)
        fields.push!(BlockField.new(name: take fname, gty: fgty, array_len: alen, is_runtime_array: is_rta))
      end
      _ = try p.expect!(lex.TOK_RBRACE)
      inst_nm = ""
      if p.peek.kind == lex.TOK_IDENT
        inst_nm = p.advance!.text.clone
      end
      _ = try p.expect!(lex.TOK_SEMI)
      globals.push!(GlobalDecl.new(
        qual: qual, is_flat: is_flat, is_nopersp: is_nopersp, is_readonly: is_ro, is_writeonly: is_wo,
        layout: layout, gty: lay.GTY_VOID, name: take bname, array_len: 0_u32, init_expr: -1,
        is_block: true, block_instance: take inst_nm, block_fields: take fields
      ))
      next
    end

    # Type + identifier (either function definition or global variable)
    ttok = p.advance!
    gty = match type_name_to_gty(ttok.text)
      when Some(g) then g
      when None    then return Err(GlslParseError::UnknownType(ttok.text.clone, ttok.line))
    end
    ntok = p.advance!
    if ntok.kind != lex.TOK_IDENT
      return Err(GlslParseError::ExpectedIdent(ntok.line))
    end
    name = ntok.text.clone

    if p.peek.kind == lex.TOK_LPAREN
      # Function definition
      _ = p.advance!
      params = Array[FuncParam].new
      while p.peek.kind != lex.TOK_RPAREN && p.peek.kind != lex.TOK_EOF
        if p.peek.kind == lex.TOK_KW_IN || p.peek.kind == lex.TOK_KW_OUT || p.peek.kind == lex.TOK_KW_INOUT || p.peek.kind == lex.TOK_KW_CONST
          _ = p.advance!
        end
        p.skip_precision_quals!
        pt = p.advance!
        if pt.text == "void" && p.peek.kind == lex.TOK_RPAREN
          break
        end
        pgty = match type_name_to_gty(pt.text)
          when Some(g) then g
          when None    then return Err(GlslParseError::UnknownType(pt.text.clone, pt.line))
        end
        pnm = p.advance!.text.clone
        params.push!(FuncParam.new(name: take pnm, gty: pgty))
        if p.peek.kind == lex.TOK_COMMA
          _ = p.advance!
        else
          break
        end
      end
      _ = try p.expect!(lex.TOK_RPAREN)
      if p.peek.kind == lex.TOK_SEMI
        _ = p.advance! # forward prototype
      else
        body = try p.parse_block!
        funcs.push!(FuncDecl.new(name: take name, ret_gty: gty, params: take params, body_stmt: body))
      end
    else
      # Global variable declaration
      alen: UInt32 = 0_u32
      if p.peek.kind == lex.TOK_LBRACKET
        _ = p.advance!
        if p.peek.kind != lex.TOK_RBRACKET
          alen = p.advance!.int_val.to_u32
        end
        _ = try p.expect!(lex.TOK_RBRACKET)
      end
      init_e: Int64 = -1
      if p.peek.kind == lex.TOK_ASSIGN
        _ = p.advance!
        init_e = try p.parse_expr!
      end
      _ = try p.expect!(lex.TOK_SEMI)
      globals.push!(GlobalDecl.new(
        qual: qual, is_flat: is_flat, is_nopersp: is_nopersp, is_readonly: is_ro, is_writeonly: is_wo,
        layout: layout, gty: gty, name: take name, array_len: alen, init_expr: init_e,
        is_block: false, block_instance: "", block_fields: Array[BlockField].new
      ))
    end
  end

  Ok(GlslAst.new(
    globals: take globals,
    funcs: take funcs,
    exprs: take p.exprs,
    stmts: take p.stmts,
    local_x: local_x,
    local_y: local_y,
    local_z: local_z,
    has_local_size: has_local
  ))
end
